"""Two support/resistance price-action strategies (built 2026-12-04, disabled by default).

sr_bounce_breakout (Strategy 1, "support resistance breakout")
    Sideways market; a bullish reversal candle (the ALERT candle) at a support zone.
    Entry: next session, only if it OPENS above the alert candle's high (else the order is
    cancelled). Stop: the alert candle's low.
    Target: the resistance zone above. When price reaches it without closing above it, exit.
    If instead a bullish candle CLOSES above it (the breakout candle), stay in: the stop moves to
    the breakout candle's low, then to the low of each newer bullish candle. Exit on a close
    below the stop.

sr_cip_retest (Strategy 2, "support resistance CIP")
    A breakout candle closes above a resistance zone out of a sideways base, the price runs away
    from it, then comes back to retest it; a bullish reversal candle there (the old resistance now
    acting as support - a change of polarity, PriceAction.change_of_polarity) is the alert candle.
    Entry: next session, only if it opens above the alert high. Stop: the alert candle's low,
    then trailed to the low of each newer bullish candle. Exit on a close below the stop or a
    close below SMA20, whichever comes first.
    v2 switches (2026-12-04, defaults = the original rules): entry.stop_mode "zone_low",
    exit.trail_after_r (trail only after +N R), exit.sma_exit_mode "after_close_above".

Levels come from the fractal zone engine (trader.core.fractal_levels, daily timeframe) whatever
config/sr_engine.json says, because both strategies depend on zones rather than single prices.
All exits are close-based and fill at the next open, like every other strategy here.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from trader.core.fractal_levels import fractal_result, zones_build
from trader.core.indicators import atr, sma
from trader.core.models import PendingOrder, Position, Signal
from trader.core.price_action import PriceAction
from trader.strategies.base import Strategy, SymbolContext, register


def _sideways_kw(c: dict) -> dict:
    s = c.get("sideways") or {}
    return {k: s[k] for k in ("adx_period", "adx_max", "lookback", "max_range_atr", "atr_period") if k in s}


def _atr_now(d: pd.DataFrame, period: int) -> float | None:
    w = d.iloc[-200:]
    a = atr(w["high"], w["low"], w["close"], period).iloc[-1]
    return float(a) if a == a and a > 0 else None


class _AlertEntry(Strategy):
    """Shared: the 'opens above the alert candle's high' rule."""

    def validate_open(self, order: PendingOrder, open_px: float, prev_close: float) -> tuple[bool, str]:
        ah = order.meta.get("alert_high")
        if ah is not None and not open_px > float(ah):
            return False, f"opened {open_px:.2f}, not above the alert candle's high {float(ah):.2f} - cancelled"
        return True, "ok"

    def add_signal(self, ctx: SymbolContext, pos: Position) -> Signal | None:
        return None

    def describe_entry(self, sig: Signal) -> str:
        ah = sig.meta.get("alert_high")
        return f"buy at next open ONLY if it opens above {ah:.2f} (alert high)" if ah else "buy at next open"

    @staticmethod
    def _started(ctx: SymbolContext, pos: Position) -> bool:
        return not (pos.opened and ctx.asof < date.fromisoformat(pos.opened))


@register("sr_bounce_breakout")
class SRBounceBreakout(_AlertEntry):
    def exit_plan(self, sig) -> tuple[str, float | None]:
        pm = sig.meta.get("position_meta") or {}
        t = pm.get("target_low")
        return (f"target {t:.2f} (resistance) unless a bullish close above "
                f"{pm.get('target_high', t):.2f} - then trail bullish-candle lows", float(t)) if t else \
            (self.describe_exit(), None)

    def describe_exit(self) -> str:
        return ("target: exit next open when price reaches the resistance zone without closing above "
                "it; after a bullish close above it, trail to each newer bullish candle's low; a close "
                "below the stop exits")

    def entry_signal(self, ctx: SymbolContext) -> Signal | None:
        c = self.cfg["entry"]
        d = ctx.daily
        if len(d) < c["min_bars"]:
            return None
        pats = PriceAction.bullish_alert(d, names=tuple(c["patterns"]))
        if not pats:
            return None
        if c.get("require_sideways", True) and not PriceAction.is_sideways(d, **_sideways_kw(c)):
            return None
        bar = d.iloc[-1]
        px, lo, hi = float(bar["close"]), float(bar["low"]), float(bar["high"])
        r = fractal_result(d, "daily", px, ctx.asof)
        if not r.sup or not r.res:
            return None                                  # needs both a floor and a target
        sup, res = r.sup[0], r.res[0]
        a = _atr_now(d, c["atr_period"])
        if a is None or not (lo <= sup.high + c["support_tol_atr"] * a and px > sup.high):
            return None
        return Signal(ctx.symbol, self.name, "ENTRY", ctx.asof.isoformat(),
                      f"{'+'.join(pats)} at support {sup.low:.2f}-{sup.high:.2f} in a sideways range; "
                      f"target resistance {res.low:.2f}-{res.high:.2f}; buy only if it opens above {hi:.2f}",
                      score=0, stop=lo, ref_price=px,
                      meta={"alert_high": hi, "patterns": pats,
                            "position_meta": {"phase": "range", "alert_high": hi,
                                              "support_low": round(float(sup.low), 4),
                                              "support_high": round(float(sup.high), 4),
                                              "target_low": round(float(res.low), 4),
                                              "target_high": round(float(res.high), 4)}})

    def stop_level(self, ctx: SymbolContext, pos: Position) -> float | None:
        if not self._started(ctx, pos):
            return pos.stop
        m, bar = pos.meta, ctx.daily.iloc[-1]
        if m.get("phase", "range") == "range":
            th = m.get("target_high")
            if th is not None and bar["close"] > th and bar["close"] > bar["open"]:
                m["phase"] = "trend"                       # breakout candle
                m["breakout_date"] = ctx.asof.isoformat()
                return max(pos.stop, float(bar["low"]))
            return pos.stop
        lb = PriceAction.last_bullish_low(ctx.daily, since=pd.Timestamp(m["breakout_date"]))
        return max(pos.stop, lb) if lb is not None else pos.stop

    def exit_signal(self, ctx: SymbolContext, pos: Position) -> Signal | None:
        if not self._started(ctx, pos):
            return None
        m, bar = pos.meta, ctx.daily.iloc[-1]
        px = float(bar["close"])
        why = None
        if pos.stop and px < pos.stop:
            why = (f"close {px:.2f} below the trailing stop {pos.stop:.2f}" if m.get("phase") == "trend"
                   else f"close {px:.2f} below the alert candle's low {pos.stop:.2f}")
        elif m.get("phase", "range") == "range" and m.get("target_low") is not None \
                and float(bar["high"]) >= m["target_low"] and px <= m["target_high"]:
            why = (f"target: reached resistance {m['target_low']:.2f}-{m['target_high']:.2f} "
                   f"without a breakout (close {px:.2f})")
        if why is None:
            return None
        return Signal(ctx.symbol, self.name, "EXIT", ctx.asof.isoformat(), why, ref_price=px, stop=pos.stop)


@register("sr_cip_retest")
class SRCIPRetest(_AlertEntry):
    def exit_plan(self, sig) -> tuple[str, float | None]:
        return f"no target; {self.describe_exit()}", None

    def describe_exit(self) -> str:
        x = self.cfg["exit"]
        sma_rule = ("a close below SMA" if x.get("sma_exit_mode", "always") == "always"
                    else "a close below SMA (once price has closed above it)")
        trail = ("trail to each newer bullish candle's low" if x.get("trail_after_r") is None
                 else f"trail to bullish-candle lows once up {x['trail_after_r']:g}R")
        return f"{trail}; exit next open after a close below the stop or {sma_rule}{x['sma_period']}"

    def entry_signal(self, ctx: SymbolContext) -> Signal | None:
        c = self.cfg["entry"]
        d = ctx.daily
        if len(d) < c["min_bars"]:
            return None
        pats = PriceAction.bullish_alert(d, names=tuple(c["patterns"]))
        if not pats:
            return None
        zb = zones_build(d, "daily", ctx.asof)
        if isinstance(zb, str):
            return None
        zones = [z for z in zb.zones if z.valid]
        ev = PriceAction.change_of_polarity(d, zones, direction="up", max_age=c["max_age"],
                                            min_move_atr=c["min_move_atr"], retest_tol_atr=c["retest_tol_atr"],
                                            atr_period=c["atr_period"])
        if ev is None:
            return None
        if c.get("require_sideways_base", True) and \
                not PriceAction.is_sideways(d, i=ev.breakout_idx - 1, **_sideways_kw(c)):
            return None
        bar = d.iloc[-1]
        px, lo, hi = float(bar["close"]), float(bar["low"]), float(bar["high"])
        # stop_mode "alert_low" (original rule) | "zone_low": a CIP has only failed once price
        # closes back below the old resistance zone itself, not below the alert candle's wick
        stop = float(ev.zone_low) if c.get("stop_mode", "alert_low") == "zone_low" else lo
        return Signal(ctx.symbol, self.name, "ENTRY", ctx.asof.isoformat(),
                      f"CIP retest: resistance {ev.zone_low:.2f}-{ev.zone_high:.2f} broken {ev.breakout_date} "
                      f"(ran {ev.move_atr:g} ATR), now held as support with {'+'.join(pats)}; "
                      f"buy only if it opens above {hi:.2f}",
                      score=0, stop=stop, ref_price=px,
                      meta={"alert_high": hi, "patterns": pats, "cip_breakout": ev.breakout_date,
                            "position_meta": {"alert_high": hi, "cip_zone_low": round(ev.zone_low, 4),
                                              "cip_zone_high": round(ev.zone_high, 4),
                                              "cip_breakout": ev.breakout_date}})

    def stop_level(self, ctx: SymbolContext, pos: Position) -> float | None:
        if not self._started(ctx, pos):
            return pos.stop
        x = self.cfg["exit"]
        after_r = x.get("trail_after_r")
        if after_r is not None and not pos.meta.get("trail_on"):
            # trail only once the trade has been up by trail_after_r x its initial risk (close-based)
            r = pos.avg_cost - float(pos.meta.get("initial_stop", pos.stop))
            if r <= 0 or float(ctx.daily["close"].iloc[-1]) < pos.avg_cost + float(after_r) * r:
                return pos.stop
            pos.meta["trail_on"] = True
            pos.meta["trail_on_date"] = ctx.asof.isoformat()
        lb = PriceAction.last_bullish_low(ctx.daily, since=pd.Timestamp(pos.opened)) if pos.opened else None
        return max(pos.stop, lb) if lb is not None else pos.stop

    def exit_signal(self, ctx: SymbolContext, pos: Position) -> Signal | None:
        if not self._started(ctx, pos):
            return None
        x = self.cfg["exit"]
        close = ctx.daily["close"]
        px = float(close.iloc[-1])
        m = sma(close, x["sma_period"]).iloc[-1]
        # sma_exit_mode "always" (original rule) | "after_close_above": the SMA exit is armed only
        # once price has closed above the SMA at least once since entry (a retest usually starts
        # near or below it, which made the original rule fire within 1-2 days)
        armed = x.get("sma_exit_mode", "always") == "always" or bool(pos.meta.get("sma_armed"))
        if m == m and px > float(m) and not pos.meta.get("sma_armed"):
            pos.meta["sma_armed"] = True
        why = None
        if pos.stop and px < pos.stop:
            kind = "trailing stop" if (pos.meta.get("trail_on") or x.get("trail_after_r") is None) else "stop"
            why = f"close {px:.2f} below the {kind} {pos.stop:.2f}"
        elif armed and m == m and px < float(m):
            why = f"close {px:.2f} below SMA{x['sma_period']} {float(m):.2f}"
        if why is None:
            return None
        return Signal(ctx.symbol, self.name, "EXIT", ctx.asof.isoformat(), why, ref_price=px, stop=pos.stop)
