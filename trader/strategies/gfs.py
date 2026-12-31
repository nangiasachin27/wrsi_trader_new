"""GFS family (built 2026-12-09, rules agreed with the user before any backtest; disabled by default).

GFS - "grandfather, father, son": the monthly and weekly RSI14 say the stock is in a strong uptrend,
the daily RSI14 has pulled back to a support level, and a bullish alert candle says the pullback is
over.

gfs       monthly RSI >= 60, weekly RSI >= 60 (both including the current, unfinished month/week -
          what the chart shows that day), daily RSI taking support around 40: its lowest value in
          the last `touch_bars` sessions is inside [40 - below, 40 + above] and today's RSI is
          higher than yesterday's; today is a bullish alert candle (entry.patterns).
gfs_cip   gfs + today's alert candle is a change-of-polarity retest: price recently closed above a
          fractal resistance zone, ran away from it and is now back on it, holding it as support
          (PriceAction.change_of_polarity, the same detector sr_cip_retest used).
agfs      the same as gfs with the daily RSI support at 60 instead of 40.

Alert candle (entry.alert_mode): "patterns" = one of entry.patterns (the original rule);
"up_close" (2026-12-12, user) = any candle closing above the previous close - green or red; a
green one (close > open) gets entry.green_rank_bonus added to its ranking score so it is taken
ahead of red up-closes when slots are short.
Entry (all three): entry.entry_mode "buy_stop" (2026-12-14, user's rule 2; needs execution.mode
"intraday"): a buy-stop at the alert candle's high for the next session only - filled when the
price trades above it, at the trigger, or at the open if it gapped above; not triggered = cancelled.
The engine evaluates it on the trigger session (entry_signal = yesterday's setup_signal + today's
high above the alert high); the screener lists today's setups (setup_signal) as tomorrow's buy-stops.
"open_above" (the 2026-12-09 rule): buy at the next open, only if it opens above the alert candle's
high (entry.open_above_alert_high).
Initial stop: the lower of the alert candle's low and the last confirmed swing low (fractal,
`swing_k` bars each side, within `swing_lookback` sessions). Skipped when the stop is more than
`max_stop_pct` below the alert close.

Exit, phase 1 ("target"): the first of
    - daily RSI closes at or above exit.rsi_target (60; null for agfs), or
    - the high reaches the previous swing high (the most recent confirmed swing high above the
      alert candle's high, within `target_lookback` sessions; fixed at entry; the order is
      cancelled if the next open is already at or above it)
    on that bar: exit.target1_exit decides. "bearish" (2026-12-17, user): exit at the next open only
    if the bar shows a bearish candlestick pattern; a bullish or neutral bar switches to phase 2.
    "not_bullish" (the original rule, code default): a bullish pattern switches to phase 2,
    anything else exits. With no target at all (agfs at a new high), phase 2 starts straight away.
exit.ath_checkpoint_r (2026-12-13, option B; 0 = off): with min_rr on and NO swing high above (a
new high), target 1 is a checkpoint at fill + ath_checkpoint_r x risk (1R). Reaching it on a bullish
candle switches to trailing; otherwise the stop moves to the entry price and the trade holds for the
min_rr target (2R), where the usual target-1 rule applies. Swing-high trades are unchanged.
entry.rr_mode (2026-12-13): "filter" = the rule below (skip/cancel when short of min_rr);
"target" = never skip for R:R - when the swing high is closer than min_rr x risk (on the alert day or
from the actual open), target 1 becomes fill + min_rr x risk instead.
Minimum risk:reward (entry.min_rr, added 2026-12-11; 0 = off): the reward to target 1's swing high
must be at least min_rr x the risk to the stop. Checked on the alert day with the alert high as the
entry price, and again at the fill with the actual open (cancelled if it falls short). With no swing
high above (a new high), target 1 = fill + min_rr x (fill - stop). The RSI-60 exit stays (user's
choice), so a trade can still exit at target 1 below min_rr.
Exit, phase 2 ("trail"): the stop ratchets up to the low of the most recent big green candle since
entry (close > open, body >= big_body_pct of its range and >= big_body_atr x ATR14); exit when a
bearish candle touches the SMA (low <= SMA). The SMA rule only applies in phase 2.
SMA length (2026-12-17, user, option D): SMA exit.sma_period (9) until the trade's highest high since
entry has reached entry + exit.sma_switch_r x initial risk (3R; 0 = never switch), then SMA
exit.sma_period_after (20) for the rest of the trade. Initial risk = entry price - the stop the trade
was sized against. The switch is sticky (meta "sma_switch").
exit.candle_trail (2026-12-30, user; off by default): the stop also moves up on big green candles, from
the entry day ("start": "entry") or only in phase 2 ("target1"). A candle up more than big_pct on the
day moves it to big_stop, one up more than very_big_pct to very_big_stop ("low" of the candle, or "mid"
= (high + low) / 2); null switches a level off. The stop never goes down.
Both phases: exit at the next open after a close below the stop (close-based, like every
next-open strategy in this system).

REAL-PULLBACK / ACTIVITY GATES (2026-12-25, user; both off unless set in entry):
  max_ret20_pct  skip the setup if the close is more than this % above the close 20 sessions ago
                 (daily RSI can cool off while the price has hardly come down; 2026 trades still up
                 > 3% over 20 days lost on average). Suggested 3.
  min_atr_pct    skip the setup if ATR14 is below this % of the close (quiet stocks rarely reach 2R
                 before noise hits the stop). Suggested 2.75.

CLASSIC EXIT AND STOP BUFFER (2026-12-25, user; defaults keep the old behaviour):
  exit.target1_exit "always"  book the whole trade when target 1 is hit (exit at the next open),
                              whatever the candle - no trailing phase
  exit.price_targets false    target 1 = the RSI target only (exit.rsi_target, e.g. 60): the swing
                              high / min_rr target and the 1R checkpoint are ignored for the EXIT
                              (the entry's R:R check still uses them)
  entry.stop_buffer_atr       stop = min(alert low, swing low) - this x ATR14 (e.g. 0.5 or 1);
                              max_stop_pct is checked after the buffer; size follows the wider stop
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from trader.core.candlestick import detect_patterns
from trader.core.fractal_levels import zones_build
from trader.core.indicators import atr, resample_ohlc, rsi, sma
from trader.core.models import PendingOrder, Position, Signal
from trader.core.price_action import PriceAction, _pattern_cfg
from trader.strategies.base import Strategy, SymbolContext, register


def _last_swing(values: np.ndarray, k: int, kind: str, end: int, lookback: int,
                above: float | None = None) -> tuple[int, float] | None:
    """Most recent confirmed fractal low/high (k bars each side, all bars <= end) within
    `lookback` bars of `end`. For highs, `above` restricts to swings higher than that price."""
    first = max(k, end - lookback)
    for j in range(end - k, first - 1, -1):
        left, right, v = values[j - k:j], values[j + 1:j + k + 1], values[j]
        # strictly beyond the bars before it, at least level with the bars after it (so a
        # double bottom/top - equal lows on consecutive bars - still counts once)
        if kind == "low" and v < left.min() and v <= right.min():
            return j, float(v)
        if kind == "high" and v > left.max() and v >= right.max() and (above is None or v > above):
            return j, float(v)
    return None


class _GFSBase(Strategy):
    support_level: float = 40.0
    need_cip: bool = False

    # ---- entry ----------------------------------------------------------------------------
    def _buy_stop(self) -> bool:
        """entry.entry_mode "buy_stop" (2026-12-14, user's rule 2): a buy-stop resting at the alert
        candle's high on the next session - filled when the price trades above it (at the open if
        it opens above). Needs execution.mode "intraday" so the engine fills it on that session's
        OHLC; with any other execution mode the strategy falls back to "open above the alert high"."""
        return self.cfg["entry"].get("entry_mode", "open_above") == "buy_stop"

    def entry_fill_price(self, sig: Signal, bar: pd.Series) -> float:
        """Intraday mode: the buy-stop fill on the trigger session - the trigger, or the open when
        the session gapped above it."""
        return max(float(bar["open"]), float(sig.meta["trigger"]))

    def validate_open(self, order: PendingOrder, open_px: float, prev_close: float) -> tuple[bool, str]:
        ah = order.meta.get("alert_high")
        if self._buy_stop() and self.intraday:
            pass                        # open_px is the buy-stop fill, already >= the alert high
        elif self.cfg["entry"].get("open_above_alert_high", True) and ah is not None and not open_px > float(ah):
            return False, f"opened {open_px:.2f}, not above the alert candle's high {float(ah):.2f} - cancelled"
        t = order.meta.get("target")
        min_rr = float(self.cfg["entry"].get("min_rr") or 0)
        stop = order.stop
        if min_rr and stop is not None:
            risk = open_px - float(stop)
            if risk <= 0:
                return False, f"opened {open_px:.2f}, at/below the stop {float(stop):.2f} - cancelled"
            if order.meta.get("target_kind") == "rr":
                # no swing high: target 1 = min_rr x the risk from the ACTUAL fill
                t = open_px + min_rr * risk
                order.meta["target"] = t
                pm = order.meta.get("position_meta") or {}
                pm["target"], pm["entry_px"] = t, open_px
                ck = float(self.cfg["exit"].get("ath_checkpoint_r") or 0)
                if order.meta.get("ath") and 0 < ck < min_rr:
                    cp = open_px + ck * risk
                    order.meta["checkpoint"] = pm["checkpoint"] = cp
                    return True, f"ok (target 1 = {ck:g}R checkpoint {cp:.2f}, then {min_rr:g}R = {t:.2f})"
                return True, f"ok (target 1 = {min_rr:g}R = {t:.2f})"
            if t is not None:
                rr = (float(t) - open_px) / risk
                if rr < min_rr:
                    if self.cfg["entry"].get("rr_mode", "filter") == "target":
                        # swing high too close from this fill: aim for min_rr x risk instead
                        t2 = open_px + min_rr * risk
                        order.meta["target"], order.meta["target_kind"] = t2, "rr"
                        pm = order.meta.get("position_meta") or {}
                        pm["target"], pm["target_kind"] = t2, "rr"
                        return True, (f"ok (swing high {float(t):.2f} only 1:{max(rr, 0):.2f} from this open - "
                                      f"target 1 = {min_rr:g}R = {t2:.2f})")
                    return False, (f"opened {open_px:.2f}: risk:reward 1:{max(rr, 0):.2f} to the swing high "
                                   f"{float(t):.2f} (stop {float(stop):.2f}) is below 1:{min_rr:g} - cancelled")
        if t is not None and open_px >= float(t):
            return False, f"opened {open_px:.2f}, already at/above target 1 (swing high {float(t):.2f}) - cancelled"
        return True, "ok"

    def add_signal(self, ctx: SymbolContext, pos: Position) -> Signal | None:
        return None

    def _level(self) -> float:
        return float(self.cfg["entry"].get("daily_rsi_level", self.support_level))

    def _htf_rsi(self, d: pd.DataFrame, rule: str, min_bars: int, period: int) -> float | None:
        bars = resample_ohlc(d, rule)                     # includes the current, unfinished bar
        if len(bars) < min_bars:
            return None
        v = rsi(bars["close"], period).iloc[-1]
        return float(v) if v == v else None

    def entry_signal(self, ctx: SymbolContext) -> Signal | None:
        if not (self._buy_stop() and self.intraday):
            return self.setup_signal(ctx)
        # buy-stop mode, run by the engine on the TRIGGER session: the alert candle is yesterday;
        # today's high must trade above its high (the fill price is entry_fill_price)
        d = ctx.daily
        if len(d) < 3:
            return None
        prev_day = d.index[-2].date()
        sig = self.setup_signal(SymbolContext(ctx.symbol, d.iloc[:-1], prev_day, ctx.calendar))
        if sig is None:
            return None
        trig = float(sig.meta["alert_high"])
        bar = d.iloc[-1]
        if not float(bar["high"]) > trig:
            return None
        sig.meta["trigger"] = trig
        fill = max(float(bar["open"]), trig)
        sig.reason += (f"; buy-stop {trig:.2f} triggered {ctx.asof} "
                       f"({'gapped above, filled at the open' if float(bar['open']) > trig else 'filled at the trigger'}"
                       f" {fill:.2f})")
        return sig

    def setup_signal(self, ctx: SymbolContext) -> Signal | None:
        """The alert-day setup: all GFS rules on ctx.asof's candle (the screener's view)."""
        c = self.cfg["entry"]
        d = ctx.daily
        if len(d) < c["min_bars"]:
            return None
        p = c.get("rsi_period", 14)
        # 1. son: daily RSI taking support at the level (cheapest test first)
        r = rsi(d["close"].iloc[-c.get("rsi_window", 750):], p).to_numpy(dtype=float)
        if len(r) < 3 or np.isnan(r[-2:]).any():
            return None
        L = self._level()
        touch = r[-c["touch_bars"]:]
        lo_rsi = float(np.nanmin(touch))
        if not (L - c["below"] <= lo_rsi <= L + c["above"]) or not r[-1] > r[-2]:
            return None
        # 2. alert candle
        green = bool(d["close"].iloc[-1] > d["open"].iloc[-1])
        if c.get("alert_mode", "patterns") == "up_close":
            # 2026-12-12 (user): any candle that closes above the previous close; green preferred
            # (ranked ahead via rank_bonus), red up-closes still qualify
            if not d["close"].iloc[-1] > d["close"].iloc[-2]:
                return None
            pats = ["up_close", "green" if green else "red"]
        else:
            pats = PriceAction.bullish_alert(d, names=tuple(c["patterns"]))
            if not pats:
                return None
        # 3. father and grandfather
        w_rsi = self._htf_rsi(d, "W-FRI", c["min_weekly_bars"], p)
        if w_rsi is None or w_rsi < c["weekly_rsi_min"]:
            return None
        m_rsi = self._htf_rsi(d, "ME", c["min_monthly_bars"], p)
        if m_rsi is None or m_rsi < c["monthly_rsi_min"]:
            return None
        # 3b. (2026-12-25, user) only a REAL pullback, and only stocks that move enough - both off
        # (null) unless set; values from the 2026 trade analysis, to be validated on other years
        extra = []
        mx = c.get("max_ret20_pct")
        if mx is not None:
            if len(d) < 21:
                return None
            ret20 = (float(d["close"].iloc[-1]) / float(d["close"].iloc[-21]) - 1) * 100
            if ret20 > float(mx):
                return None                     # still up > mx% over 20 sessions: not a real pullback
            extra.append(f"20-day return {ret20:+.1f}% (<= {float(mx):g}%)")
        mn = c.get("min_atr_pct")
        if mn is not None:
            a14 = float(atr(d["high"], d["low"], d["close"], 14).iloc[-1])
            atr_pct = a14 / float(d["close"].iloc[-1]) * 100 if a14 == a14 else 0.0
            if atr_pct < float(mn):
                return None                     # quiet stock: too slow to reach the target
            extra.append(f"ATR {atr_pct:.2f}% of price (>= {float(mn):g}%)")
        # 4. gfs_cip: the alert candle is a change-of-polarity retest
        cip = None
        if self.need_cip:
            zb = zones_build(d, "daily", ctx.asof)
            if isinstance(zb, str):
                return None
            cip = PriceAction.change_of_polarity(d, [z for z in zb.zones if z.valid], direction="up",
                                                 max_age=c["cip_max_age"], min_move_atr=c["cip_min_move_atr"],
                                                 retest_tol_atr=c["cip_retest_tol_atr"], atr_period=14)
            if cip is None:
                return None
        # 5. stop and target
        bar = d.iloc[-1]
        px, lo, hi = float(bar["close"]), float(bar["low"]), float(bar["high"])
        n = len(d)
        lows, highs = d["low"].to_numpy(dtype=float), d["high"].to_numpy(dtype=float)
        sw_lo = _last_swing(lows, c["swing_k"], "low", n - 1, c["swing_lookback"])
        stop = min(lo, sw_lo[1]) if sw_lo else lo
        buf = float(c.get("stop_buffer_atr") or 0)
        if buf > 0:                           # 2026-12-25: room below the swing low for normal noise
            a14 = float(atr(d["high"], d["low"], d["close"], 14).iloc[-1])
            if a14 == a14:
                stop -= buf * a14
        if stop <= 0 or (px - stop) / px * 100.0 > c["max_stop_pct"]:
            return None
        x = self.cfg["exit"]
        # above the alert HIGH: with the strict entry the fill is above it, so a swing high below
        # it would be a target the trade starts past
        sw_hi = _last_swing(highs, c["swing_k"], "high", n - 1, x["target_lookback"], above=hi)
        target = sw_hi[1] if sw_hi else None
        target_kind = "swing" if target is not None else None
        min_rr = float(c.get("min_rr") or 0)
        rr_txt = ""
        ath, checkpoint = False, None
        if min_rr:
            # measured from the alert high (the lowest possible fill with the strict entry);
            # validate_open checks again with the actual open
            risk0 = hi - stop
            if risk0 <= 0:
                return None
            if target is not None:
                rr0 = (target - hi) / risk0
                if rr0 < min_rr:
                    if c.get("rr_mode", "filter") != "target":
                        return None
                    # rr_mode "target" (2026-12-13): in an uptrend the last swing high sits just
                    # above a shallow pullback - aim for min_rr x risk instead of skipping
                    sw_txt = f"swing high {target:.2f} only 1:{rr0:.1f}"
                    target, target_kind = hi + min_rr * risk0, "rr"
                    rr_txt = f"; {sw_txt} - target 1 = {min_rr:g}R (~{target:.2f}, reset at the fill)"
                else:
                    rr_txt = f"; R:R 1:{rr0:.1f} to the swing high {target:.2f} (from the alert high)"
            else:
                target, target_kind = hi + min_rr * risk0, "rr"
                ck = float(x.get("ath_checkpoint_r") or 0)
                if 0 < ck < min_rr:
                    # option B (2026-12-13, user): at a new high target 1 is a 1R checkpoint -
                    # bullish candle there -> trail; otherwise stop to entry and hold for min_rr R
                    ath, checkpoint = True, hi + ck * risk0
                    rr_txt = (f"; no swing high above - target 1 = {ck:g}R (~{checkpoint:.2f}), then "
                              f"{min_rr:g}R (~{target:.2f}); both reset at the fill")
                else:
                    rr_txt = f"; no swing high above - target 1 = {min_rr:g}R (~{target:.2f}, reset at the fill)"
        phase = "target" if (target is not None or x.get("rsi_target") is not None) else "trail"

        why = (f"monthly RSI {m_rsi:.1f}, weekly RSI {w_rsi:.1f}, daily RSI support at {L:g} "
               f"(low {lo_rsi:.1f}, now {r[-1]:.1f}); {'+'.join(pats)}")
        if cip is not None:
            why += f"; CIP retest of {cip.zone_low:.2f}-{cip.zone_high:.2f} (broken {cip.breakout_date})"
        stop_src = "swing low" if sw_lo and sw_lo[1] < lo else "alert low"
        if buf > 0:
            stop_src += f" - {buf:g} ATR"
        if extra:
            why += "; " + "; ".join(extra)
        why += f"; stop {stop:.2f} ({stop_src}){rr_txt}"
        if self._buy_stop():
            why += f"; buy-stop at {hi:.2f} for the next session"
        elif self.cfg["entry"].get("open_above_alert_high", True):
            why += f"; buy only if it opens above {hi:.2f}"
        pm = {"phase": phase, "alert_high": hi, "alert_low": lo, "target": target,
              "target_kind": target_kind, "rsi_target": x.get("rsi_target")}
        if ath:
            pm.update({"ath": True, "checkpoint": checkpoint, "checkpoint_done": False})
        if phase == "trail":
            pm["trail_date"] = ctx.asof.isoformat()
        return Signal(ctx.symbol, self.name, "ENTRY", ctx.asof.isoformat(), why, score=0, stop=stop,
                      ref_price=px,
                      meta={"alert_high": hi, "patterns": pats, "green": green,
                            "rank_bonus": float(c.get("green_rank_bonus", 0.0)) if green else 0.0,
                            "monthly_rsi": round(m_rsi, 2),
                            "weekly_rsi": round(w_rsi, 2), "daily_rsi": round(float(r[-1]), 2),
                            "target": target, "target_kind": target_kind, "ath": ath,
                            "checkpoint": checkpoint, "position_meta": pm})

    # ---- exits ----------------------------------------------------------------------------
    @staticmethod
    def _started(ctx: SymbolContext, pos: Position) -> bool:
        return not (pos.opened and ctx.asof < date.fromisoformat(pos.opened))

    @staticmethod
    def _risk_basis(pos: Position) -> tuple[float, float | None]:
        """(entry price, initial stop) - the stop the trade was sized against."""
        m = pos.meta
        entry = float(m.get("entry_px") or pos.avg_cost)
        st = m.get("initial_stop")
        return entry, (float(st) if st is not None else None)

    def _sma_len(self, ctx: SymbolContext, pos: Position) -> int:
        """SMA9 until the high since entry reaches sma_switch_r x initial risk, then the longer SMA."""
        x, m = self.cfg["exit"], pos.meta
        short = int(x["sma_period"])
        k = float(x.get("sma_switch_r") or 0)
        long_ = int(x.get("sma_period_after") or short)
        if m.get("sma_switch"):
            return long_
        if k <= 0 or long_ == short:
            return short
        entry, st = self._risk_basis(pos)
        if st is None or entry <= st:
            return short
        d = ctx.daily
        since = d[d.index >= pd.Timestamp(pos.opened)] if pos.opened else d.iloc[-1:]
        level = entry + k * (entry - st)
        if len(since) and float(since["high"].max()) >= level:
            m["sma_switch"] = ctx.asof.isoformat()
            m["sma_switch_note"] = (f"{k:g}R ({level:.2f}) reached - exit SMA{short} -> SMA{long_}")
            return long_
        return short

    def _candle_trail(self, ctx: SymbolContext, pos: Position) -> float | None:
        """exit.candle_trail: the highest stop given by the big green candles since the entry day, or None.
        A candle's rise is its close against the previous close; it must also close above its own open."""
        t = self.cfg["exit"].get("candle_trail") or {}
        if not t.get("enabled") or not pos.opened:
            return None
        if t.get("start", "entry") == "target1" and pos.meta.get("phase") != "trail":
            return None
        big, very = t.get("big_pct"), t.get("very_big_pct")
        d = ctx.daily
        i = int(d.index.searchsorted(pd.Timestamp(pos.opened)))
        if i < 1 or i >= len(d) or (big is None and very is None):
            return None
        w = d.iloc[i - 1:]
        c, o = w["close"].to_numpy(dtype=float), w["open"].to_numpy(dtype=float)[1:]
        hi, lo = w["high"].to_numpy(dtype=float)[1:], w["low"].to_numpy(dtype=float)[1:]
        rise, green = (c[1:] / c[:-1] - 1) * 100, c[1:] > o
        level = {"low": lo, "mid": (hi + lo) / 2}
        out = np.full(len(o), -np.inf)
        if big is not None:
            m = green & (rise > float(big))
            out[m] = level[t.get("big_stop", "low")][m]
        if very is not None:
            m = green & (rise > float(very))
            out[m] = level[t.get("very_big_stop", "mid")][m]
        return float(out.max()) if np.isfinite(out.max()) else None

    def stop_level(self, ctx: SymbolContext, pos: Position) -> float | None:
        s, c = self._base_stop(ctx, pos), self._candle_trail(ctx, pos)
        if c is None or (s is not None and s >= c):
            return s
        pos.stop = c
        return c

    def _base_stop(self, ctx: SymbolContext, pos: Position) -> float | None:
        if "initial_stop" not in pos.meta and pos.stop is not None:
            pos.meta["initial_stop"] = float(pos.stop)    # engine sets it; the tracker may not
        be = pos.meta.get("breakeven")
        if be is not None and self._started(ctx, pos) and (pos.stop is None or be > pos.stop):
            pos.stop = float(be)                          # 1R checkpoint passed: stop to entry
        if not self._started(ctx, pos) or pos.meta.get("phase") != "trail":
            return pos.stop
        x = self.cfg["exit"]
        d = ctx.daily
        since = pd.Timestamp(pos.opened) if pos.opened else d.index[-1]
        w = d.iloc[-250:]
        a = atr(w["high"], w["low"], w["close"], 14)
        recent = w[w.index >= since]
        if not len(recent):
            return pos.stop
        body = (recent["close"] - recent["open"])
        rng = (recent["high"] - recent["low"]).replace(0, np.nan)
        big = (body > 0) & (body / rng * 100.0 >= x["big_body_pct"]) & \
              (body >= x["big_body_atr"] * a.reindex(recent.index))
        if not big.any():
            return pos.stop
        return max(pos.stop, float(recent.loc[big[big].index[-1], "low"]))

    def exit_signal(self, ctx: SymbolContext, pos: Position) -> Signal | None:
        if not self._started(ctx, pos):
            return None
        x, m = self.cfg["exit"], pos.meta
        d = ctx.daily
        bar = d.iloc[-1]
        px = float(bar["close"])
        why = None
        if pos.stop and px < pos.stop:
            why = (f"close {px:.2f} below the {'trailing ' if m.get('phase') == 'trail' else ''}"
                   f"stop {pos.stop:.2f}")
        elif m.get("phase", "target") == "target":
            cp = m.get("checkpoint")
            price_t = x.get("price_targets", True)          # False (2026-12-25): RSI target only
            if price_t and m.get("ath") and cp is not None and not m.get("checkpoint_done") and float(bar["high"]) >= cp:
                bull = [p.name for p in detect_patterns(d, len(d) - 1, _pattern_cfg())
                        if p.direction == "bullish"]
                m["checkpoint_done"] = True
                if bull:
                    m["phase"] = "trail"
                    m["trail_date"] = ctx.asof.isoformat()
                    m["target1_note"] = f"1R checkpoint {cp:.2f} reached with {'+'.join(bull)} - trailing"
                    return None
                be = m.get("entry_px") or pos.avg_cost
                m["breakeven"] = float(be)
                m["target1_note"] = f"1R checkpoint {cp:.2f} reached, no bullish candle - stop to entry {float(be):.2f}"
            hits = []
            rt = m.get("rsi_target")
            if rt is not None:
                rv = float(rsi(d["close"].iloc[-750:], 14).iloc[-1])
                if rv >= rt:
                    hits.append(f"daily RSI {rv:.1f} >= {rt:g}")
            t = m.get("target") if price_t else None
            if t is not None and float(bar["high"]) >= t:
                what = (f"the {self.cfg['entry'].get('min_rr', 0):g}R target" if m.get("target_kind") == "rr"
                        else "the previous swing high")
                hits.append(f"high {float(bar['high']):.2f} reached {what} {t:.2f}")
            if hits:
                pats = detect_patterns(d, len(d) - 1, _pattern_cfg())
                bull = [p.name for p in pats if p.direction == "bullish"]
                bear = [p.name for p in pats if p.direction == "bearish"]
                if x.get("target1_exit", "not_bullish") == "always":
                    # 2026-12-25 (classic GFS exit): book the whole trade on the target-1 bar's close
                    why = f"target 1: {'; '.join(hits)}"
                elif x.get("target1_exit", "not_bullish") == "bearish":
                    if bear:
                        why = f"target 1: {'; '.join(hits)}, bearish {'+'.join(bear)}"
                    else:
                        m["phase"] = "trail"
                        m["trail_date"] = ctx.asof.isoformat()
                        m["target1_note"] = (f"{'; '.join(hits)} with "
                                             f"{'+'.join(bull) if bull else 'no bearish pattern'} - trailing")
                        return None
                elif bull:
                    m["phase"] = "trail"
                    m["trail_date"] = ctx.asof.isoformat()
                    m["target1_note"] = f"{'; '.join(hits)} with {'+'.join(bull)} - trailing"
                    return None
                else:
                    why = f"target 1: {'; '.join(hits)}, no bullish pattern"
        else:
            n_sma = self._sma_len(ctx, pos)
            s9 = sma(d["close"].iloc[-max(60, 3 * n_sma):], n_sma).iloc[-1]
            if s9 == s9 and bar["close"] < bar["open"] and float(bar["low"]) <= float(s9):
                why = f"bearish candle touched SMA{n_sma} {float(s9):.2f} (low {float(bar['low']):.2f})"
        if why is None:
            return None
        return Signal(ctx.symbol, self.name, "EXIT", ctx.asof.isoformat(), why, ref_price=px, stop=pos.stop)

    # ---- screener text ------------------------------------------------------------------
    def describe_entry(self, sig: Signal) -> str:
        ah = sig.meta.get("alert_high")
        rr = float(self.cfg["entry"].get("min_rr") or 0)
        extra = ""
        if rr:
            t, st = sig.meta.get("target"), sig.stop
            if sig.meta.get("target_kind") == "swing" and t and st:
                lim = (t + rr * st) / (1 + rr)
                if self.cfg["entry"].get("rr_mode", "filter") == "target":
                    extra = f"; target 1 = swing high {t:.2f}, or {rr:g}R from the fill if it opens above {lim:.2f}"
                else:
                    extra = f"; and R:R >= 1:{rr:g} at that open, i.e. open <= {lim:.2f}"
            elif sig.meta.get("ath") and sig.meta.get("checkpoint"):
                ck = float(self.cfg["exit"].get("ath_checkpoint_r") or 0)
                extra = f"; target 1 = {ck:g}R from the fill (then {rr:g}R)"
            else:
                extra = f"; target 1 = {rr:g}R from the fill"
        if ah and self._buy_stop():
            return (f"buy-stop at {ah:.2f} (alert high) for the next session only: buy when the price trades "
                    f"above it (at the open if it opens above); not triggered = cancelled{extra}")
        if ah and self.cfg["entry"].get("open_above_alert_high", True):
            return f"buy at next open ONLY if it opens above {ah:.2f} (alert high){extra}"
        return "buy at next open" + extra

    def _t1_text(self, bar: str = "that bar") -> str:
        if self.cfg["exit"].get("target1_exit", "not_bullish") == "always":
            return "exit at the next open"
        if self.cfg["exit"].get("target1_exit", "not_bullish") == "bearish":
            return f"exit only if {bar} is a bearish pattern, else trail"
        return f"exit unless {bar} is a bullish pattern"

    def _sma_text(self) -> str:
        x = self.cfg["exit"]
        k, after = float(x.get("sma_switch_r") or 0), x.get("sma_period_after")
        if k > 0 and after and int(after) != int(x["sma_period"]):
            return f"SMA{x['sma_period']} (SMA{int(after)} once the high reaches {k:g}R)"
        return f"SMA{x['sma_period']}"

    def _classic(self) -> bool:
        x = self.cfg["exit"]
        return x.get("target1_exit") == "always" and not x.get("price_targets", True) \
            and x.get("rsi_target") is not None

    def _classic_text(self) -> str:
        return (f"sell the whole position at the next open after a close with daily RSI >= "
                f"{self.cfg['exit']['rsi_target']:g}; a close below the stop exits")

    def describe_exit(self) -> str:
        x = self.cfg["exit"]
        if self._classic():
            return self._classic_text()
        t1 = (f"daily RSI >= {x['rsi_target']:g} or the previous swing high"
              if x.get("rsi_target") is not None else "the previous swing high")
        ck = float(x.get("ath_checkpoint_r") or 0)
        if ck:
            t1 += f" (at a new high: a {ck:g}R checkpoint - bullish candle -> trail, else stop to entry)"
        return (f"target 1: {t1} - {self._t1_text()}; then trail to the low "
                f"of the last big green candle and exit when a red candle touches {self._sma_text()}; "
                f"a close below the stop exits{self._candle_text()}")

    def _candle_text(self) -> str:
        t = self.cfg["exit"].get("candle_trail") or {}
        if not t.get("enabled"):
            return ""
        parts = [f"up > {t[k]:g}% -> {t.get(w, d)} of the candle" for k, w, d in
                 (("big_pct", "big_stop", "low"), ("very_big_pct", "very_big_stop", "mid")) if t.get(k) is not None]
        when = "after target 1" if t.get("start", "entry") == "target1" else "from the entry day"
        return f"; stop also moves up on big green candles {when}: " + ", ".join(parts)

    def min_entry_price(self, sig: Signal) -> float | None:
        ah = sig.meta.get("alert_high")
        return float(ah) if ah and (self._buy_stop() or self.cfg["entry"].get("open_above_alert_high", True)) \
            else None

    def exit_plan(self, sig: Signal) -> tuple[str, float | None]:
        """Per-candidate exit text + the target 1 price shown in the screener."""
        x = self.cfg["exit"]
        if self._classic():
            return self._classic_text(), None
        rsi_t = f"daily RSI >= {x['rsi_target']:g} or " if x.get("rsi_target") is not None else ""
        rest = (f"then trail to the low of the last big green candle and exit when a red candle touches "
                f"{self._sma_text()}; a close below the stop exits{self._candle_text()}")
        t, cp = sig.meta.get("target"), sig.meta.get("checkpoint")
        if sig.meta.get("ath") and cp:
            r = float(self.cfg["entry"].get("min_rr") or 0)
            ck = float(x.get("ath_checkpoint_r") or 0)
            return (f"new high, no swing high above: target 1 = {ck:g}R (~{cp:.2f}) - bullish candle there -> "
                    f"trail; otherwise stop moves to entry and it holds for {r:g}R (~{t:.2f}): {rsi_t}{r:g}R -> "
                    f"{self._t1_text()}; {rest}  (levels reset from the actual fill)"), cp
        if sig.meta.get("target_kind") == "rr" and t:
            r = float(self.cfg["entry"].get("min_rr") or 0)
            return (f"target 1: {rsi_t}{r:g}R (~{t:.2f}, reset from the fill; swing high too close) - "
                    f"{self._t1_text()}; {rest}"), t
        return (f"target 1: {rsi_t}the previous swing high{f' {t:.2f}' if t else ''} - "
                f"{self._t1_text()}; {rest}"), t


@register("gfs")
class GFS(_GFSBase):
    support_level = 40.0


@register("gfs_cip")
class GFSCIP(_GFSBase):
    support_level = 40.0
    need_cip = True


@register("agfs")
class AGFS(_GFSBase):
    support_level = 60.0
