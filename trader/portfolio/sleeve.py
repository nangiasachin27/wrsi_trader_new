"""Idle-cash sleeve (risk_config portfolio.cash_sleeve).

Cash the stock book is not using - empty slots, or the 20% held back by the trend-aware gross
cap in weak markets - normally earns nothing. The sleeve puts it to work in two legs:

  liquid  interest on idle cash at a per-year rate (a liquid ETF such as LIQUIDBEES pays out its
          return as daily dividend units, so its price series is flat and cannot be backtested
          from bars - the leg is modelled as a yield instead). Accrued at each EOD on the smaller
          of the previous evening's idle cash and the idle cash left after that morning's buys,
          so cash a stock buy used never earns interest.
  gold    a gold ETF (GOLDBEES) held while its close is above its own SMA (default 100 days),
          capped at max_pct_of_equity; the rest of idle cash stays in the liquid leg.

Stock trades always come first. At each open the gold units are counted as cash (at the open
price) while exits and buys are processed, then the sleeve is re-sized to what is left, and only
the NET change is traded - so a stock buy funded from gold costs one partial gold sale, not a
full round trip. Small changes inside rebalance_band_pct of equity are not traded at all.
A reserve_pct of equity always stays in plain cash (fees, rounding).

Gold units are valued in Portfolio.equity() (Portfolio.sleeve_value); interest is credited to
cash. None of the sleeve's activity appears in pf.trades, so per-strategy statistics (trade
count, win rate, PF) are unchanged; its effect shows in the equity curve, the journal
(SLEEVE_SIGNAL / SLEEVE_TRADE / SLEEVE_INTEREST) and pf.sleeve's running totals.
"""
from __future__ import annotations

import logging
from datetime import date

from trader.core.indicators import sma

log = logging.getLogger(__name__)

DEFAULTS = {
    "enabled": False,
    "reserve_pct": 2.0,
    "liquid": {"enabled": True, "default_yield_pct": 5.0, "yield_pct_by_year": {}},
    "gold": {"enabled": False, "symbol": "GOLDBEES", "sma_period": 100, "sma_buffer_pct": 1.0,
             "max_pct_of_equity": 30.0, "rebalance_band_pct": 2.0, "stt_exempt": True},
}


def _merge(cfg: dict | None) -> dict:
    cfg = cfg or {}
    out = {**DEFAULTS, **{k: v for k, v in cfg.items() if k not in ("liquid", "gold")}}
    out["liquid"] = {**DEFAULTS["liquid"], **(cfg.get("liquid") or {})}
    out["gold"] = {**DEFAULTS["gold"], **(cfg.get("gold") or {})}
    return out


class CashSleeve:
    def __init__(self, cfg: dict | None, provider, broker, store, slippage_bps: float = 0.0):
        self.c = _merge(cfg)
        self.provider, self.broker, self.store = provider, broker, store
        self.slip = float(slippage_bps)
        g = self.c["gold"]
        self.gold_symbol = g["symbol"] if g.get("enabled") else None
        data = getattr(provider, "data", None)
        if self.gold_symbol and isinstance(data, dict) and self.gold_symbol not in data:
            log.warning("CASH SLEEVE: no cached bars for %s - the gold leg stays OFF for this run "
                        "(add it to universe.json instruments and run scripts/fetch_history.py "
                        "--symbols %s)", self.gold_symbol, self.gold_symbol)
            self.gold_symbol = None
        log.info("CASH SLEEVE on: liquid %s, gold %s, reserve %g%%",
                 "on" if self.c["liquid"].get("enabled") else "off",
                 f"{self.gold_symbol} (close > SMA{g['sma_period']}, max {g['max_pct_of_equity']:g}% "
                 f"of equity, band {g['rebalance_band_pct']:g}%)" if self.gold_symbol else "off",
                 float(self.c["reserve_pct"]))

    @property
    def enabled(self) -> bool:
        return bool(self.c.get("enabled"))

    # ---- helpers ---------------------------------------------------------------------------
    def _reserve(self, pf) -> float:
        return pf.equity() * float(self.c["reserve_pct"]) / 100.0

    def _idle(self, pf) -> float:
        return max(pf.cash - self._reserve(pf), 0.0)

    def yield_pct(self, d: date) -> float:
        lq = self.c["liquid"]
        return float((lq.get("yield_pct_by_year") or {}).get(str(d.year), lq["default_yield_pct"]))

    # ---- EOD -------------------------------------------------------------------------------
    def eod(self, pf, asof: date) -> None:
        sl = pf.sleeve
        # 1. liquid leg: interest for (last EOD, asof] on the balance that was actually idle
        if self.c["liquid"].get("enabled"):
            last = sl.get("last_eod")
            base = float(sl.get("liquid_base", 0.0))
            if last and base > 0:
                days = (asof - date.fromisoformat(last)).days
                if days > 0:
                    rate = self.yield_pct(asof)
                    interest = base * rate / 100.0 * days / 365.0
                    pf.cash += interest
                    sl["interest"] = round(float(sl.get("interest", 0.0)) + interest, 2)
                    if asof.month != date.fromisoformat(last).month:
                        self.store.journal(date=asof, event="SLEEVE_INTEREST", rate_pct=rate,
                                           total_interest=sl["interest"])
            sl["liquid_base"] = round(self._idle(pf), 2)
        sl["last_eod"] = asof.isoformat()

        # 2. gold leg: mark to today's close and set tomorrow's on/off
        if self.gold_symbol:
            try:
                df = self.provider.get_daily(self.gold_symbol, asof)
            except Exception as e:  # noqa: BLE001 - the sleeve must never block EOD
                log.warning("CASH SLEEVE %s: %s data failed (%s) - signal unchanged", asof, self.gold_symbol, e)
                return
            if df.empty or df.index[-1].date() != asof:
                log.warning("CASH SLEEVE %s: no %s bar today - signal unchanged", asof, self.gold_symbol)
                return
            close = float(df["close"].iloc[-1])
            sl["gold_last"] = close
            n = int(self.c["gold"]["sma_period"])
            b = float(self.c["gold"].get("sma_buffer_pct", 0.0)) / 100.0
            m = sma(df["close"], n).iloc[-1]
            was = bool(sl.get("gold_on", False))
            if m != m:
                on = False
            elif was:                       # hysteresis: stay on until close < SMA - buffer
                on = close >= float(m) * (1 - b)
            else:                           # switch on only above SMA + buffer
                on = close > float(m) * (1 + b)
            on = bool(on)
            if on != was:
                self.store.journal(date=asof, event="SLEEVE_SIGNAL", symbol=self.gold_symbol, gold_on=on,
                                   close=round(close, 2), sma=round(float(m), 2) if m == m else None)
                log.info("CASH SLEEVE %s: gold %s (%s close %.2f vs SMA%d %s)", asof, "ON" if on else "OFF",
                         self.gold_symbol, close, n, f"{float(m):.2f}" if m == m else "n/a")
            sl["gold_on"] = on

    # ---- OPEN ------------------------------------------------------------------------------
    def release(self, pf, opens: dict) -> int:
        """Count the gold units as cash at the open price while stock orders are processed.
        Returns the units held (0 = nothing to release, or no quote: left untouched)."""
        if not self.gold_symbol:
            return 0
        held = int(pf.sleeve.get("gold_qty", 0))
        px = opens.get(self.gold_symbol)
        if held <= 0 or px is None:
            return 0
        pf.cash += held * px
        pf.sleeve["gold_qty"] = 0
        return held

    def rebalance(self, pf, opens: dict, held: int, asof: date) -> None:
        sl = pf.sleeve
        px = opens.get(self.gold_symbol) if self.gold_symbol else None
        if self.gold_symbol and px is not None:
            g = self.c["gold"]
            eq = pf.equity()                         # gold units are in cash right now
            avail = self._idle(pf)
            est = px * (1 + self.slip / 1e4)
            if sl.get("gold_on"):
                target = min(eq * float(g["max_pct_of_equity"]) / 100.0, avail)
                desired = int(target // est)
                band = eq * float(g["rebalance_band_pct"]) / 100.0
                if desired and abs(desired - held) * px < band:
                    desired = min(held, int(avail // px))    # inside the band: keep what we hold
            else:
                desired = 0
            pf.cash -= desired * px                  # buy back the released units at the open
            sl["gold_qty"] = desired
            sl["gold_last"] = px
            net = desired - held
            if net:
                self._trade(pf, net, px, asof)
        if self.c["liquid"].get("enabled") and "liquid_base" in sl:
            sl["liquid_base"] = round(min(float(sl["liquid_base"]), self._idle(pf)), 2)

    def _trade(self, pf, net: int, px: float, asof: date) -> None:
        sl, side, k = pf.sleeve, ("BUY" if net > 0 else "SELL"), abs(net)
        fill = self.broker.execute(side, self.gold_symbol, k, px, asof)
        fees = fill.fees
        fee_cfg = getattr(self.broker, "fee_cfg", None)
        if fee_cfg and self.c["gold"].get("stt_exempt", True):
            # gold ETFs are not equity-oriented funds: no STT (the rest of the schedule applies)
            from trader.brokers.paper import compute_fees
            fees = round(compute_fees(side, k * fill.price, {**fee_cfg, "stt_pct": 0.0}), 2)
        held_before = int(sl["gold_qty"]) - net
        cost = float(sl.get("gold_cost", 0.0))
        if side == "BUY":
            pf.cash -= (fill.price - px) * k + fees          # slippage + fees on the net only
            sl["gold_cost"] = round(cost + fill.price * k + fees, 2)
            pnl = None
        else:
            pf.cash -= (px - fill.price) * k + fees
            avg = cost / held_before if held_before else 0.0
            pnl = fill.price * k - fees - avg * k
            sl["gold_cost"] = round(cost - avg * k, 2)
            sl["gold_realized"] = round(float(sl.get("gold_realized", 0.0)) + pnl, 2)
        sl["gold_fees"] = round(float(sl.get("gold_fees", 0.0)) + fees, 2)
        sl["gold_trades"] = int(sl.get("gold_trades", 0)) + 1
        self.store.journal(date=asof, event="SLEEVE_TRADE", symbol=self.gold_symbol, side=side, qty=k,
                           price=fill.price, fees=fees, held=int(sl["gold_qty"]),
                           **({"pnl": round(pnl, 2)} if pnl is not None else {}))
        log.info("SLEEVE %-4s %-10s qty %-6d @ %8.2f  fees %6.2f  held %d%s", side, self.gold_symbol, k,
                 fill.price, fees, int(sl["gold_qty"]), "" if pnl is None else f"  pnl {pnl:+.2f}")


def summary(pf) -> dict:
    """Running totals for reports (empty when the sleeve was never used)."""
    sl = pf.sleeve or {}
    if not sl:
        return {}
    unreal = pf.sleeve_value() - float(sl.get("gold_cost", 0.0))
    return {"interest": round(float(sl.get("interest", 0.0)), 0),
            "gold_realized": round(float(sl.get("gold_realized", 0.0)), 0),
            "gold_unrealized": round(unreal, 0),
            "gold_fees": round(float(sl.get("gold_fees", 0.0)), 0),
            "gold_trades": int(sl.get("gold_trades", 0)),
            "gold_value_now": round(pf.sleeve_value(), 0)}
