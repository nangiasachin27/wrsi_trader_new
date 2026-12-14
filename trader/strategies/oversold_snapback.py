from __future__ import annotations

from datetime import date

import pandas as pd

from trader.core.indicators import atr, rsi, sma
from trader.core.models import Position, Signal
from trader.strategies.base import Strategy, SymbolContext, register

# Market-trend tag: ANY. A 3-5 day snapback after a sharp 2-3 day sell-off in a liquid large cap
# that is still above its 200-day average - a different edge from sr_reversal/range_bounce, which
# bet that a price LEVEL holds for weeks. Built 2026-11-28 as the stock-side answer to the
# 2024-07 -> 2026-11 sideways/grinding market; rules fixed before any backtest (see the config's
# _note) and not to be tuned beyond one coarse plateau check.


@register("oversold_snapback")
class OversoldSnapback(Strategy):
    """Short-term mean reversion in the most liquid names.

    Universe: each day, the top `liquidity_top_n` of the scanned symbols by median daily traded
    value (close x volume) over `liquidity_lookback` sessions - point-in-time, computed from the
    bars themselves, so it needs no index list and has no hindsight.
    Entry (next open): close > SMA(trend_sma), RSI(rsi_period) < rsi_max, and the close in the
    bottom `max_ibs` of the day's range (internal bar strength).
    Exit (next open): close > SMA(exit_sma) - the bounce happened; or `max_hold_days` sessions
    held (entry day = 1); or a close at/below the disaster stop (entry close - stop_atr_mult x ATR).
    The stop is deliberately wide: tight stops cut these trades at the low."""

    def exit_plan(self, sig) -> tuple[str, float | None]:
        x = self.cfg["exit"]
        return (f"no fixed target; exit on a close > SMA{x['exit_sma']}, after {x['max_hold_days']} sessions, "
                f"or at the stop"), None

    def describe_exit(self) -> str:
        x = self.cfg["exit"]
        return (f"exit next open after a close > SMA{x['exit_sma']}, after {x['max_hold_days']} sessions, "
                f"or a close at/below the stop (entry - {self.cfg['entry']['stop_atr_mult']:g} ATR)")

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self._liquid: set[str] | None = None
        self._turnover: dict[str, tuple[int, pd.Series]] = {}

    # ---- cross-sectional liquidity rank ----------------------------------------------------
    def _median_turnover(self, provider, sym: str, asof: date) -> float | None:
        n = int(self.cfg["entry"]["liquidity_lookback"])
        data = getattr(provider, "data", None)
        if isinstance(data, dict):          # backtest: one rolling series per symbol, then lookups
            df = data.get(sym)
            if df is None:
                return None
            hit = self._turnover.get(sym)
            if hit is None or hit[0] != id(df):
                ser = (df["close"] * df["volume"]).rolling(n, min_periods=n).median()
                hit = self._turnover[sym] = (id(df), ser)
            v = hit[1].get(pd.Timestamp(asof))
            return None if v is None or v != v else float(v)
        df = provider.get_daily(sym, asof)
        if len(df) < n or df.index[-1].date() != asof:
            return None
        return float((df["close"] * df["volume"]).iloc[-n:].median())

    def prepare(self, asof: date, provider, symbols: list[str]) -> None:
        top = int(self.cfg["entry"]["liquidity_top_n"])
        vals = []
        for sym in symbols:
            try:
                v = self._median_turnover(provider, sym, asof)
            except Exception:  # noqa: BLE001 - one symbol's data must not stop the rank
                v = None
            if v is not None:
                vals.append((v, sym))
        vals.sort(reverse=True)
        self._liquid = {s for _, s in vals[:top]}

    # ---- signals -----------------------------------------------------------------------------
    def entry_signal(self, ctx: SymbolContext) -> Signal | None:
        c = self.cfg["entry"]
        if self._liquid is not None and ctx.symbol not in self._liquid:
            return None
        d = ctx.daily
        if len(d) < c["min_bars"]:
            return None
        close = d["close"]
        px = float(close.iloc[-1])
        trend = sma(close, c["trend_sma"]).iloc[-1]
        if trend != trend or px <= float(trend):
            return None
        r = float(rsi(close.iloc[-120:], c["rsi_period"]).iloc[-1])
        if r != r or r >= c["rsi_max"]:
            return None
        hi, lo = float(d["high"].iloc[-1]), float(d["low"].iloc[-1])
        ibs = (px - lo) / (hi - lo) if hi > lo else 0.5
        if ibs > c["max_ibs"]:
            return None
        a = float(atr(d["high"], d["low"], close, c["atr_period"]).iloc[-1])
        if a != a or a <= 0:
            return None
        stop = px - c["stop_atr_mult"] * a
        return Signal(ctx.symbol, self.name, "ENTRY", ctx.asof.isoformat(),
                      f"RSI{c['rsi_period']} {r:.1f} < {c['rsi_max']:g}, IBS {ibs:.2f}, close {px:.2f} > "
                      f"SMA{c['trend_sma']} {float(trend):.2f}, top-{c['liquidity_top_n']} liquidity",
                      score=0, stop=stop, ref_price=px,
                      meta={"rsi2": round(r, 1), "ibs": round(ibs, 2), "atr": round(a, 2)})

    def stop_level(self, ctx: SymbolContext, pos: Position) -> float | None:
        return pos.stop                      # fixed disaster stop, never trailed

    def exit_signal(self, ctx: SymbolContext, pos: Position) -> Signal | None:
        if pos.opened and ctx.asof < date.fromisoformat(pos.opened):
            return None
        x = self.cfg["exit"]
        close = ctx.daily["close"]
        px = float(close.iloc[-1])
        why = None
        if pos.stop and px <= pos.stop:
            why = f"close {px:.2f} <= disaster stop {pos.stop:.2f}"
        else:
            m = sma(close, x["exit_sma"]).iloc[-1]
            if m == m and px > float(m):
                why = f"close {px:.2f} > SMA{x['exit_sma']} {float(m):.2f} (snapback done)"
            elif pos.opened:
                held = int((ctx.daily.index >= pd.Timestamp(pos.opened)).sum())
                if held >= x["max_hold_days"]:
                    why = f"time stop: {held} sessions held"
        if why is None:
            return None
        return Signal(ctx.symbol, self.name, "EXIT", ctx.asof.isoformat(), why, ref_price=px, stop=pos.stop)

    def add_signal(self, ctx: SymbolContext, pos: Position) -> Signal | None:
        return None
