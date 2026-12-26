from __future__ import annotations

import logging
from datetime import date

from trader.core.models import Signal
from trader.filters.base import Filter, FilterResult, register
from trader.strategies.base import SymbolContext

log = logging.getLogger(__name__)


def window_days(strategy_cfg: dict | None) -> int:
    """Sessions in the delta window for this strategy: its config "delta_days" (default 1)."""
    try:
        return max(1, int((strategy_cfg or {}).get("delta_days", 1)))
    except (TypeError, ValueError):
        return 1


def session_days(daily, day: date, n: int) -> list[date]:
    """The last n trading days ending on `day`, from the stock's own daily bars (no later bars)."""
    if daily is None or len(daily) == 0:
        return [day] if n == 1 else []
    idx = [t.date() for t in daily.index if t.date() <= day]
    if not idx or idx[-1] != day:
        return [day] if n == 1 else []
    return idx[-n:] if len(idx) >= n else []


@register("delta_flow")
class DeltaFlowFilter(Filter):
    """Volume-delta filter (2026-12-25, user spec): buying vs selling pressure on the SIGNAL day,
    from the estimate in trader/data/delta.py (1-minute Upstox candles, tick rule):
    delta_pct = (volume of up-minutes - volume of down-minutes) / day's volume x 100, -100..+100.

    mode "filter": block the entry unless delta_pct >= min_delta_pct, and also score it.
    mode "rank":   never block; only add the score to the candidate's ranking.
    score = (delta_pct - rank_floor) / (rank_ceiling - rank_floor), clipped to 0..1
            (defaults -50 / +50: delta_pct 0 scores 0.5, +50 or more scores 1).

    Window: the strategy's config "delta_days" (default 1 = the signal day only; weekly_rsi_sma20
    uses 5 = the week of trading ending on the signal day, matching its weekly bars).

    The day used is the signal's own day (Signal.asof). For buy-stop strategies (gfs family) that is
    the alert candle's day, not the trigger session, so the backtest has no look-ahead.

    No value (before data_start - Upstox minute candles begin Jan 2022 - no UPSTOX_ACCESS_TOKEN, a
    failed fetch): "missing": "allow" passes the candidate and leaves it out of the ranking average
    (as if the filter weren't there); "block" rejects it. Results are cached per symbol and day in
    <cache_dir>/_delta/, so a backtest fetches each candidate-day from Upstox only once."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self._source = None
        self._source_ready = False

    def _src(self):
        if not self._source_ready:
            self._source_ready = True
            if self._source is None:
                try:
                    from trader.core.config import load_settings
                    from trader.screener import make_delta_source
                    self._source = make_delta_source(load_settings())
                except Exception as e:              # noqa: BLE001
                    log.warning("delta_flow: no data source (%s)", e)
                if self._source is None:
                    log.warning("delta_flow: no UPSTOX_ACCESS_TOKEN - every candidate counts as 'no data' "
                                "(missing=%s)", self.cfg.get("missing", "allow"))
        return self._source

    def describe(self) -> str:
        c = self.cfg
        return (f"mode={c.get('mode', 'filter')}, min_delta_pct={c.get('min_delta_pct')}, "
                f"missing={c.get('missing', 'allow')}")

    def max_score(self) -> float:
        return 1.0 if self.enabled else 0.0

    def _score(self, pct: float) -> float:
        lo, hi = float(self.cfg.get("rank_floor", -50.0)), float(self.cfg.get("rank_ceiling", 50.0))
        return min(1.0, max(0.0, (pct - lo) / (hi - lo))) if hi > lo else 0.5

    def evaluate(self, signal: Signal, ctx: SymbolContext) -> FilterResult:
        if not self.enabled:
            return FilterResult(True, "disabled")
        mode = self.cfg.get("mode", "filter")
        day = date.fromisoformat(str(signal.asof)[:10]) if signal.asof else ctx.asof
        n = window_days(self._strategy_cfgs.get(signal.strategy))
        days = session_days(ctx.daily, day, n)
        start = date.fromisoformat(self.cfg.get("data_start", "2022-01-01"))
        src = self._src() if days and days[0] >= start else None
        dv = src.get_window(signal.symbol, days) if src is not None else None
        if dv is None or dv.get("delta_pct") is None:
            ok = mode == "rank" or self.cfg.get("missing", "allow") == "allow"
            return FilterResult(ok, f"no delta data for {signal.symbol} ({n} day(s) to {day})", score=0.0,
                                contributes_to_score=False)
        pct = float(dv["delta_pct"])
        thr = float(self.cfg.get("min_delta_pct", 0.0))
        passed = mode == "rank" or pct >= thr
        why = (f"delta {pct:+.1f}% ({dv.get('delta', 0):+,} sh) "
               + (f"on {day}" if n == 1 else f"over {n} days to {day}"))
        if mode != "rank":
            why += f" {'>=' if passed else '<'} {thr:g}%"
        return FilterResult(passed, why, score=self._score(pct), meta={"delta_pct": pct, "delta": dv.get("delta")})
