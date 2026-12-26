from __future__ import annotations

import pandas as pd

from trader.core.divergence import detect_all
from trader.core.models import Signal
from trader.filters.base import Filter, FilterResult, register
from trader.strategies.base import SymbolContext

SCORE = {"bullish": 1.0, "none": 0.5, "bearish": 0.0}


@register("rsi_divergence")
class RsiDivergenceFilter(Filter):
    """RSI divergence filter (2026-12-26, user spec). Definitions: trader/core/divergence.py.

    mode "filter": block the entry if ANY timeframe in `timeframes` shows a kind that is not in
                   `allow` (default ["bullish", "none"] = only a bearish divergence blocks;
                   ["bullish"] = every timeframe must show a bullish divergence).
    mode "rank":   never block, only score.
    score: bullish 1, none 0.5, bearish 0, averaged over the timeframes.
    A timeframe without enough history counts as "none".

    Read on the signal's own day (for buy-stop strategies the alert candle's day), so the trigger
    session is never seen."""

    def describe(self) -> str:
        c = self.cfg
        return (f"mode={c.get('mode', 'filter')}, timeframes={','.join(c.get('timeframes', ['D']))}, "
                f"allow={','.join(c.get('allow', ['bullish', 'none']))}")

    def max_score(self) -> float:
        return 1.0 if self.enabled else 0.0

    def evaluate(self, signal: Signal, ctx: SymbolContext) -> FilterResult:
        if not self.enabled:
            return FilterResult(True, "disabled")
        daily = ctx.daily
        if signal.asof:
            daily = daily.loc[:pd.Timestamp(str(signal.asof)[:10])]
        res = detect_all(daily, self.cfg.get("timeframes", ["D"]), self.cfg, ctx.calendar)
        allow = self.cfg.get("allow", ["bullish", "none"])
        ok = self.cfg.get("mode", "filter") == "rank" or all(d.kind in allow for d in res.values())
        return FilterResult(ok, "RSI divergence " + "; ".join(d.describe() for d in res.values()),
                            score=sum(SCORE[d.kind] for d in res.values()) / len(res),
                            meta={"rsi_divergence": {t: d.kind for t, d in res.items()}})
