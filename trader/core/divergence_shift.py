"""Bullish RSI divergence and RSI range shift at the SAME swing low, daily bars (2026-12-26).

  divergence   price makes a lower low, RSI a higher low (trader/core/divergence.py, bullish side only)
  range shift  RSI crosses above 40, comes back, holds there and turns up (PriceAction.rsi_shift)
  together     the RSI retest low and the second divergence low are at most `max_apart` bars apart,
               and both are recent (`recent` bars)

Study (point-in-time Nifty 500, 2021-26, buy next open, stop just under the swing low, 3R target, after
costs): +1.9% a trade on 421 trades against +0.3% for divergence alone and -0.1% for the shift alone, but
only 38% winners and not proven. Notes: claude/divergence-plus-range-shift-test.md in the project.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trader.core.divergence import COMMON, DEFAULTS, _find, _swings
from trader.core.indicators import rsi
from trader.core.price_action import PriceAction

MAX_AGE = 15                    # a setup is dropped this many sessions after its first day


@dataclass
class DivergenceShift:
    since: str                  # first day both were in place (the study bought at the next open)
    age: int                    # sessions since then, 1 = today is the first day
    low_date: str               # the swing low that made the divergence
    price1: float
    price2: float               # lower low
    rsi1: float
    rsi2: float                 # higher RSI low
    retest_rsi: float           # RSI low at the 40 level
    stop: float                 # just under the lowest low since the swing low, fixed on `since`
    broken: bool                # price has touched the stop since then

    def describe(self) -> str:
        return (f"price low {self.price1:.2f} -> {self.price2:.2f}, RSI {self.rsi1:.1f} -> {self.rsi2:.1f} on "
                f"{self.low_date}, held 40 at {self.retest_rsi:.1f}")


def _on(d: pd.DataFrame, r: np.ndarray, p: dict, recent: int, max_apart: int) -> tuple | None:
    """(i, j, shift) if both are in place on the last bar of d."""
    n = len(d)
    if n < 2 * p["rsi_period"] + 2 * p["swing_k"] + p["min_gap"] or not r[-1] > 40:
        return None                                       # the shift needs RSI above 40 now (cheap test first)
    low = d["low"].to_numpy(dtype=float)
    first = n - p["max_gap"] - p["max_age"] - 2 * p["swing_k"] - 1
    x = _find(-low, r[:n], _swings(-low, p["swing_k"], first), p, price_up=False, rsi_up=True)
    if x is None:
        return None
    sh = PriceAction.rsi_shift(d, "bullish_range_shift", "daily", recent=recent)
    if sh is None or abs(d.index.get_loc(pd.Timestamp(sh.retest_date)) - x[1]) > max_apart:
        return None
    return x[0], x[1], sh


def divergence_with_shift(daily: pd.DataFrame, cfg: dict | None = None, *, recent: int = 10,
                          max_apart: int = 2) -> DivergenceShift | None:
    """The setup as of the last row of `daily`, or None. cfg: the rsi_divergence settings."""
    if daily is None or len(daily) < 60:
        return None
    cfg = cfg or {}
    p = {**COMMON, **{k: cfg[k] for k in COMMON if k in cfg}, **DEFAULTS["D"],
         **(cfg.get("timeframe_params") or {}).get("D", {})}
    r = rsi(daily["close"], p["rsi_period"]).to_numpy(dtype=float)
    n = len(daily)
    now = _on(daily, r, p, recent, max_apart)
    if now is None:
        return None
    back = 0
    while back < MAX_AGE and _on(daily.iloc[:n - back - 1], r[:n - back - 1], p, recent, max_apart):
        back += 1
    if back >= MAX_AGE:
        return None
    f = n - 1 - back                                      # first day both were in place
    i, j, sh = _on(daily.iloc[:f + 1], r[:f + 1], p, recent, max_apart)
    low = daily["low"].to_numpy(dtype=float)
    stop = float(low[j:f + 1].min()) * 0.999
    return DivergenceShift(str(daily.index[f].date()), back + 1, str(daily.index[j].date()), float(low[i]), float(low[j]),
                           float(r[i]), float(r[j]), float(sh.retest_rsi), round(stop, 2),
                           bool((low[f + 1:] <= stop).any()))
