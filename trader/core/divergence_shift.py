"""Bullish RSI divergence and RSI range shift at the SAME swing low, daily bars (2026-12-26).

  divergence   price makes a lower low, RSI a higher low (trader/core/divergence.py, bullish side only)
               Taken on candle LOWS, unlike divergence.py which uses closes: this pattern is a dip under
               the old low that is bought back. Rechecked 2026-12-29 with this exit rule: lows +3.1% a
               trade (400 trades, + in 2021-23 and 2024-26), closes +0.6% (207 trades, - in 2024-26)
  range shift  RSI crosses above 40, comes back, holds there and turns up (PriceAction.rsi_shift)
  together     the RSI retest low and the second divergence low are at most `max_apart` bars apart,
               and both are recent (`recent` bars)

Study (point-in-time Nifty 500, 2021-26, buy next open, stop just under the swing low, 3R target, after
costs): +1.9% a trade on 421 trades against +0.3% for divergence alone and -0.1% for the shift alone, but
only 38% winners and not proven. Notes: claude/divergence-plus-range-shift-test.md in the project.

Exit rule (exit_plan, 2026-12-26; +4.1% a trade on the same 421 trades, best of many exits tried):
  1. first stop under the swing low: sell at the next open after a CLOSE below it
  2. price reaches 3R: don't sell, raise the stop to entry + 1R (still on a close)
  3. sell what is left on the 60th session (the entry day is session 1)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trader.core.divergence import COMMON, DEFAULTS, _find, _swings
from trader.core.indicators import rsi
from trader.core.price_action import PriceAction

MAX_AGE = 15                    # a setup is dropped this many sessions after its first day
REACH_R, LOCK_R, HOLD = 3.0, 1.0, 60      # exit rule: at 3R the stop goes to +1R; out on session 60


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
    broken: bool                # a close below the stop since then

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


def _params(cfg: dict | None) -> dict:
    cfg = cfg or {}
    return {**COMMON, **{k: cfg[k] for k in COMMON if k in cfg}, **DEFAULTS["D"],
            **(cfg.get("timeframe_params") or {}).get("D", {})}


def _setup(daily: pd.DataFrame, r: np.ndarray, f: int, hit: tuple) -> DivergenceShift:
    """The setup whose first day is bar f, described as of the last bar."""
    i, j, sh = hit
    low, n = daily["low"].to_numpy(dtype=float), len(daily)
    stop = float(low[j:f + 1].min()) * 0.999
    return DivergenceShift(str(daily.index[f].date()), n - f, str(daily.index[j].date()), float(low[i]), float(low[j]),
                           float(r[i]), float(r[j]), float(sh.retest_rsi), round(stop, 2),
                           bool((daily["close"].to_numpy(dtype=float)[f + 1:] < stop).any()))


def divergence_with_shift(daily: pd.DataFrame, cfg: dict | None = None, *, recent: int = 10,
                          max_apart: int = 2) -> DivergenceShift | None:
    """The setup that is in place on the last row of `daily`, or None. cfg: the rsi_divergence settings."""
    if daily is None or len(daily) < 60:
        return None
    p, n = _params(cfg), len(daily)
    r = rsi(daily["close"], p["rsi_period"]).to_numpy(dtype=float)
    hit, back = _on(daily, r, p, recent, max_apart), 0
    if hit is None:
        return None
    while back < MAX_AGE and (x := _on(daily.iloc[:n - back - 1], r[:n - back - 1], p, recent, max_apart)):
        hit, back = x, back + 1
    return None if back >= MAX_AGE else _setup(daily, r, n - 1 - back, hit)


def setups_since(daily: pd.DataFrame, cfg: dict | None = None, *, sessions: int = HOLD, recent: int = 10,
                 max_apart: int = 2) -> list[DivergenceShift]:
    """Every setup whose first day is within the last `sessions` + 1 sessions, oldest first - also those
    that have failed since, so an open trade can be followed to its exit."""
    if daily is None or len(daily) < 60:
        return []
    p, n, out = _params(cfg), len(daily), []
    r = rsi(daily["close"], p["rsi_period"]).to_numpy(dtype=float)
    before = True                                         # unknown before the window: not counted as new
    for t in range(max(59, n - sessions - 2), n):
        hit = _on(daily.iloc[:t + 1], r[:t + 1], p, recent, max_apart)
        if hit and not before:
            out.append(_setup(daily, r, t, hit))
        before = hit is not None
    return out


@dataclass
class ExitPlan:
    entry: float                # open of the session after `since`; today's close while that is still to come
    entry_known: bool
    level_3r: float
    stop_after_3r: float
    stop_now: float
    exit_by: str                # date of session 60
    status: str
    closed: bool                # the rules sold it before today's session


def open_trades(daily: pd.DataFrame, cfg: dict | None, calendar) -> list[tuple[DivergenceShift, ExitPlan]]:
    """What to act on for one stock: the earliest setup still held under the exit rule and, if there is
    one, today's new setup (even while an earlier one is held)."""
    live = [(x, p) for x in setups_since(daily, cfg) if not (p := exit_plan(daily, x, calendar)).closed]
    return live[:1] + [z for z in live[1:] if z[0].age == 1]


def exit_plan(daily: pd.DataFrame, x: DivergenceShift, calendar) -> ExitPlan:
    """The exit rule applied to a setup, as if bought at the open of the session after x.since."""
    f = daily.index.get_loc(pd.Timestamp(x.since))
    o, h, c = (daily[k].to_numpy(dtype=float) for k in ("open", "high", "close"))
    n, known = len(daily), f + 1 < len(daily)
    entry = float(o[f + 1]) if known else float(c[-1])
    risk = max(entry - x.stop, entry * 0.01)              # a tiny stop distance counts as 1%
    l3, lock = entry + REACH_R * risk, entry + LOCK_R * risk
    first = daily.index[f + 1].date() if known else calendar.next_trading_day(daily.index[-1].date())
    held = [t.date() for t in daily.index[f + 1:]] or [first]
    over = known and len(held) >= HOLD
    day = held[-1]
    for _ in range(HOLD - len(held)):
        day = calendar.next_trading_day(day)
    if len(held) >= HOLD:
        day = held[HOLD - 1]
    stop, reached, sold = x.stop, None, None
    if known and entry <= x.stop:
        return ExitPlan(entry, True, l3, lock, stop, str(day), "not bought: opened at/below the stop", True)
    for j in range(f + 1, min(n, f + 1 + HOLD)):
        if c[j] < stop:
            sold = j
            break
        if reached is None and h[j] >= l3:
            reached, stop = j, max(stop, lock)
    if not known:
        status = "NEW: buy at the next open"
    elif sold is not None:
        status = f"SELL at the next open: closed below {stop:.2f}" if sold == n - 1 else \
            f"sold: closed below {stop:.2f} on {daily.index[sold].date()}"
    elif over:
        status = f"sold on {day}: session {HOLD}"
    elif len(held) == HOLD - 1 and known:
        status = f"SELL at the next session's close: session {HOLD}"
    elif reached is not None:
        status = f"3R reached {daily.index[reached].date()}: stop now {stop:.2f}"
    else:
        status = "holding, first stop"
    return ExitPlan(entry, known, l3, lock, stop, str(day), status,
                    (sold is not None and sold < n - 1) or (over and sold is None))
