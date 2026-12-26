"""Reusable price-action building blocks (2026-12-04).

`PriceAction` is a namespace of static methods any strategy or filter can call on a symbol's
daily bars. Every method looks only at bars up to and including the queried one (no look-ahead).

    PriceAction.change_of_polarity(...)   CIP: a broken level being retested from the other side
    PriceAction.is_sideways(...)          one shared definition of a sideways market
    PriceAction.bullish_alert(...)        is this candle a bullish reversal pattern?
    PriceAction.last_bullish_low(...)     low of the most recent bullish candle (trailing stops)
    PriceAction.rsi_shift(...)            RSI range shift: cross of 40/60 then a retest that holds
                                          (bullish_range_shift, strong_bullish, bearish_range_shift,
                                          strong_bearish), daily or weekly RSI14
    PriceAction.rsi_shifts(...)           all four at once
    PriceAction.is_bullish_range_shift(...), is_strong_bullish(...),
    PriceAction.is_bearish_range_shift(...), is_strong_bearish(...)   the same, as booleans

Add new methods here rather than inside a strategy, so the definitions stay identical everywhere.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from trader.core.candlestick import detect_patterns
from trader.core.config import ROOT
from trader.core.indicators import adx, atr, candles_for_timeframe, rsi

DEFAULT_BULLISH = ("hammer", "bullish_engulfing", "piercing_line", "morning_star", "bullish_harami")


@lru_cache(maxsize=4)
def _pattern_cfg(path: str = "config/candlestick_patterns.json") -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@dataclass
class CIPEvent:
    """A change of polarity that is being RETESTED on the queried bar.
    direction "up":   resistance broken upward, now retested from above as support.
    direction "down": support broken downward, now retested from below as resistance."""
    direction: str
    zone_low: float
    zone_high: float
    breakout_idx: int        # positional index (in the bars passed) of the breakout candle
    breakout_date: str
    extreme: float           # furthest price reached between breakout and retest
    move_atr: float          # (extreme - zone edge) in ATRs - how far it ran before coming back
    retest_idx: int
    touches: int             # zone strength from the level engine

    @property
    def level(self) -> float:
        return self.zone_high if self.direction == "up" else self.zone_low


RSI_SHIFTS = {                      # kind -> (level, direction)
    "bullish_range_shift": (40.0, "up"),     # out of the bearish range: 40 becomes support
    "strong_bullish": (60.0, "up"),          # into the bullish range: 60 becomes support
    "bearish_range_shift": (60.0, "down"),   # out of the bullish range: 60 becomes resistance
    "strong_bearish": (40.0, "down"),        # into the bearish range: 40 becomes resistance
}


@dataclass
class RSIShift:
    """One RSI range-shift event - a change of polarity on the RSI line itself.
    "up" at level L:   RSI stayed below L for >= min_beyond bars, crossed above L, moved away
                       (above L + band), came back to within `band` points of L without closing
                       more than `tolerance` below it (the retest), and turned up again.
    "down" mirrors it: above L, crossed below, moved away, came back up to L and was capped."""
    kind: str
    timeframe: str
    level: float
    cross_date: str
    retest_date: str
    retest_rsi: float
    turned_date: str          # first bar after the retest where RSI moved away from L again
    rsi: float                # current RSI
    bar_date: str             # last bar used

    @property
    def bias(self) -> str:
        return "bullish" if self.kind in ("bullish_range_shift", "strong_bullish") else "bearish"


def _tf_bars(daily: pd.DataFrame, timeframe: str, include_partial: bool, calendar=None) -> pd.DataFrame:
    if timeframe not in ("daily", "weekly"):
        raise ValueError(f"timeframe must be 'daily' or 'weekly', got {timeframe!r}")
    bars = candles_for_timeframe(daily, timeframe)
    if timeframe == "weekly" and not include_partial and len(bars) and len(daily):
        last = pd.Timestamp(daily.index[-1])
        # unfinished week - unless a TradingCalendar says the rest of it is holidays (Thu 24 Dec 2026)
        if bars.index[-1].normalize() > last.normalize() and \
                not (calendar is not None and calendar.is_week_end(last.date())):
            bars = bars.iloc[:-1]
    return bars


class PriceAction:
    # ---- RSI range shift ------------------------------------------------------------------
    @staticmethod
    def rsi_shift(daily: pd.DataFrame, kind: str, timeframe: str = "daily", *, period: int = 14,
                  min_beyond: int = 2, band: float = 3.0, tolerance: float = 1.0, max_age: int = 30,
                  recent: int = 5, include_partial: bool = False, calendar=None) -> RSIShift | None:
        """Has the stock just done this RSI range shift? Returns the most recent qualifying event,
        or None.

        kind         bullish_range_shift (at 40, up) | strong_bullish (60, up) |
                     bearish_range_shift (60, down) | strong_bearish (40, down)
        timeframe    "daily" or "weekly" (completed W-FRI weeks unless include_partial)
        calendar     TradingCalendar: a week whose remaining days are holidays counts as completed
        min_beyond   RSI must have been beyond the level (below it for "up") for at least this many
                     consecutive bars right before the cross
        band         the retest: RSI comes back to within `band` points of the level ...
        tolerance    ... without closing more than `tolerance` points through it (39 is still
                     "support at 40" with 1.0), and after the cross it must first have moved
                     more than `band` away (a cross that just hugs the level is not a retest)
        max_age      the cross must be at most this many bars ago
        recent       the turn after the retest must be within the last `recent` bars ("has just
                     done"); 0 = any time since the cross
        After the cross, RSI must never close more than `tolerance` through the level, and the
        current RSI must still be on the new side of it."""
        if kind not in RSI_SHIFTS:
            raise ValueError(f"kind must be one of {sorted(RSI_SHIFTS)}, got {kind!r}")
        level, direction = RSI_SHIFTS[kind]
        bars = _tf_bars(daily, timeframe, include_partial, calendar)
        if len(bars) < period * 3:
            return None
        r = rsi(bars["close"], period).to_numpy(dtype=float)
        t = len(r) - 1
        up = direction == "up"
        sgn = 1.0 if up else -1.0
        d = sgn * (r - level)                 # >0 = on the new side, <0 = beyond (old side)
        if np.isnan(d[t]) or d[t] <= 0:
            return None                       # not on the new side now
        for c in range(t - 1, max(min_beyond, t - max_age) - 1, -1):
            if not (d[c] > 0 and d[c - 1] <= 0):
                continue                      # c = first bar on the new side
            prior = d[c - min_beyond:c]
            if len(prior) < min_beyond or np.isnan(prior).any() or not (prior < 0).all():
                continue                      # a wiggle around the level (e.g. a retest dipping
                                              # just through it), not the cross out of the old range
            after = d[c:t + 1]
            if (after < -tolerance).any():
                break                         # fell back through the level: shift failed
            moved = False
            for i in range(c + 1, t):
                if d[i] > band:
                    moved = True
                    continue
                # retest: back within `band` of the level after moving away, turning on bar i+1
                if moved and d[i] <= band and d[i] <= d[i - 1] and d[i + 1] > d[i]:
                    if recent and (i + 1) < t - recent + 1:
                        continue
                    idx = bars.index
                    return RSIShift(kind, timeframe, level, str(idx[c].date()), str(idx[i].date()),
                                    round(float(r[i]), 2), str(idx[i + 1].date()), round(float(r[t]), 2),
                                    str(idx[t].date()))
            if (prior >= -tolerance).all():
                continue                      # the "old side" bars were only a dip inside the
                                              # tolerance zone - that's a retest of an earlier
                                              # cross, not a new one: look further back
            break                             # only the most recent cross counts
        return None

    @staticmethod
    def rsi_shifts(daily: pd.DataFrame, timeframe: str = "daily", *, tolerance=1.0, band=3.0,
                   **kw) -> dict:
        """All four kinds at once: {kind: RSIShift | None}. `tolerance` and `band` take a number
        (same for all kinds) or a dict per kind, e.g. tolerance={"bullish_range_shift": 2,
        "strong_bullish": 3}; kinds missing from a dict use the default (1.0 / 3.0)."""
        def pick(v, k, default):
            return v.get(k, default) if isinstance(v, dict) else v
        return {k: PriceAction.rsi_shift(daily, k, timeframe, tolerance=pick(tolerance, k, 1.0),
                                         band=pick(band, k, 3.0), **kw)
                for k in RSI_SHIFTS}

    @staticmethod
    def is_bullish_range_shift(daily: pd.DataFrame, timeframe: str = "daily", **kw) -> bool:
        return PriceAction.rsi_shift(daily, "bullish_range_shift", timeframe, **kw) is not None

    @staticmethod
    def is_strong_bullish(daily: pd.DataFrame, timeframe: str = "daily", **kw) -> bool:
        return PriceAction.rsi_shift(daily, "strong_bullish", timeframe, **kw) is not None

    @staticmethod
    def is_bearish_range_shift(daily: pd.DataFrame, timeframe: str = "daily", **kw) -> bool:
        return PriceAction.rsi_shift(daily, "bearish_range_shift", timeframe, **kw) is not None

    @staticmethod
    def is_strong_bearish(daily: pd.DataFrame, timeframe: str = "daily", **kw) -> bool:
        return PriceAction.rsi_shift(daily, "strong_bearish", timeframe, **kw) is not None

    # ---- change of polarity ---------------------------------------------------------------
    @staticmethod
    def change_of_polarity(daily: pd.DataFrame, zones: list, *, direction: str = "up", i: int = -1,
                           max_age: int = 30, min_move_atr: float = 1.5, retest_tol_atr: float = 0.25,
                           atr_period: int = 14, require_bullish_breakout: bool = True) -> CIPEvent | None:
        """Old resistance becomes new support (direction "up") - or old support becomes new
        resistance ("down") - and price is retesting it on bar i. Following the CIP definition,
        a break alone is NOT a CIP; it only counts once price comes back to the level and holds.

        For each zone (any object with .low/.high, e.g. trader.core.fractal_levels.Zone), "up":
          1. breakout: a candle b, 2..max_age bars before i, closes above zone.high while the
             candle before it closed at/below zone.high (bullish candle when
             require_bullish_breakout);
          2. holds: no close below zone.low between b and i (a failed breakout cancels it);
          3. runs away: the highest high after b reaches zone.high + min_move_atr x ATR;
          4. retest on bar i: low <= zone.high + retest_tol_atr x ATR and close > zone.high.
        "down" mirrors every test. Returns the qualifying event nearest to price, else None."""
        if direction not in ("up", "down"):
            raise ValueError(f"direction must be 'up' or 'down', got {direction!r}")
        n = len(daily)
        t = i if i >= 0 else n + i
        if t < 3 or not zones:
            return None
        o, h, l, c = (daily[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        a = atr(daily["high"].iloc[max(0, t - 200):t + 1], daily["low"].iloc[max(0, t - 200):t + 1],
                daily["close"].iloc[max(0, t - 200):t + 1], atr_period).iloc[-1]
        if not a == a or a <= 0:
            return None
        tol = retest_tol_atr * a
        up = direction == "up"
        # nearest zone to price first: highest zone below the close (up) / lowest above it (down)
        cands = sorted((z for z in zones if (z.high < c[t] if up else z.low > c[t])),
                       key=lambda z: (-z.high if up else z.low))
        for z in cands:
            if up and not (l[t] <= z.high + tol and c[t] > z.high):
                continue
            if not up and not (h[t] >= z.low - tol and c[t] < z.low):
                continue
            for b in range(t - 2, max(0, t - max_age) - 1, -1):
                if b < 1:
                    break
                if up:
                    broke = c[b] > z.high and c[b - 1] <= z.high and (c[b] > o[b] or not require_bullish_breakout)
                else:
                    broke = c[b] < z.low and c[b - 1] >= z.low and (c[b] < o[b] or not require_bullish_breakout)
                if not broke:
                    continue
                seg = slice(b + 1, t)                       # bars between breakout and retest
                if up:
                    if (c[seg] < z.low).any():
                        break                               # failed breakout: no CIP on this zone
                    ext = float(np.max(h[b:t]))
                    move = (ext - z.high) / a
                else:
                    if (c[seg] > z.high).any():
                        break
                    ext = float(np.min(l[b:t]))
                    move = (z.low - ext) / a
                if move < min_move_atr:
                    break                                   # never ran away from the level
                return CIPEvent(direction, float(z.low), float(z.high), b, str(daily.index[b].date()),
                                ext, round(float(move), 2), t, int(getattr(z, "touches", 0)))
        return None

    # ---- market state ---------------------------------------------------------------------
    @staticmethod
    def is_sideways(daily: pd.DataFrame, i: int = -1, *, adx_period: int = 14, adx_max: float = 20.0,
                    lookback: int = 40, max_range_atr: float = 6.0, atr_period: int = 14) -> bool:
        """Sideways = no trend strength (ADX(adx_period) < adx_max on bar i) AND the last
        `lookback` bars up to i stayed inside a band no wider than max_range_atr x ATR."""
        n = len(daily)
        t = i if i >= 0 else n + i
        if t + 1 < max(lookback, 3 * adx_period):
            return False
        w = daily.iloc[max(0, t - 250):t + 1]
        ax = adx(w["high"], w["low"], w["close"], adx_period).iloc[-1]
        a = atr(w["high"], w["low"], w["close"], atr_period).iloc[-1]
        if not (ax == ax and a == a) or a <= 0 or ax >= adx_max:
            return False
        rng = float(w["high"].iloc[-lookback:].max() - w["low"].iloc[-lookback:].min())
        return rng <= max_range_atr * float(a)

    # ---- candles --------------------------------------------------------------------------
    @staticmethod
    def bullish_alert(daily: pd.DataFrame, i: int = -1, names=DEFAULT_BULLISH,
                      pattern_cfg: dict | None = None) -> list[str]:
        """Names of the bullish reversal patterns (config/candlestick_patterns.json detector)
        completed on bar i, restricted to `names`. Empty list = not an alert candle."""
        n = len(daily)
        t = i if i >= 0 else n + i
        if t < 0 or t >= n:
            return []
        cfg = pattern_cfg or _pattern_cfg()
        return [m.name for m in detect_patterns(daily, t, cfg)
                if m.direction == "bullish" and m.name in names]

    @staticmethod
    def last_bullish_low(daily: pd.DataFrame, since: pd.Timestamp | None = None) -> float | None:
        """Low of the most recent bullish candle (close > open), optionally only counting
        candles on/after `since`. None if there is none."""
        d = daily if since is None else daily[daily.index >= since]
        bull = d[d["close"] > d["open"]]
        return float(bull["low"].iloc[-1]) if len(bull) else None
