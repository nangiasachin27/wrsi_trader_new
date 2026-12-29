"""RSI divergence between price swings and RSI, on daily / weekly / monthly bars (2026-12-26).

Swings are taken on the CLOSING price (2026-12-29; candle highs / lows before that). RSI is calculated from
closes and never sees a wick, so price and RSI are now compared at the same moment. cfg "price": "wick"
gives the old reading back, to repeat a run made before that date.

Compares two confirmed price swings with the RSI on the SAME bars:
  bearish            price makes a HIGHER HIGH, RSI a LOWER HIGH  -> up-move is losing momentum
  bullish ("lows")   price makes a LOWER LOW,  RSI a HIGHER LOW   -> down-move is losing momentum
  bullish ("highs")  price makes a LOWER HIGH, RSI a HIGHER HIGH  -> optional variant, off by default
                     (most textbooks call this one HIDDEN BEARISH)
  none               neither

No look-ahead and no repainting: a swing counts only after `swing_k` later bars have closed, and the
unfinished week/month is never used. The reading therefore arrives swing_k bars after the swing.

A divergence is reported while its second swing is at most `max_age` bars old, and is cancelled once
RSI goes back past its value at the first swing (above it for bearish, below it for bullish). If both
kinds are active, the one with the newer second swing wins.

    from trader.core.divergence import detect, detect_all
    detect(daily, "D").kind                      # 'bullish' | 'bearish' | 'none'
    detect_all(daily, ["D", "W"])["W"].describe()
divergence_shift.py reuses _swings / _find on candle LOWS on purpose, see there.
Used by the rsi_divergence filter, the screener's div_D / div_W / div_M columns and
scripts/standalone/rsi_divergence.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trader.core.indicators import resample_ohlc, rsi

RULES = {"D": None, "W": "W-FRI", "M": "ME"}
# swing_k: bars each side of a swing | min_gap/max_gap: bars between the two swings
# max_age: how many bars old the second swing may be
DEFAULTS = {"D": {"swing_k": 3, "min_gap": 5, "max_gap": 60, "max_age": 10},
            "W": {"swing_k": 2, "min_gap": 3, "max_gap": 30, "max_age": 6},
            "M": {"swing_k": 2, "min_gap": 2, "max_gap": 18, "max_age": 4}}
COMMON = {"rsi_period": 14, "min_price_pct": 0.0, "min_rsi_diff": 2.0, "bullish_rule": "lows",
          "price": "close"}


@dataclass
class Divergence:
    kind: str                       # bullish | bearish | none
    timeframe: str
    rule: str = ""                  # highs | lows (which swings were compared)
    date1: str | None = None
    date2: str | None = None
    price1: float | None = None
    price2: float | None = None
    rsi1: float | None = None
    rsi2: float | None = None
    bars_ago: int | None = None     # age of the second swing
    enough_data: bool = True
    price: str = "close"            # what the swings were taken on: close | wick

    def describe(self) -> str:
        if not self.enough_data:
            return f"{self.timeframe}: not enough data"
        if self.kind == "none":
            return f"{self.timeframe}: none"
        up = self.rule == "highs"
        what = ("closing high" if up else "closing low") if self.price == "close" else ("high" if up else "low")
        return (f"{self.timeframe}: {self.kind} (price {what} {self.price1:.2f} -> {self.price2:.2f}, RSI "
                f"{self.rsi1:.1f} -> {self.rsi2:.1f}, {self.date1} -> {self.date2}, {self.bars_ago} bars ago)")


def timeframe_bars(daily: pd.DataFrame, timeframe: str, calendar=None) -> pd.DataFrame:
    """Completed bars only: the week/month still running on the last daily date is dropped. With a
    TradingCalendar, a week/month whose remaining days are all holidays counts as completed (e.g.
    Thursday 24 Dec 2026, Friday being a holiday); without one it is dropped until the next week."""
    rule = RULES[timeframe]
    if rule is None:
        return daily
    bars = resample_ohlc(daily, rule)
    if len(bars) and bars.index[-1].normalize() > daily.index[-1].normalize():
        last = daily.index[-1].date()
        done = calendar is not None and (calendar.is_week_end(last) if timeframe == "W"
                                         else calendar.is_month_end(last))
        if not done:
            bars = bars.iloc[:-1]
    return bars


def swing_prices(bars: pd.DataFrame, price: str = "close") -> tuple[np.ndarray, np.ndarray]:
    """(series for the peaks, series for the bottoms): the close for both, or high / low with "wick"."""
    if price not in ("close", "wick"):
        raise ValueError(f"price {price!r}: use close or wick")
    up, down = ("close", "close") if price == "close" else ("high", "low")
    return bars[up].to_numpy(dtype=float), bars[down].to_numpy(dtype=float)


def _swings(v: np.ndarray, k: int, first: int) -> list[int]:
    """Confirmed swing highs of v (pass -low for swing lows), oldest first."""
    out = []
    for j in range(max(k, first), len(v) - k):
        if v[j] > v[j - k:j].max() and v[j] >= v[j + 1:j + k + 1].max():
            out.append(j)
    return out


def _find(v: np.ndarray, r: np.ndarray, piv: list[int], p: dict, price_up: bool, rsi_up: bool) -> tuple | None:
    """Newest (i1, i2) where price (v) and RSI disagree in the asked direction."""
    n = len(v)
    for b in range(len(piv) - 1, 0, -1):
        j = piv[b]
        if n - 1 - j > p["max_age"]:
            return None
        for a in range(b - 1, -1, -1):
            i = piv[a]
            if j - i < p["min_gap"]:
                continue
            if j - i > p["max_gap"]:
                break
            if np.isnan(r[i]) or np.isnan(r[j]):
                continue
            chg = (abs(v[j]) / abs(v[i]) - 1) * 100
            if not (chg > p["min_price_pct"] if price_up else chg < -p["min_price_pct"]):
                continue
            d = r[j] - r[i]
            if not (d >= p["min_rsi_diff"] if rsi_up else -d >= p["min_rsi_diff"]):
                continue
            if v[i + 1:j].max() > max(v[i], v[j]):       # a more extreme swing lies between them
                continue
            later = r[j + 1:]
            if len(later) and (later.min() < r[i] if rsi_up else later.max() > r[i]):
                continue                                 # RSI has since undone the divergence
            return i, j
    return None


def detect(daily: pd.DataFrame, timeframe: str = "D", cfg: dict | None = None, calendar=None) -> Divergence:
    """Divergence as of the last row of `daily`. cfg: COMMON keys plus optional per-timeframe
    overrides under "timeframe_params", e.g. {"timeframe_params": {"D": {"swing_k": 2}}}."""
    timeframe = timeframe.upper()
    if timeframe not in RULES:
        raise ValueError(f"timeframe {timeframe!r}: use D, W or M")
    cfg = cfg or {}
    p = {**COMMON, **{k: cfg[k] for k in COMMON if k in cfg}, **DEFAULTS[timeframe],
         **(cfg.get("timeframe_params") or {}).get(timeframe, {})}
    if p["bullish_rule"] not in ("lows", "highs", "both"):
        raise ValueError(f"bullish_rule {p['bullish_rule']!r}: use lows, highs or both")
    bars = timeframe_bars(daily, timeframe, calendar) if daily is not None and len(daily) else None
    if bars is None or len(bars) < 2 * p["rsi_period"] + 2 * p["swing_k"] + p["min_gap"]:
        return Divergence("none", timeframe, enough_data=False)
    r = rsi(bars["close"], p["rsi_period"]).to_numpy(dtype=float)
    hi, lo = swing_prices(bars, p["price"])
    first = len(bars) - p["max_gap"] - p["max_age"] - 2 * p["swing_k"] - 1
    ph, pl = _swings(hi, p["swing_k"], first), _swings(-lo, p["swing_k"], first)
    found = []
    x = _find(hi, r, ph, p, price_up=True, rsi_up=False)
    if x:
        found.append(("bearish", "highs", hi, x))
    if p["bullish_rule"] in ("lows", "both"):
        x = _find(-lo, r, pl, p, price_up=False, rsi_up=True)
        if x:
            found.append(("bullish", "lows", lo, x))
    if p["bullish_rule"] in ("highs", "both"):
        x = _find(hi, r, ph, p, price_up=False, rsi_up=True)
        if x:
            found.append(("bullish", "highs", hi, x))
    if not found:
        return Divergence("none", timeframe)
    kind, rule, v, (i, j) = max(found, key=lambda f: f[3][1])
    d = [t.date().isoformat() for t in (bars.index[i], bars.index[j])]
    return Divergence(kind, timeframe, rule, d[0], d[1], round(float(v[i]), 2), round(float(v[j]), 2),
                      round(float(r[i]), 1), round(float(r[j]), 1), len(bars) - 1 - j,
                      price=p["price"])


def detect_all(daily: pd.DataFrame, timeframes: list[str], cfg: dict | None = None,
               calendar=None) -> dict[str, Divergence]:
    return {t.upper(): detect(daily, t, cfg, calendar) for t in timeframes}
