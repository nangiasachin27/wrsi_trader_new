"""RSI divergence: trader/core/divergence.py and the rsi_divergence filter (2026-12-26)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

import trader.core.divergence as dv
from trader.core.divergence import detect, detect_all, timeframe_bars
from trader.core.models import Signal
from trader.filters.base import build_filter
from trader.strategies.base import SymbolContext

N, I, J = 80, 50, 70


def _case(monkeypatch, side, p1, p2, r1, r2, n=N, tail=50.0, on="close"):
    """Two swings at bars I and J (highs or lows) with chosen prices and RSI values, made by the closes
    or, with on="wick", by the candle highs / lows only."""
    idx = pd.bdate_range("2026-01-01", periods=n)
    hi, lo = np.full(n, 101.0), np.full(n, 99.0)
    hi, lo = hi - np.arange(n) * 1e-4, lo + np.arange(n) * 1e-4       # no accidental flat swings
    (hi if side == "high" else lo)[I], (hi if side == "high" else lo)[J] = p1, p2
    r = np.full(n, 50.0)
    r[I], r[J], r[J + 1:] = r1, r2, tail
    monkeypatch.setattr(dv, "rsi", lambda c, p: pd.Series(r[:len(c)], index=c.index))
    c = np.full(n, 100.0) if on == "wick" else hi - 1 if side == "high" else lo + 1
    if on == "close":
        c[I], c[J] = p1, p2
    return pd.DataFrame({"open": 100.0, "high": hi, "low": lo, "close": c, "volume": 1.0}, index=idx)


def test_bearish_higher_high_lower_rsi(monkeypatch):
    x = detect(_case(monkeypatch, "high", 110, 112, 70, 62), "D")
    assert (x.kind, x.rule, x.price1, x.price2, x.rsi1, x.rsi2, x.bars_ago) == \
        ("bearish", "highs", 110, 112, 70, 62, N - 1 - J)


def test_bullish_lower_low_higher_rsi(monkeypatch):
    x = detect(_case(monkeypatch, "low", 90, 88, 28, 35), "D")
    assert (x.kind, x.rule) == ("bullish", "lows")


def test_swings_are_taken_on_closes_and_wick_repeats_the_old_rule(monkeypatch):
    for side, p1, p2, r1, r2, kind in (("high", 110, 112, 70, 62, "bearish"), ("low", 90, 88, 28, 35, "bullish")):
        d = _case(monkeypatch, side, p1, p2, r1, r2, on="wick")          # only the wicks make the swings
        assert detect(d, "D").kind == "none"
        x = detect(d, "D", {"price": "wick"})
        assert x.kind == kind and "closing" not in x.describe()
        assert "closing" in detect(_case(monkeypatch, side, p1, p2, r1, r2), "D").describe()
    with pytest.raises(ValueError):
        detect(d, "D", {"price": "typical"})


def test_a_wick_one_day_after_the_closing_peak_is_not_a_second_peak(monkeypatch):
    """Highest close on one day, highest wick the day after with a lower RSI: the close decides."""
    d = _case(monkeypatch, "high", 110, 112, 75.3, 73.9)
    d.iloc[J + 1, d.columns.get_loc("high")] = 113.0
    r = pd.Series(50.0, index=d.index)
    r.iloc[I], r.iloc[J], r.iloc[J + 1] = 75.3, 73.9, 72.3
    monkeypatch.setattr(dv, "rsi", lambda c, p: r.iloc[:len(c)])
    assert detect(d, "D").kind == "none"                                   # 1.4 RSI points, under the 2 needed
    assert detect(d, "D", {"price": "wick"}).kind == "bearish"


def test_confirmation_is_not_divergence(monkeypatch):
    assert detect(_case(monkeypatch, "high", 110, 112, 62, 70), "D").kind == "none"
    assert detect(_case(monkeypatch, "low", 90, 88, 35, 28), "D").kind == "none"
    assert detect(_case(monkeypatch, "high", 110, 112, 63, 62), "D").kind == "none"     # under min_rsi_diff


def test_lower_high_higher_rsi_only_with_highs_rule(monkeypatch):
    d = _case(monkeypatch, "high", 112, 110, 62, 70, tail=65.0)
    assert detect(d, "D").kind == "none"
    x = detect(d, "D", {"bullish_rule": "highs"})
    assert (x.kind, x.rule) == ("bullish", "highs")
    with pytest.raises(ValueError):
        detect(d, "D", {"bullish_rule": "x"})


def test_no_lookahead_age_and_cancel(monkeypatch):
    d = _case(monkeypatch, "high", 110, 112, 70, 62)
    assert detect(d.iloc[:J + 3], "D").kind == "none"             # only 2 bars after the swing
    assert detect(d.iloc[:J + 4], "D").kind == "bearish"          # confirmed by the 3rd
    d = _case(monkeypatch, "high", 110, 112, 70, 62, n=J + 12)
    assert detect(d, "D").kind == "none"                          # 11 bars old, max_age 10
    d = _case(monkeypatch, "high", 110, 112, 70, 62, tail=75.0)
    assert detect(d, "D").kind == "none"                          # RSI has passed the first swing


def test_running_week_and_month_are_dropped():
    idx = pd.bdate_range("2026-01-01", "2026-12-23")              # a Wednesday
    d = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)
    assert timeframe_bars(d, "W").index[-1] == pd.Timestamp("2026-12-18")
    assert timeframe_bars(d, "M").index[-1] == pd.Timestamp("2026-11-30")
    assert timeframe_bars(d.loc[:"2026-12-18"], "W").index[-1] == pd.Timestamp("2026-12-18")
    r = detect_all(d.iloc[-20:], ["D", "W"])
    assert not r["W"].enough_data and r["W"].kind == "none"


def test_result_does_not_change_when_later_bars_are_added():
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 700)))
    d = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0},
                     index=pd.bdate_range("2024-01-01", periods=700))
    seen = 0
    for i in range(300, 690, 7):
        a = detect(d.iloc[:i], "D")
        seen += a.kind != "none"
        if a.kind != "none":
            assert pd.Timestamp(a.date2) <= d.index[i - 1 - 3]    # swing_k closed bars after it
    assert seen > 3


def _sig(day):
    return Signal("ABC", "gfs", "ENTRY", str(day), "t", stop=90.0, ref_price=100.0)


def _filter(**k):
    return build_filter("rsi_divergence", {"enabled": True, "mode": "filter", "timeframes": ["D"],
                                           "allow": ["bullish", "none"], **k})


def test_filter_blocks_bearish_and_ranks(monkeypatch):
    d = _case(monkeypatch, "high", 110, 112, 70, 62)
    day = d.index[-1].date()
    ctx = SymbolContext("ABC", d, day, None)
    r = _filter().evaluate(_sig(day), ctx)
    assert not r.passed and r.score == 0.0 and "bearish" in r.reason
    r = _filter(mode="rank").evaluate(_sig(day), ctx)
    assert r.passed and r.score == 0.0
    early = d.index[J + 2].date()                                 # signal day before the swing is confirmed
    r = _filter().evaluate(_sig(early), ctx)
    assert r.passed and r.score == 0.5                            # later bars in ctx are not used
    assert not _filter(allow=["bullish"]).evaluate(_sig(early), ctx).passed


def test_config_file_is_off_by_default():
    from trader.core.config import load_settings
    c = load_settings().filters["rsi_divergence"]
    assert c["enabled"] is False
    assert build_filter("rsi_divergence", c).max_score() == 0.0


def test_holiday_shortened_week_counts_as_completed_with_a_calendar():
    from datetime import date

    from trader.core.calendar import TradingCalendar
    d = pd.DataFrame({k: 100.0 for k in ("open", "high", "low", "close", "volume")},
                     index=pd.bdate_range("2026-11-02", "2026-12-24"))
    hol = TradingCalendar({date(2026, 12, 25)})
    assert timeframe_bars(d, "W").index[-1] == pd.Timestamp("2026-12-18")
    assert timeframe_bars(d, "W", hol).index[-1] == pd.Timestamp("2026-12-25")          # Friday is a holiday
    assert timeframe_bars(d, "W", TradingCalendar(set())).index[-1] == pd.Timestamp("2026-12-18")
    assert timeframe_bars(d.loc[:"2026-12-23"], "W", hol).index[-1] == pd.Timestamp("2026-12-18")
    assert timeframe_bars(d, "M", hol).index[-1] == pd.Timestamp("2026-11-30")
