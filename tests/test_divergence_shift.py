"""Bullish divergence + RSI range shift on the same low (trader/core/divergence_shift.py)."""
import numpy as np
import pandas as pd

from trader.core import divergence_shift as ds
from trader.core.divergence import detect
from trader.core.price_action import PriceAction


def _walks(n=150, bars=420):
    for seed in range(n):
        g = np.random.default_rng(seed)
        c = 100 * np.exp(np.cumsum(g.normal(-0.0004, 0.018, bars)))
        ix = pd.bdate_range("2024-01-01", periods=bars)
        yield pd.DataFrame({"open": c, "high": c * (1 + g.uniform(0, .012, bars)), "low": c * (1 - g.uniform(0, .012, bars)),
                            "close": c, "volume": 1e6}, index=ix)


def _hits():
    out = []
    for d in _walks():
        for t in range(200, len(d), 3):
            x = ds.divergence_with_shift(d.iloc[:t + 1])
            if x:
                out.append((d.iloc[:t + 1], x))
    return out


HITS = _hits()


def test_every_hit_is_a_lower_low_a_higher_rsi_low_and_a_shift_at_the_same_swing():
    assert len(HITS) >= 5
    for d, x in HITS:
        assert x.price2 < x.price1 and x.rsi2 >= x.rsi1 + 2 and x.retest_rsi >= 39
        sh = PriceAction.rsi_shift(d, "bullish_range_shift", recent=10)
        assert sh is not None
        assert 1 <= x.age <= ds.MAX_AGE and x.stop < x.price2
        assert detect(d, "D").kind in ("bullish", "bearish")          # a newer bearish one may win in detect()


def test_age_grows_by_one_and_the_stop_stays_fixed():
    d, x = next((d, x) for d, x in HITS if x.age >= 2)
    y = ds.divergence_with_shift(d.iloc[:-1])
    assert y.age == x.age - 1 and y.since == x.since and y.stop == x.stop


def test_touching_the_stop_marks_the_setup_broken():
    d, x = next((d, x) for d, x in HITS if x.age >= 2 and not x.broken)
    e = d.copy()
    e.iloc[-1, e.columns.get_loc("low")] = x.stop * 0.99
    y = ds.divergence_with_shift(e)
    assert y is None or y.broken


def test_list_covers_the_whole_universe_and_skips_stale_stocks():
    from trader.core.config import load_settings
    from trader.data.historical import HistoricalProvider
    from trader.screener import divergence_shift_list, print_divergence_shift
    d, x = next((d, x) for d, x in HITS if not x.broken)
    asof = d.index[-1].date()
    df = divergence_shift_list(load_settings(), HistoricalProvider({"AAA": d, "OLD": d.iloc[:-1]}), asof, ["AAA", "OLD", "NONE"])
    assert list(df["symbol"]) == ["AAA"] and df["age"].iloc[0] == x.age
    assert df["target_3R"].iloc[0] > df["close"].iloc[0] > df["stop"].iloc[0]
    print_divergence_shift(df, 3)
    print_divergence_shift(df.iloc[:0], 3)
