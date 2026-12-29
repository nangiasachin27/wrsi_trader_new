"""Bullish divergence + RSI range shift on the same low (trader/core/divergence_shift.py)."""
from datetime import date

import numpy as np
import pandas as pd

from trader.core import divergence_shift as ds
from trader.core.calendar import TradingCalendar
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
        assert detect(d, "D", {"price": "wick"}).kind in ("bullish", "bearish")          # a newer bearish one may win in detect()


def test_age_grows_by_one_and_the_stop_stays_fixed():
    d, x = next((d, x) for d, x in HITS if x.age >= 2)
    y = ds.divergence_with_shift(d.iloc[:-1])
    assert y.age == x.age - 1 and y.since == x.since and y.stop == x.stop


def _cal(d, extra=()):
    return TradingCalendar(set(extra))


def _setup(d, f, stop):
    return ds.DivergenceShift(str(d.index[f].date()), len(d) - f, "", 1, 1, 1, 1, 40, stop, False)


def _path(*bars):
    """flat 100s, then the given (open, high, low, close) bars after the first day (index 4)"""
    rows = [(100, 100, 100, 100)] * 5 + list(bars)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.bdate_range("2026-03-02", periods=len(rows))).astype(float)


def test_only_a_close_below_the_first_stop_sells():
    d = _path((100, 101, 94, 99))                                       # dips under 95, closes above
    p = ds.exit_plan(d, _setup(d, 4, 95), _cal(d))
    assert p.status == "holding, first stop" and not p.closed and (p.level_3r, p.stop_after_3r) == (115, 105)
    d = _path((100, 101, 94, 94.5))
    p = ds.exit_plan(d, _setup(d, 4, 95), _cal(d))
    assert p.status.startswith("SELL at the next open") and not p.closed
    d = _path((100, 101, 94, 94.5), (96, 120, 96, 120))
    assert ds.exit_plan(d, _setup(d, 4, 95), _cal(d)).closed


def test_reaching_3r_raises_the_stop_to_plus_1r():
    d = _path((100, 115, 100, 112), (112, 112, 106, 107))
    p = ds.exit_plan(d, _setup(d, 4, 95), _cal(d))
    assert p.stop_now == 105 and p.status.startswith("3R reached")
    d = _path((100, 115, 100, 112), (112, 112, 100, 104))
    assert ds.exit_plan(d, _setup(d, 4, 95), _cal(d)).status == "SELL at the next open: closed below 105.00"


def test_new_setup_uses_the_close_and_exit_by_is_session_60():
    d = _path()
    p = ds.exit_plan(d, _setup(d, 4, 95), _cal(d))                      # first day = last bar, Friday 6 March
    assert p.status == "NEW: buy at the next open" and not p.entry_known and p.entry == 100
    assert p.exit_by == str(pd.bdate_range("2026-03-09", periods=60)[-1].date())
    q = ds.exit_plan(d, _setup(d, 4, 95), _cal(d, [date(2026, 3, 10)]))   # one holiday: a session later
    assert q.exit_by == str(pd.bdate_range("2026-03-09", periods=61)[-1].date())
    e = _path((100, 100, 100, 100))
    assert ds.exit_plan(e, _setup(e, 4, 95), _cal(e)).exit_by == p.exit_by


def test_time_exit_is_announced_a_day_early_then_closed():
    d = _path(*[(100, 101, 99, 100)] * 59)
    p = ds.exit_plan(d, _setup(d, 4, 95), _cal(d))
    assert p.status.startswith("SELL at the next session's close") and not p.closed
    d = _path(*[(100, 101, 99, 100)] * 60)
    p = ds.exit_plan(d, _setup(d, 4, 95), _cal(d))
    assert p.closed and p.exit_by == str(d.index[-1].date())


def test_a_failed_setup_stays_listed_until_its_sell_signal():
    d, x = next((d, x) for d, x in HITS if x.age == 1)
    ix = pd.bdate_range(d.index[-1], periods=4)[1:]
    c = float(d["close"].iloc[-1])
    more = pd.DataFrame([(c, c, c, c), (c, c, x.stop * .9, x.stop * .9), (x.stop * .9,) * 4], index=ix,
                        columns=["open", "high", "low", "close"]).assign(volume=1e6)
    e = pd.concat([d, more])
    cal = TradingCalendar(set())
    assert any(y.since == x.since for y in ds.setups_since(e))
    assert ds.divergence_with_shift(e.iloc[:-1]) is None                 # no longer "in place" ...
    y, p = ds.open_trades(e.iloc[:-1], None, cal)[0]                        # ... but the sell signal is shown
    assert y.since == x.since and p.status.startswith("SELL at the next open")
    assert all(z.since != x.since for z, _ in ds.open_trades(e, None, cal))


def test_opening_below_the_stop_is_not_a_trade():
    d = _path((94, 99, 94, 98))
    assert ds.exit_plan(d, _setup(d, 4, 95), _cal(d)).closed


def test_list_covers_the_whole_universe_and_skips_stale_stocks(capsys):
    from trader.core.config import load_settings
    from trader.data.historical import HistoricalProvider
    from trader.screener import divergence_shift_list, print_divergence_shift
    cal = TradingCalendar(set())
    d, x = next((d, ds.open_trades(d, None, cal)[0][0]) for d, _ in HITS if len(ds.open_trades(d, None, cal)) == 1)
    df = divergence_shift_list(load_settings(), HistoricalProvider({"AAA": d, "OLD": d.iloc[:-1]}), d.index[-1].date(),
                               ["AAA", "OLD", "NONE"], cal)
    assert list(df["symbol"]) == ["AAA"] and df["age"].iloc[0] == x.age
    r = df.iloc[0]
    assert r.level_3R > r.stop_after_3R > r.first_stop
    print_divergence_shift(df, 3, TradingCalendar({date(2024, 1, 26)}))
    out = capsys.readouterr().out
    assert "Exit rule:" in out and "holidays yet" in out
    print_divergence_shift(df.iloc[:0], 3)
    assert "none" in capsys.readouterr().out
