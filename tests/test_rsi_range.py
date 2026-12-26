"""PriceAction.rsi_shift: RSI range shifts as cross-and-retest events on the RSI line
(bullish_range_shift @40 up, strong_bullish @60 up, bearish_range_shift @60 down,
strong_bearish @40 down)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import trader.core.price_action as pa
from trader.core.price_action import PriceAction


def _with_rsi(monkeypatch, path, lead=40, lead_val=50.0):
    full = np.r_[np.full(lead, lead_val), np.asarray(path, dtype=float)]
    idx = pd.bdate_range("2024-01-01", periods=len(full))
    c = np.full(len(full), 100.0)
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6}, index=idx)
    monkeypatch.setattr(pa, "rsi", lambda close, period: pd.Series(full[-len(close):], index=close.index))
    return df


# bullish range shift: 3 days under 40, cross, run to 52, back to 41.5 (support at 40), turn up
BULL = [36, 35, 37, 44, 48, 52, 47, 41.5, 45, 49]


def test_bullish_range_shift_cross_then_retest(monkeypatch):
    df = _with_rsi(monkeypatch, BULL)
    ev = PriceAction.rsi_shift(df, "bullish_range_shift")
    assert ev is not None and ev.level == 40 and ev.retest_rsi == 41.5 and ev.bias == "bullish"
    assert PriceAction.is_bullish_range_shift(df) and not PriceAction.is_strong_bullish(df)


@pytest.mark.parametrize("kind, path", [
    ("strong_bullish", [57, 56, 58, 63, 67, 70, 66, 61.0, 64, 68]),       # 60 becomes support
    ("bearish_range_shift", [64, 66, 63, 56, 52, 48, 53, 58.5, 55, 51]),  # 60 becomes resistance
    ("strong_bearish", [44, 43, 45, 37, 33, 30, 34, 38.0, 35, 31]),       # 40 becomes resistance
])
def test_other_three_kinds(monkeypatch, kind, path):
    df = _with_rsi(monkeypatch, path, lead_val=path[0])
    found = {k: v is not None for k, v in PriceAction.rsi_shifts(df).items()}
    assert found[kind] and sum(found.values()) == 1, found


def test_retest_may_dip_within_tolerance_but_not_through(monkeypatch):
    ok = _with_rsi(monkeypatch, [36, 35, 37, 44, 48, 52, 47, 41, 39.4, 43, 47])   # 39.4: within 1 pt
    assert PriceAction.is_bullish_range_shift(ok)
    bad = _with_rsi(monkeypatch, [36, 35, 37, 44, 48, 52, 47, 41, 38.5, 43, 47])  # 38.5: broke support
    assert not PriceAction.is_bullish_range_shift(bad)


def test_needs_time_below_a_move_away_and_a_turn(monkeypatch):
    one_day = _with_rsi(monkeypatch, [45, 46, 38, 44, 48, 52, 47, 41.5, 45, 49])   # only 1 bar below 40
    assert not PriceAction.is_bullish_range_shift(one_day)
    hug = _with_rsi(monkeypatch, [36, 35, 37, 41, 42, 41.5, 42.5, 41, 42, 43])     # never moved away
    assert not PriceAction.is_bullish_range_shift(hug)
    no_turn = _with_rsi(monkeypatch, [36, 35, 37, 44, 48, 52, 47, 43, 41.5])        # still falling
    assert not PriceAction.is_bullish_range_shift(no_turn)
    gone_below = _with_rsi(monkeypatch, BULL + [44, 38])                            # now below 40 again
    assert not PriceAction.is_bullish_range_shift(gone_below)


def test_recent_window(monkeypatch):
    old = _with_rsi(monkeypatch, BULL + [53, 56, 58, 55, 57, 59, 56, 58])          # turn was 9 bars ago
    assert not PriceAction.is_bullish_range_shift(old)                               # recent=5
    assert PriceAction.is_bullish_range_shift(old, recent=0)                         # any time since cross


def test_weekly_completed_weeks_and_validation():
    idx = pd.bdate_range("2022-01-03", "2026-12-02")                                 # ends on a Wednesday
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, len(idx))))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    for k, ev in PriceAction.rsi_shifts(df, "weekly").items():
        assert ev is None or ev.bar_date == "2026-11-27"                             # last completed week
    with pytest.raises(ValueError):
        PriceAction.rsi_shift(df, "bullish_range_shift", "monthly")
    with pytest.raises(ValueError):
        PriceAction.rsi_shift(df, "sideways")


def test_tolerance_zone_and_two_bar_dip(monkeypatch):
    # retest dips to 38.5 for two bars: a break with the default 1-pt tolerance, support with 2
    path = [36, 35, 37, 44, 48, 52, 47, 39.5, 38.5, 43, 47]
    df = _with_rsi(monkeypatch, path)
    assert not PriceAction.is_bullish_range_shift(df)
    ev = PriceAction.rsi_shift(df, "bullish_range_shift", tolerance=2)
    assert ev is not None and ev.retest_rsi == 38.5
    assert ev.cross_date == str(df.index[40 + 3].date())          # the original cross, not the dip


def test_per_kind_tolerance(monkeypatch):
    path = [57, 56, 58, 63, 67, 70, 66, 58.0, 57.5, 62, 66]           # strong bullish, holds 57-60
    df = _with_rsi(monkeypatch, path, lead_val=57)
    assert PriceAction.rsi_shifts(df)["strong_bullish"] is None
    got = PriceAction.rsi_shifts(df, tolerance={"bullish_range_shift": 2, "strong_bullish": 3})
    assert got["strong_bullish"] is not None and got["strong_bullish"].retest_rsi == 57.5


def test_weekly_holiday_week_counts_as_completed_with_a_calendar():
    from datetime import date

    from trader.core.calendar import TradingCalendar
    from trader.core.price_action import _tf_bars
    d = pd.DataFrame({k: 100.0 for k in ("open", "high", "low", "close", "volume")},
                     index=pd.bdate_range("2026-11-02", "2026-12-24"))
    hol = TradingCalendar({date(2026, 12, 25)})
    assert _tf_bars(d, "weekly", False).index[-1] == pd.Timestamp("2026-12-18")
    assert _tf_bars(d, "weekly", False, hol).index[-1] == pd.Timestamp("2026-12-25")
    assert _tf_bars(d.loc[:"2026-12-23"], "weekly", False, hol).index[-1] == pd.Timestamp("2026-12-18")


def test_scan_works_for_a_date_before_some_stocks_were_listed(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    for sym, start in (("RELIANCE", "2020-01-01"), ("TCS", "2026-01-01")):
        ix = pd.bdate_range(start, "2026-12-24", name="date")
        pd.DataFrame({k: 100.0 + pd.Series(range(len(ix)), index=ix) % 7 for k in ("open", "high", "low", "close", "volume")},
                     index=ix).to_csv(tmp_path / f"{sym}.csv")
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "rsi_shift_scan.py"), "--symbols", "RELIANCE,TCS",
                        "--date", "2025-06-02", "--data-dir", str(tmp_path)], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr
    assert "1 symbols scanned" in r.stdout and "1 not listed yet" in r.stdout
