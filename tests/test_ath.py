"""All-time-high lookups for the screener (trader/data/ath.py, 2026-12-22)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from trader.data.ath import AthHistory, ath_info


def _df(highs, closes=None, start="2021-01-04"):
    idx = pd.bdate_range(start, periods=len(highs))
    closes = closes or [h - 1 for h in highs]
    return pd.DataFrame({"open": closes, "high": highs, "low": [c - 1 for c in closes], "close": closes,
                         "volume": 1e5}, index=idx)


class _Up:
    def __init__(self, df=None, fail=False):
        self.df, self.fail, self.calls = df, fail, []

    def _fetch(self, key, start, end):
        self.calls.append((key, start, end))
        if self.fail:
            raise RuntimeError("boom")
        d = self.df if self.df is not None else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        return d.loc[:pd.Timestamp(end)] if not d.empty else d


def test_ath_info_flags():
    assert ath_info(_df([10, 12, 11, 12.5], [9, 11, 10, 12.4]), None)["ath"] == "NEW ATH"
    r = ath_info(_df([10, 12, 11, 11.9], [9, 11, 10, 11.8]), None)
    assert r["ath"] == "near ATH" and r["from_ath_pct"] == pytest.approx(-1.67, abs=0.01)
    assert ath_info(_df([10, 12, 11, 11], [9, 11, 10, 10.5]), None)["ath"] == ""
    assert ath_info(_df([10, 12, 11, 12.5], [9, 11, 10, 12.4]), None)["ath_full"] is False


def test_older_peak_beats_the_cache():
    pre = {"high": 20.0, "date": "2018-01-15", "first": "2005-03-01", "before": "2021-01-04", "key": "K"}
    r = ath_info(_df([10, 12, 11, 12.5], [9, 11, 10, 12.4]), pre)
    assert r["ath"] == "" and r["ath_date"] == "2018-01-15" and r["from_ath_pct"] == pytest.approx(-38.0)
    assert r["ath_since"] == "2005-03-01" and r["ath_full"]
    low = dict(pre, high=8.0)
    assert ath_info(_df([10, 12, 11, 12.5], [9, 11, 10, 12.4]), low)["ath"] == "NEW ATH"


def test_history_is_fetched_once_and_reused(tmp_path):
    old = _df([50, 80, 60], start="2015-06-01")
    up = _Up(old)
    h = AthHistory(up, {"ABC": "NSE_EQ|1"}, tmp_path)
    r = h.pre_peak("ABC", date(2021, 1, 4))
    assert r["high"] == 80 and r["date"] == "2015-06-02" and r["first"] == "2015-06-01"
    assert up.calls == [("NSE_EQ|1", date(2000, 1, 1), date(2021, 1, 3))]
    h2 = AthHistory(_Up(fail=True), {"ABC": "NSE_EQ|1"}, tmp_path)     # new run: from the file
    assert h2.pre_peak("ABC", date(2021, 1, 4))["high"] == 80 and h2.fetched == 0
    assert h2.pre_peak("ABC", date(2020, 6, 1))["high"] == 80        # earlier cache start: still valid


def test_refetch_when_window_or_key_changes(tmp_path):
    up = _Up(_df([50, 80, 60], start="2015-06-01"))
    h = AthHistory(up, {"ABC": "NSE_EQ|1"}, tmp_path)
    h.pre_peak("ABC", date(2021, 1, 4))
    h.pre_peak("ABC", date(2022, 1, 3))                               # cache start moved later
    assert len(up.calls) == 2
    h_new = AthHistory(up, {"ABC": "NSE_EQ|2"}, tmp_path)             # new instrument key
    h_new.pre_peak("ABC", date(2022, 1, 3))
    assert len(up.calls) == 3 and up.calls[-1][0] == "NSE_EQ|2"


def test_listed_later_and_failures(tmp_path):
    h = AthHistory(_Up(), {"NEW": "NSE_EQ|9"}, tmp_path)             # no bars before the cache
    r = h.pre_peak("NEW", date(2023, 5, 2))
    assert r is not None and r["high"] is None
    assert ath_info(_df([10, 12]), r)["ath_full"]
    bad = AthHistory(_Up(fail=True), {"X": "NSE_EQ|3"}, tmp_path)
    assert bad.pre_peak("X", date(2021, 1, 4)) is None                # caller falls back to the cache
    assert AthHistory(_Up(), {}, tmp_path).pre_peak("NOKEY", date(2021, 1, 4)) is None
