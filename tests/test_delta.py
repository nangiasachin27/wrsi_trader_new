"""Volume delta estimate (trader/data/delta.py, 2026-12-25)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from trader.data.delta import DeltaSource, delta_from_bars


def _bars(closes, vols, opens=None):
    idx = pd.date_range("2026-12-22 09:15", periods=len(closes), freq="1min")
    opens = opens or closes
    return pd.DataFrame({"open": opens, "high": closes, "low": closes, "close": closes, "volume": vols}, index=idx)


def test_tick_rule():
    # bar0 uses close vs open (open 99 -> up); then up, down, unchanged (falls back to close vs open = flat)
    r = delta_from_bars(_bars([100, 101, 100.5, 100.5], [10, 20, 5, 7], opens=[99, 100, 101, 100.5]))
    assert (r["buy_vol"], r["sell_vol"]) == (30, 5)
    assert r["delta"] == 25 and r["delta_pct"] == pytest.approx(25 / 42 * 100, abs=0.1)


def test_all_selling_and_empty():
    r = delta_from_bars(_bars([100, 99, 98], [5, 5, 5], opens=[101, 100, 99]))
    assert r["delta"] == -15 and r["delta_pct"] == -100.0
    assert delta_from_bars(_bars([], [])) is None
    assert delta_from_bars(_bars([1, 2], [0, 0])) is None


class _Up:
    c = {"base_url": "https://api.upstox.com"}

    def __init__(self, rows=None, fail=False):
        self.rows, self.fail, self.urls = rows or [], fail, []

    def _get(self, url, params=None):
        self.urls.append(url)
        if self.fail:
            raise RuntimeError("boom")
        return {"data": {"candles": self.rows}}


def _rows(day, closes, vols):
    t0 = pd.Timestamp(f"{day} 09:15", tz="Asia/Kolkata")
    return [[(t0 + pd.Timedelta(minutes=i)).isoformat(), c, c, c, c, v, 0] for i, (c, v) in enumerate(zip(closes, vols))]


def test_source_fetches_once_for_a_past_day(tmp_path):
    up = _Up(_rows("2026-12-22", [100, 101, 102, 101], [10, 10, 10, 30]))
    src = DeltaSource(up, {"ABC": "NSE_EQ|1"}, tmp_path)
    r = src.get("ABC", date(2026, 12, 22))
    assert r["delta"] == 20 - 30 and r["minutes"] == 4                # bar0 flat (open = close)
    assert "/minutes/1/2026-12-22/2026-12-22" in up.urls[0]
    again = DeltaSource(_Up(fail=True), {"ABC": "NSE_EQ|1"}, tmp_path).get("ABC", date(2026, 12, 22))
    assert again == r                                                   # from the stored file


def test_source_failures_return_none(tmp_path):
    assert DeltaSource(_Up(fail=True), {"ABC": "K"}, tmp_path).get("ABC", date(2026, 12, 22)) is None
    assert DeltaSource(_Up(), {}, tmp_path).get("NOKEY", date(2026, 12, 22)) is None
    assert DeltaSource(_Up([]), {"ABC": "K"}, tmp_path).get("ABC", date(2026, 12, 22)) is None


def test_empty_past_day_is_stored(tmp_path):
    up = _Up([])
    src = DeltaSource(up, {"ABC": "K"}, tmp_path)
    assert src.get("ABC", date(2026, 12, 22)) is None
    assert src.get("ABC", date(2026, 12, 22)) is None and len(up.urls) == 1       # not asked again


def test_combine_and_window(tmp_path):
    from trader.data.delta import combine
    a = {"buy_vol": 60, "sell_vol": 40, "volume": 110, "delta": 20}
    b = {"buy_vol": 10, "sell_vol": 50, "delta": -40}                     # older file: no "volume"
    r = combine([a, b])
    assert r["delta"] == -20 and r["volume"] == 170 and r["delta_pct"] == pytest.approx(-20 / 170 * 100, abs=0.1)
    assert combine([a, None]) is None and combine([]) is None

    class _Src(DeltaSource):
        def get(self, sym, day):
            return {date(2026, 12, 21): a, date(2026, 12, 22): b}.get(day)
    s = _Src(_Up(), {"X": "K"}, tmp_path)
    assert s.get_window("X", [date(2026, 12, 21), date(2026, 12, 22)])["delta"] == -20
    assert s.get_window("X", [date(2026, 12, 22)]) == b
