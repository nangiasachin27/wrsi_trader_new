"""delta_flow filter (2026-12-25)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from trader.core.models import Signal
from trader.filters.base import build_filter
from trader.strategies.base import SymbolContext


class _Src:
    def __init__(self, vals):
        self.vals, self.asked = vals, []

    def get(self, sym, day):
        self.asked.append((sym, day))
        v = self.vals.get((sym, day))
        return None if v is None else {"delta_pct": v, "delta": int(v * 100)}


def _f(vals, **cfg):
    f = build_filter("delta_flow", {"enabled": True, "mode": "filter", "min_delta_pct": 10.0,
                                    "missing": "allow", **cfg})
    f._source, f._source_ready = _Src(vals), True
    return f


def _sig(sym="ABC", day="2026-12-22"):
    return Signal(sym, "gfs", "ENTRY", day, "test", stop=90.0, ref_price=100.0)


def _ctx(day=date(2026, 12, 23)):
    idx = pd.bdate_range(end=pd.Timestamp(day), periods=5)
    return SymbolContext("ABC", pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}, index=idx),
                         day, None)


def test_filter_mode_blocks_below_threshold():
    f = _f({("ABC", date(2026, 12, 22)): 25.0})
    r = f.evaluate(_sig(), _ctx())
    assert r.passed and r.score == pytest.approx(0.75) and "+25.0%" in r.reason
    f2 = _f({("ABC", date(2026, 12, 22)): 5.0})
    r2 = f2.evaluate(_sig(), _ctx())
    assert not r2.passed and "< 10%" in r2.reason


def test_uses_the_signal_day_not_the_trigger_day():
    f = _f({("ABC", date(2026, 12, 22)): 30.0, ("ABC", date(2026, 12, 23)): -40.0})
    assert f.evaluate(_sig(day="2026-12-22"), _ctx(date(2026, 12, 23))).passed      # alert day 22nd
    assert f._source.asked == [("ABC", date(2026, 12, 22))]


def test_rank_mode_never_blocks_and_scores():
    f = _f({("ABC", date(2026, 12, 22)): -30.0}, mode="rank")
    r = f.evaluate(_sig(), _ctx())
    assert r.passed and r.score == pytest.approx(0.2)
    assert _f({("ABC", date(2026, 12, 22)): 80.0}, mode="rank").evaluate(_sig(), _ctx()).score == 1.0
    assert f.max_score() == 1.0


def test_missing_data_policy_and_data_start():
    r = _f({}).evaluate(_sig(), _ctx())
    assert r.passed and r.contributes_to_score is False
    assert not _f({}, missing="block").evaluate(_sig(), _ctx()).passed
    assert _f({}, missing="block", mode="rank").evaluate(_sig(), _ctx()).passed     # rank never blocks
    f = _f({("ABC", date(2021, 6, 1)): 50.0})
    r = f.evaluate(_sig(day="2021-06-01"), _ctx(date(2021, 6, 2)))
    assert r.passed and r.contributes_to_score is False and f._source.asked == []   # before data_start


def test_disabled_and_config_file():
    import json
    from trader.core.config import ROOT
    cfg = json.loads((ROOT / "config/filters/delta_flow.json").read_text())
    assert cfg["enabled"] is False and cfg["mode"] in ("filter", "rank")
    f = build_filter("delta_flow", cfg)
    assert f.evaluate(_sig(), _ctx()).passed and f.max_score() == 0.0
