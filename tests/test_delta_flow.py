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

    def get_window(self, sym, days):
        return self.get(sym, days[0]) if len(days) == 1 else None


def _f(vals, **cfg):
    f = build_filter("delta_flow", {"enabled": True, "mode": "filter", "min_delta_pct": 10.0,
                                    "missing": "allow", **cfg})
    f._source, f._source_ready = _Src(vals), True
    return f


def _sig(sym="ABC", day="2026-12-22"):
    return Signal(sym, "gfs", "ENTRY", day, "test", stop=90.0, ref_price=100.0)


def _ctx(day=date(2026, 12, 23), n=10):
    idx = pd.bdate_range(end=pd.Timestamp(day), periods=n)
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


class _WinSrc:
    def __init__(self):
        self.asked = []

    def get_window(self, sym, days):
        self.asked.append(list(days))
        return {"delta_pct": 15.0 if len(days) == 5 else -20.0, "delta": 1}


def test_weekly_strategy_uses_its_delta_days():
    from trader.filters.delta_flow import session_days
    f = build_filter("delta_flow", {"enabled": True, "mode": "filter", "min_delta_pct": 10.0})
    f._source, f._source_ready = _WinSrc(), True
    f.bind_strategy_cfgs({"weekly_rsi_sma20": {"delta_days": 5}, "gfs": {}})
    ctx = _ctx(date(2026, 12, 23))                     # 10 business days ending 23 Dec
    wk = Signal("ABC", "weekly_rsi_sma20", "ENTRY", "2026-12-22", "t")
    r = f.evaluate(wk, ctx)
    assert r.passed and "over 5 days to 2026-12-22" in r.reason
    assert f._source.asked[-1] == session_days(ctx.daily, date(2026, 12, 22), 5)
    assert f._source.asked[-1][-1] == date(2026, 12, 22) and len(f._source.asked[-1]) == 5   # no trigger day
    d1 = Signal("ABC", "gfs", "ENTRY", "2026-12-22", "t")
    assert not f.evaluate(d1, ctx).passed and f._source.asked[-1] == [date(2026, 12, 22)]


def test_session_days_edges():
    from trader.filters.delta_flow import session_days, window_days
    ctx = _ctx(date(2026, 12, 23))
    assert session_days(ctx.daily, date(2026, 12, 23), 3) == [date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23)]
    assert session_days(ctx.daily, date(2026, 12, 23), 50) == []        # not enough bars -> no data
    assert session_days(ctx.daily, date(2026, 12, 24), 2) == []         # signal day not in the bars
    assert window_days(None) == 1 and window_days({"delta_days": "x"}) == 1 and window_days({"delta_days": 5}) == 5
