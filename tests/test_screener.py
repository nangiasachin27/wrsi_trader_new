"""Read-only screener (trader/screener.py, `python -m trader.cli scan`)."""
from __future__ import annotations

import pytest
import copy
from datetime import date

import numpy as np
import pandas as pd

from trader.core.calendar import TradingCalendar
from trader.core.config import ROOT, load_settings
from trader.data.historical import HistoricalProvider
from trader.screener import run_scan

S = load_settings()


def _data(n=40, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", "2026-12-04")
    syms = S.universe["lists"]["default"][:n] + ["NIFTY500"]
    out = {}
    for s in syms:
        c = 100 * np.exp(np.cumsum(rng.normal(rng.normal(0.0008, 0.0008), 0.018, len(idx))))
        o = c * (1 + rng.normal(0, 0.006, len(idx)))
        out[s] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.008, "low": np.minimum(o, c) * 0.992,
                               "close": c, "volume": 2e6}, index=idx)
    return out, idx


def _settings(data):
    s = copy.deepcopy(S)
    for k in list(s.universe["lists"]):
        s.universe["lists"][k] = [x for x in s.universe["lists"][k] if x in data]
    return s


def test_scan_is_read_only_and_reports_trade_plans(tmp_path):
    data, idx = _data()
    before = sorted(p.name for p in (ROOT / "state").glob("*")) if (ROOT / "state").exists() else []
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    cands, filt = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))
    after = sorted(p.name for p in (ROOT / "state").glob("*")) if (ROOT / "state").exists() else []
    assert before == after                                     # nothing written to state/
    assert not cands.empty
    for col in ("rank", "symbol", "strategy", "signal_close", "entry_min", "stop", "risk_pct", "qty", "value",
                "entry", "exit_mechanism", "exit_rules"):
        assert col in cands.columns
    assert "exit" not in cands.columns
    assert (cands["stop"] < cands["signal_close"]).all() and (cands["qty"] >= 0).all()
    assert cands["exit_mechanism"].str.len().min() > 10
    if not filt.empty:
        assert set(filt.columns) >= {"symbol", "strategy", "blocked_by", "reason"}


def test_scan_honours_strategy_selection():
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    s = _settings(data)
    first = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    one = first["strategy"].iloc[0]
    only, filt = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4), strategies=[one])
    assert set(only["strategy"]) == {one} and (filt.empty or set(filt["strategy"]) == {one})
    assert set(only["symbol"]) == set(first.loc[first["strategy"] == one, "symbol"])


def test_every_strategy_describes_its_exit():
    from trader.strategies.base import build_strategy
    for name, cfg in S.strategies.items():
        text = build_strategy(name, cfg).describe_exit()
        assert "see this strategy" not in text, name


def test_capital_option_scales_sizes_and_parses_amounts():
    from trader.screener import parse_money
    assert parse_money("5L") == 500000 and parse_money("2.5cr") == 25_000_000
    assert parse_money("1,00,000") == 100000 and parse_money("750k") == 750000
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    s = _settings(data)
    big = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4), capital=2_000_000)[0].set_index("symbol")
    base = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4))[0].set_index("symbol")
    common = big.index.intersection(base.index)
    assert len(common) and (big.loc[common, "qty"] >= base.loc[common, "qty"]).all()
    assert (big.loc[common, "qty"] > base.loc[common, "qty"]).any()


def test_candidates_carry_exit_mechanism_and_target_column():
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    cands = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    assert {"exit_mechanism", "target", "target_pct"} <= set(cands.columns)
    assert cands["exit_mechanism"].str.len().min() > 10
    has_t = cands[cands["target"].notna()]
    assert (has_t["strategy"].isin(["sr_reversal", "sr_bounce_breakout"])).all()


def test_sr_reversal_exit_plan_reads_the_target():
    from trader.core.models import Signal
    from trader.strategies.base import build_strategy
    st = build_strategy("sr_reversal", S.strategies["sr_reversal"])
    sig = Signal("AAA", "sr_reversal", "ENTRY", "2026-12-04", "x", 0.5, 95.0, 100.0, {"target": 110.0})
    assert st.exit_plan(sig) == ("target 110.00 (next resistance zone), else a close at/below the stop", 110.0)
    assert st.exit_plan(Signal("AAA", "sr_reversal", "ENTRY", "2026-12-04", "x", 0.5, 95.0, 100.0, {}))[1] is None


def test_scan_sizes_from_the_minimum_entry(monkeypatch):
    """2026-12-13: a strategy that only buys above a level (gfs: the alert high) is sized and its
    risk_pct / target_pct measured from that level, not from the signal close."""
    from trader.strategies.base import Strategy
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    base = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    monkeypatch.setattr(Strategy, "min_entry_price", lambda self, sig: float(sig.ref_price) * 1.02)
    up = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    r0, r1 = base.iloc[0], up.set_index(["symbol", "strategy"]).loc[(base.iloc[0]["symbol"], base.iloc[0]["strategy"])]
    assert r1["entry_min"] == pytest.approx(round(r0["signal_close"] * 1.02, 2), abs=0.02)
    assert r1["risk_pct"] == pytest.approx(round((r1["entry_min"] - r1["stop"]) / r1["entry_min"] * 100, 2), abs=0.02)
    assert r1["risk_pct"] > r0["risk_pct"] and r1["qty"] <= r0["qty"]
