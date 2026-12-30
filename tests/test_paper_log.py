"""scripts/paper_log.py: the forward paper test."""
import copy
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_log as p  # noqa: E402
from trader.core.calendar import TradingCalendar  # noqa: E402
from trader.core.config import load_settings  # noqa: E402
from trader.core.models import Lot, PendingOrder, Position  # noqa: E402
from trader.portfolio.state import Portfolio, StateStore  # noqa: E402

CAL = TradingCalendar(set())


def _bars(days, n=20, px=100.0):
    d = pd.DataFrame({k: px for k in ("open", "high", "low", "close", "volume")}, index=pd.DatetimeIndex(days), dtype=float)
    return {f"S{i}": d.copy() for i in range(n)}


def _b(data):
    return p.Bars(lambda s: data[s])


def test_sessions_catch_up_and_skip_an_unlisted_holiday():
    data = _bars(["2027-01-22", "2027-01-25", "2027-01-27"])
    todo, wait = p.sessions_to_do(_b(data), list(data), date(2027, 1, 22), date(2027, 1, 27), CAL, 90)
    assert todo == [date(2027, 1, 25), date(2027, 1, 27)] and not wait


def test_a_day_with_missing_bars_waits_and_blocks_later_days():
    data = _bars(["2027-01-25", "2027-01-27", "2027-01-28"])
    for i in range(6):
        data[f"S{i}"] = data[f"S{i}"].drop(pd.Timestamp("2027-01-27"))        # 70% have it: not a holiday
    todo, wait = p.sessions_to_do(_b(data), list(data), date(2027, 1, 22), date(2027, 1, 28),
                                  TradingCalendar({date(2027, 1, 26)}), 90)
    assert todo == [date(2027, 1, 25)] and "2027-01-27" in wait
    todo, wait = p.sessions_to_do(_b(_bars(["2027-01-25"])), list(data), date(2027, 1, 25), date(2027, 1, 27), CAL, 90)
    assert todo == [] and wait                                               # today's bars are not there yet


def test_split_keeps_the_value_and_moves_stop_and_target(tmp_path):
    st = StateStore(tmp_path)
    pos = Position("S0", "gfs", [Lot(100, 1000.0, "2027-01-20")], 900.0, 1100.0, opened="2027-01-20",
                   meta={"target": 1300.0, "phase": "x", "initial_stop": 900.0})
    st.save_portfolio(Portfolio(5.0, {"S0": pos}))
    st.save_pending([PendingOrder("S0", "gfs", "EXIT", "2027-01-25", "2027-01-26", "r")])
    data = _bars(["2027-01-22", "2027-01-25", "2027-01-27"], px=220.0)        # 1:5 split, old prices rewritten
    p.adjust_for_splits(st, _b(data), date(2027, 1, 25), date(2027, 1, 27))
    q = st.load_portfolio(0).positions["S0"]
    assert q.qty == 500 and q.cost == pytest.approx(100_000) and q.stop == pytest.approx(180)
    assert q.meta["target"] == pytest.approx(260) and q.meta["phase"] == "x" and q.last_price == pytest.approx(220)
    assert st.load_pending()[0].exec_date == "2027-01-27"                    # was due on a holiday


def test_rules_stay_frozen_when_config_changes(tmp_path):
    s = load_settings()
    z, diff = p.freeze(s, tmp_path)
    assert diff == []
    t = copy.deepcopy(s)
    t.strategies["gfs"]["entry"]["weekly_rsi_min"] = 99
    t.strategies["agfs"]["_note"] = "only a comment"
    z, diff = p.freeze(t, tmp_path)
    assert diff == ["strategies/gfs"] and z["strategies"]["gfs"]["entry"]["weekly_rsi_min"] != 99
    x = p.settings_for(t, z, "gfs", True)
    assert list(x.strategies) == ["gfs"] and x.strategies["gfs"]["enabled"]
    assert x.strategies["gfs"]["entry"]["weekly_rsi_min"] != 99
    assert x.filters["rsi_divergence"]["enabled"] and x.filters["rsi_divergence"]["price"] == "close"
    assert not p.settings_for(t, z, "agfs", False).filters["rsi_divergence"]["enabled"]


def _signals(tmp_path, rows):
    pd.DataFrame([{**{c: None for c in p.SIGNAL_COLS}, **r} for r in rows]).to_csv(tmp_path / "signals.csv", index=False)


def test_repeat_signals_and_finished_rows(tmp_path, monkeypatch):
    s = load_settings()
    z, _ = p.freeze(s, tmp_path)
    _signals(tmp_path, [{"signal_date": d, "strategy": "gfs", "symbol": "S0", "div_D": "None"}
                        for d in ("2027-01-04", "2027-01-05", "2027-01-08")])
    calls = []

    def fake(row, *_):
        calls.append(row["signal_date"])
        return {"status": "closed", "entry_date": date(2027, 1, 5), "exit_date": date(2027, 1, 7), "ret_pct": 3.0}, []
    monkeypatch.setattr(p, "track_one", fake)
    days = pd.bdate_range("2027-01-01", "2027-01-12")
    data = {**_bars(days), "NIFTY500": _bars(days)["S0"]}
    t = p.follow(s, z, _b(data), tmp_path, date(2027, 1, 12))
    assert [x[:6] for x in t.status] == ["closed", "repeat", "closed"] and calls == ["2027-01-04", "2027-01-08"]
    p.follow(s, z, _b(data), tmp_path, date(2027, 1, 12))
    assert len(calls) == 2                                                   # finished rows are not touched again


def test_verdict_needs_100_trades_and_beats_the_index(tmp_path):
    s = load_settings()
    z, _ = p.freeze(s, tmp_path)
    (tmp_path / "progress.json").write_text(json.dumps(
        {"first_session": "2027-01-04", "last_session": "2027-01-05", "frozen_on": "2026-12-31"}))
    for name, n, eq in (("gfs", 100, 1_300_000), ("agfs", 99, 1_300_000), ("weekly_rsi_sma20", 100, 1_050_000)):
        st = StateStore(tmp_path / name)
        tr = [{"date": "2027-01-05", "symbol": "A", "strategy": name, "side": "SELL", "qty": 1, "price": 1, "fees": 0, "avg_cost": 1,
               "pnl": 3000 if i % 2 else -1000, "adds": 0, "reason": "", "entry_date": "2027-01-04", "holding_days": 1} for i in range(n)]
        pf = Portfolio(eq, {}, tr)
        st.save_portfolio(pf)
        st.append_equity(date(2027, 1, 5), pf)
    idx = pd.Series([100.0, 110.0], index=pd.to_datetime(["2027-01-01", "2027-01-05"]))
    out = p.report(tmp_path, pd.DataFrame(), idx, 1e6, [])
    row = {n: next(x for x in out.splitlines() if x.startswith(f"| {n} ")) for n in p.STRATEGIES}
    assert row["gfs"].endswith("PASS |") and "wait, 99 of 100" in row["agfs"] and row["weekly_rsi_sma20"].endswith("FAIL |")
    assert np.isclose(p._pf(pd.Series([3.0, -1.0])), 3)


def test_nothing_is_written_before_the_start(tmp_path, capsys):
    assert p.main(["--source", "cache", "--dir", str(tmp_path / "x"), "--asof", "2026-12-30"]) == 0
    assert "starts with the session of 2026-12-31" in capsys.readouterr().out and not (tmp_path / "x").exists()


def test_live_prices_reload_the_full_history_after_a_split(tmp_path, monkeypatch):
    import trader.data.upstox as up
    s = load_settings()
    s.system["paths"]["cache_dir"] = str(tmp_path)
    today = date(2027, 1, 28)
    days = pd.bdate_range("2027-01-04", today)
    good = pd.DataFrame({k: 220.0 for k in ("open", "high", "low", "close", "volume")}, index=days)
    half = good.copy()
    half.iloc[:-4] *= 5                                                      # old days not adjusted yet

    class Fake:
        def __init__(self, *a):
            self._fresh = set()

        def check_token(self):
            return "ok"

        def get_daily(self, sym, end):
            if (tmp_path / f"{sym}.meta.json").exists():
                return half
            (tmp_path / f"{sym}.meta.json").write_text(json.dumps({"full": today.isoformat()}))
            return good
    monkeypatch.setattr(up, "UpstoxProvider", Fake)
    (tmp_path / "AAA.meta.json").write_text(json.dumps({"full": "2027-01-22"}))
    load = p.live_loader(s, today)
    assert load("AAA").equals(good)
    assert load("AAA").equals(half)                                          # already loaded in full today: a real gap stays
