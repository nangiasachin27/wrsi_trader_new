"""The screener's console report: nothing may get lost, and no table may wrap."""
from datetime import date

import pandas as pd
import pytest

from trader.scan_report import EXPLAIN, print_key, print_scan
from trader.screener import DIV_NOTES, target_type

ROW = {"rank": 7, "pick": "1 PREFER", "symbol": "NEULANDLAB", "strategy": "agfs", "score": 1.52, "div_D": "Bullish",
       "div_W": "None", "div_M": "Bearish", "range_shift": "Yes", "div_shift": "No", "div_detail": "D: bullish (a)",
       "age": 3, "first_seen": "2026-12-02", "run_pct": 1.47, "ath": "near ATH", "from_ath_pct": -1.9,
       "ath_date": "2026-11-23", "ath_full": False, "ath_since": "2019-01-01", "delta": -123456.0, "delta_pct": -12.3,
       "delta_days": 1, "signal_close": 21850.0, "entry_min": 22290.0, "stop": 20915.0, "risk_pct": 6.17,
       "target": 23665.0, "target_pct": 6.17, "target_type": "1R, then 2R", "target_2": 25040.0, "qty": 5, "value": 111450.0,
       "exit_mechanism": "OWN PLAN", "exit_rules": "RULES",
       "entry": "buy-stop at 22290.00 (alert high) for the next session only; target 1 = 1R from the fill (then 2R)"}
BLOCK = pd.DataFrame([{"symbol": "XYZ", "strategy": "agfs", "blocked_by": "regime", "reason": "weak market"}])


def _out(capsys, rows, filt=BLOCK, **kw):
    print_scan(date(2026, 12, 4), pd.DataFrame(rows), filt, ["agfs"], 1e6, risk_pct=0.8, max_pos_pct=20,
               notes=DIV_NOTES, **kw)
    return capsys.readouterr().out


def test_every_value_is_printed(capsys):
    out = _out(capsys, [ROW, {**ROW, "symbol": "ZERO", "qty": 0, "value": 0.0, "delta": None, "delta_pct": None}])
    for x in ("1 PREFER", "NEULANDLAB", "1.52", "Bull", "BEAR", "Yes", "D: bullish (a)", "02-Dec-26", "+1.5%", "near",
              "-1.9%", "23-Nov-26", "2019-01-01", "-123,456", "-12.3", "21850.00", "22290.00", "20915.00", "6.2%",
              "23665.00", "1R, then 2R 25040.00", "111,450", "RULES", "next session only", "(qty 0): ZERO",
              "No delta for ZERO", "XYZ", "regime", "weak market", "Rs8,000", "Rs200,000"):
        assert x in out, x
    assert out.splitlines()[2].startswith("2 CANDIDATE(S)")          # the GitHub workflow counts on this line
    assert "OWN PLAN" not in out and "OWN PLAN" in _out(capsys, [ROW], wide=True)


@pytest.mark.parametrize("cols", [150, 220])
def test_lines_fit_the_console(capsys, monkeypatch, cols):
    monkeypatch.setenv("COLUMNS", str(cols))
    assert max(map(len, _out(capsys, [ROW] * 3).splitlines())) < 150
    print_key(True)
    assert max(map(len, capsys.readouterr().out.splitlines())) < 125 and "delta" in EXPLAIN


def test_empty_list_and_target_types(capsys):
    assert "none" in _out(capsys, [], filt=pd.DataFrame())
    cfg = {"entry": {"min_rr": 2}, "exit": {"ath_checkpoint_r": 1}}
    assert target_type({"ath": True, "checkpoint": 5.0}, cfg) == "1R, then 2R"
    assert [target_type({"target_kind": k}, cfg) for k in ("rr", "swing", None)] == ["2R", "swing high", "target"]
