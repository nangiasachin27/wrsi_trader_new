"""scripts/apply_index_changes.py: dated changes between archived lists, dead share codes, repeatable runs."""
import copy
import json
import sys

import pytest

from trader.core.config import ROOT
from trader.core.universe_history import UniverseHistory

sys.path.insert(0, str(ROOT / "scripts"))
from apply_index_changes import link_codes, merge, one_name_per_stock, undo  # noqa: E402

A, B, C, D, E = ("INE000A01010", "INE000B01010", "INE000C01010", "INE000D01010", "INE000E01010")
D2, E2 = "INE000D01028", "INE000E01028"               # D: split, E: split and renamed
MASTER = {A: "AAA", B: "BBB", C: "CCC", D2: "DDD", E2: "ENEW", "INE000F01010": "FFF"}
HIST = {"snapshots": [{"date": "2021-01-01", "isins": [A, D, E]}, {"date": "2022-06-10", "isins": [B, D, E]}],
        "names": {i: {"symbol": s, "company": f"{s} Ltd.", "industry": "X"} for i, s in
                  ((A, "AAA"), (B, "BBB"), (D, "DDD"), (E, "EOLD"))}}
UNI = {"instruments": {"AAA": f"NSE_EQ|{A}", "BBB": f"NSE_EQ|{B}", "DDD": f"NSE_EQ|{D}", "EOLD": f"NSE_EQ|{E}"},
       "lists": {"default": ["BBB"]}}
CH = {"redate": [{"from": "2022-06-10", "to": "2022-06-01"}], "events": [
    {"date": "2021-09-30", "source": "x", "out": ["AAA"], "in": ["BBB", "FFF", "GONE"]},
    {"date": "2022-03-31", "source": "x", "out": ["FFF"], "in": []}]}


def _run(tmp_path, h, u):
    linked = link_codes(h, u, MASTER)
    unknown = merge(h, u, CH, MASTER, tmp_path / "h.json")
    (tmp_path / "h.json").write_text(json.dumps(h))
    return linked, unknown, UniverseHistory(tmp_path / "h.json", u["instruments"])


def test_changes_take_effect_on_their_own_date(tmp_path):
    from datetime import date
    h, u = copy.deepcopy(HIST), copy.deepcopy(UNI)
    linked, unknown, uh = _run(tmp_path, h, u)
    assert uh.members(date(2021, 9, 29)) == {"AAA", "DDD", "ENEW"}
    assert uh.members(date(2021, 9, 30)) == {"BBB", "FFF", "DDD", "ENEW"}      # FFF is in no archived list
    assert uh.members(date(2022, 3, 31)) == uh.members(date(2022, 6, 1)) == {"BBB", "DDD", "ENEW"}
    assert unknown == ["GONE"] and linked == {D: "DDD", E: "ENEW"}
    assert u["instruments"]["DDD"].endswith(D2) and u["instruments"]["ENEW"].endswith(E2)


def test_running_twice_gives_the_same_result(tmp_path):
    h, u = copy.deepcopy(HIST), copy.deepcopy(UNI)
    _run(tmp_path, h, u)
    first = copy.deepcopy(h)
    undo(h)
    _run(tmp_path, h, u)
    assert h == first


def test_live_list_codes_are_never_changed(tmp_path):
    u = copy.deepcopy(UNI)
    u["lists"]["default"] = ["BBB", "DDD"]
    link_codes(copy.deepcopy(HIST), u, MASTER)
    assert u["instruments"]["DDD"].endswith(D)


def test_extra_names_are_merged():
    u = {"instruments": {"DDD": f"NSE_EQ|{D}", "DDD_1028": f"NSE_EQ|{D2}", "AAA": f"NSE_EQ|{A}",
                         "AAA_1000": "NSE_EQ|INE000A01000", "M_1234": "NSE_EQ|INE000Z01234"},
         "lists": {"default": ["AAA"]}}
    assert one_name_per_stock(u, MASTER) == {"DDD_1028": "DDD"}
    assert u["instruments"] == {"DDD": f"NSE_EQ|{D2}", "AAA": f"NSE_EQ|{A}", "M_1234": "NSE_EQ|INE000Z01234"}


def test_shipped_changes_file():
    ch = json.loads((ROOT / "config" / "index_changes.json").read_text(encoding="utf-8"))
    for e in ch["events"]:
        assert not set(e["out"]) & set(e["in"]) and e["source"], e["date"]
        assert len(e["out"]) == len(e["in"]) or e["date"] in ("2024-03-28", "2024-09-30")
    assert [e["date"] for e in ch["events"]] == sorted(e["date"] for e in ch["events"])
    with pytest.raises(StopIteration):
        next(e for e in ch["events"] if e["date"] == "2024-09-30" and "IDEA" in e["out"])
