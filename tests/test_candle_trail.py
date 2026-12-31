"""exit.candle_trail (gfs family): early trailing stop on big green candles."""
import copy
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from trader.core.calendar import TradingCalendar
from trader.core.config import load_settings
from trader.core.models import Lot, Position
from trader.strategies.base import SymbolContext, build_strategy

DAYS = pd.bdate_range("2026-12-14", periods=6)
#         open  high   low  close     day 0 = the day before entry; entry on day 1
BARS = [(100, 101, 99, 100), (100, 101, 99.5, 100.5), (100.5, 103, 100, 102.6),   # day 2: +2.1%
        (103, 110, 102, 107.7),                                                     # day 3: +5%, middle 106
        (108, 111, 107.5, 107.9), (112, 112.5, 109, 111)]                          # day 5: +2.9% but red


def _stop(n_days, stop=95.0, phase="target", strategy="agfs", **kw):
    cfg = copy.deepcopy(load_settings().strategies[strategy])
    cfg["exit"]["candle_trail"] = {"enabled": True, "start": "entry", "big_pct": 1.5, "big_stop": "low", "very_big_pct": 3.0,
                                   "very_big_stop": "mid", **kw}
    d = pd.DataFrame(BARS[:n_days], columns=["open", "high", "low", "close"], index=DAYS[:n_days], dtype=float).assign(volume=1.0)
    pos = Position("S", strategy, [Lot(1, 100.5, str(DAYS[1].date()))], stop, 100.5, opened=str(DAYS[1].date()),
                   meta={"phase": phase, "initial_stop": 95.0})
    return build_strategy(strategy, cfg).stop_level(SymbolContext("S", d, d.index[-1].date(), TradingCalendar(set())), pos)


@pytest.mark.parametrize("strategy", ["gfs", "agfs"])
def test_big_candle_to_the_low_and_very_big_to_the_middle(strategy):
    assert _stop(2, strategy=strategy) == 95                 # +0.5%: nothing
    assert _stop(3, strategy=strategy) == 100                # +2.1%: low of that candle
    assert _stop(4, strategy=strategy) == 106                # +5%: (110 + 102) / 2
    assert _stop(6, strategy=strategy) == 106                # later small and red candles change nothing


def test_settings():
    assert _stop(4, enabled=False) == 95
    assert _stop(4, very_big_pct=None) == 102                # only the first level: low of the +5% candle
    assert _stop(4, very_big_pct=8) == 102
    assert _stop(4, big_pct=None) == 106 and _stop(3, big_pct=None) == 95
    assert _stop(3, big_pct=3) == 95
    assert _stop(4, very_big_stop="low") == 102
    assert _stop(4, stop=107.0) == 107                       # never lowered
    assert _stop(4, start="target1") == 95                   # waits for target 1


def test_off_by_default_and_shown_in_the_exit_text_only_when_on():
    s = load_settings()
    for n in ("gfs", "agfs"):
        cfg = copy.deepcopy(s.strategies[n])
        assert cfg["exit"]["candle_trail"]["enabled"] is False
        assert "big green candles" not in build_strategy(n, cfg).describe_exit()
        cfg["exit"]["candle_trail"]["enabled"] = True
        assert "up > 1.5% -> low" in build_strategy(n, cfg).describe_exit()


def test_grid_commands_only_touch_their_own_strategy():
    p = Path(__file__).resolve().parents[1] / "scripts" / "candle_trail_grid.py"
    spec = importlib.util.spec_from_file_location("ctg", p)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    assert len({g.tag(x) for x in g.GRID}) == len(g.GRID)
    c = " ".join(g.command("agfs", 2025, (3, None)))
    assert "agfs.enabled=true" in c and " gfs.enabled=false" in c and "rsi_divergence.enabled=false" in c
    assert "agfs.exit.candle_trail.very_big_pct=null" in c and "2025-12-31" in c
    assert "candle_trail.enabled=false" in " ".join(g.command("gfs", 2023, None))
