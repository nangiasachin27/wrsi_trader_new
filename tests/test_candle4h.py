"""4h candle strategy backtest (scripts/standalone/candle4h_backtest.py)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("c4", ROOT / "scripts" / "standalone" / "candle4h_backtest.py")
c4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(c4)
FREE = {k: 0.0 for k in ("brokerage_flat", "brokerage_pct_cap", "stt_pct", "exchange_txn_pct", "sebi_pct",
                         "stamp_duty_pct_buy", "gst_pct", "dp_charge_sell")}
DAYS = pd.bdate_range("2023-01-02", periods=8)


def _cfg(**kw):
    c = json.loads((ROOT / "config" / "candle4h.json").read_text(encoding="utf-8"))
    c["slippage_bps"] = 0
    c["entry"].update(kw)
    return c


def _bars(changes):
    """8 days x 13 flat bars at 100; changes: {(day, bar): (o, h, l, c)}; later bars stay at that close."""
    rows, px, ix = [], 100.0, []
    for d in range(len(DAYS)):
        for b in range(13):
            r = changes.get((d, b), (px, px, px, px))
            rows.append((*r, 1000.0))
            px = r[3]
            ix.append(DAYS[d] + pd.Timedelta(hours=9, minutes=15 + 30 * b))
    return pd.DataFrame(rows, columns=c4.FIELDS, index=pd.DatetimeIndex(ix))


def _run(changes, cfg=None, **kw):
    cfg = cfg or _cfg()
    m = _bars(changes)
    s = c4.candles_4h(m)
    s["move"] = (s.close / s.open - 1) * 100
    s["alert"] = (s.move > 1) & (s.move < 3)
    s["rank"] = 1.0
    return c4.simulate({"X": m}, {"X": s}, lambda a, b: True, cfg, FREE, DAYS[0], DAYS[-1], **kw)


ALERT = {(0, 7): (100, 102, 100, 102)}                       # closes 102 (+2%), low 100: bar 7 = the 12:45 bar


def test_4h_candles_split_at_1315():
    c = c4.candles_4h(_bars({(0, 7): (100, 103, 99, 102), (0, 8): (102, 104, 101, 101)}))
    assert tuple(c.iloc[0][["open", "high", "low", "close", "volume"]]) == (100, 103, 99, 102, 8000)
    assert tuple(c.iloc[1][["open", "high", "low", "close", "volume"]]) == (102, 104, 101, 101, 5000)


def test_entry_above_close_then_first_stop_on_touch():
    t, eq, n = _run({**ALERT, (0, 9): (102, 102.5, 101.9, 102.2), (1, 0): (102, 102, 99.5, 101)})
    r = t.iloc[0]
    assert (r.entry, r.first_stop, r.exit, r.reason) == (102, 100, 100, "first stop")
    assert r.R == pytest.approx(-1) and r.entry_time == DAYS[0] + pd.Timedelta(hours=13, minutes=45)


def test_no_fill_inside_the_alert_candle_and_expiry_after_three_candles():
    t, _, n = _run({**ALERT, (2, 0): (102, 103, 102, 103)})   # candles used up: day0 pm, day1 am, day1 pm
    assert t.empty and n["expired"] == 1


def test_cancelled_when_the_alert_low_breaks_first():
    t, _, n = _run({**ALERT, (0, 9): (101, 101, 99, 101), (0, 10): (101, 103, 101, 103)})
    assert n["stop_first"] == 1 and n["entered"] == 0


def test_gap_below_the_stop_exits_at_the_open():
    t, *_ = _run({**ALERT, (0, 9): (102, 102.5, 102, 102), (1, 0): (97, 98, 96, 97)})
    assert t.iloc[0].exit == 97 and t.iloc[0].reason == "opened below stop" and t.iloc[0].R == pytest.approx(-2.5)


def test_half_is_sold_once_at_4r_and_trigger_high():
    ch = {**ALERT, (0, 9): (102, 102.5, 102, 102), (1, 0): (102, 111, 102, 102), (1, 1): (102, 112, 102, 102),
          (1, 2): (102, 102, 99, 100)}
    t, _, n = _run(ch)
    r = t.iloc[0]
    assert n["partials"] == 1 and r.partial and r.R == pytest.approx(0.5 * 4 - 0.5 * 1, abs=0.01)
    t, *_ = _run({(0, 7): (100, 102.4, 100, 102), (0, 9): (102, 102.3, 102, 102), (0, 10): (102, 103, 102, 103)},
                 _cfg(trigger="high"))
    assert t.iloc[0].entry == 102.4


def test_big_candle_raises_the_stop_and_adds_at_the_next_open_never_lowers():
    ch = {**ALERT, (0, 9): (102, 102.5, 102, 102), (1, 0): (102, 105.5, 101.5, 105),       # +2.9% candle, low 101.5
          (1, 9): (105, 110, 101, 110),                                                    # hits the 101.5 stop
          }
    t, _, n = _run(ch)
    r = t.iloc[0]
    assert n["adds"] == 1 and r.adds == 1 and r.last_stop == 101.5 and r.exit == 101.5 and r.reason == "trailed stop"
    ch = {**ALERT, (0, 9): (102, 102.5, 102, 102), (1, 0): (102, 102, 100.5, 102), (1, 7): (102, 104, 102, 104),
          (2, 0): (104, 104, 104, 104), (2, 1): (104, 104, 100.4, 104), }
    t, _, n = _run(ch)
    assert t.iloc[0].last_stop == 100.5 and t.iloc[0].exit == 100.5


def test_cash_adds_up_and_unlimited_mode():
    ch = {**ALERT, (0, 9): (102, 102.5, 102, 102), (1, 0): (102, 105.5, 101.5, 105)}
    t, eq, _ = _run(ch)
    assert eq.equity.iloc[-1] - 1_000_000 == pytest.approx(t.pnl.sum(), abs=1)
    t2, _, n = _run(ch, unlimited=True)
    assert len(t2) == len(t) and n["no_cash"] == 0


def test_signals_use_only_earlier_daily_values():
    idx = pd.bdate_range("2022-01-03", "2023-01-11")
    daily = pd.DataFrame({"close": np.linspace(50, 99, len(idx))}, index=idx)
    m = _bars(ALERT)
    c = c4.candles_4h(m)
    cfg = _cfg()
    cfg["selection"]["min_volume_x"] = 0
    a = c4.signals(c, daily, cfg)
    changed = daily.copy()
    changed.loc[DAYS[0]:, "close"] = 1e6                     # today's daily close must not matter
    b = c4.signals(c, changed, cfg)
    assert a["alert"].iloc[0] and b["alert"].iloc[0] and a["rank"].iloc[0] == b["rank"].iloc[0]


def test_split_basis_alignment():
    m = _bars({})
    d = pd.DataFrame({"close": 50.0}, index=DAYS)
    out, k = c4.align_to_daily(m, d)
    assert k == len(DAYS) and out["close"].iloc[0] == 50 and out["volume"].iloc[0] == 2000
