"""scripts/track_candidates.py: re-create, enter (through validate_open), manage, exit."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from trader.core.models import Signal
from trader.strategies.base import REGISTRY, Strategy, register

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("track_candidates", ROOT / "scripts" / "track_candidates.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)


@register("_trk_mock")
class _Mock(Strategy):
    """Signal on any bar whose close > previous close; strict open above the alert high; stop =
    alert low; exit when the close is 5% above entry (target) - like the gfs family's shape."""

    def entry_signal(self, ctx):
        d = ctx.daily
        if d["close"].iloc[-1] <= d["close"].iloc[-2]:
            return None
        hi, lo = float(d["high"].iloc[-1]), float(d["low"].iloc[-1])
        return Signal(ctx.symbol, self.name, "ENTRY", ctx.asof.isoformat(), "mock", stop=lo,
                      ref_price=float(d["close"].iloc[-1]),
                      meta={"alert_high": hi, "position_meta": {"phase": "target", "target": hi * 1.05}})

    def validate_open(self, order, open_px, prev_close):
        ah = order.meta["alert_high"]
        return (open_px > ah, "ok" if open_px > ah else f"opened {open_px:.2f}, not above {ah:.2f}")

    def stop_level(self, ctx, pos):
        return pos.stop

    def exit_signal(self, ctx, pos):
        if ctx.last_close < pos.stop:
            return Signal(pos.symbol, self.name, "EXIT", ctx.asof.isoformat(), "stop")
        if ctx.last_close >= pos.meta["target"]:
            return Signal(pos.symbol, self.name, "EXIT", ctx.asof.isoformat(), "target")
        return None

    def add_signal(self, ctx, pos):
        return None


def _df(rows):
    idx = pd.bdate_range("2026-11-02", periods=len(rows))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1e5)


BASE = [(100, 101, 99, 100)] * 5 + [(100, 102, 99.5, 101.5)]          # signal bar: hi 102, lo 99.5


def _run(rows, **kw):
    df = _df(rows)
    row = {"symbol": "AAA", "strategy": "_trk_mock", "signal_close": 101.5, "stop": 99.5,
           "signal_date": str(df.index[5].date())}
    return tc.track_one(row, df, REGISTRY["_trk_mock"]({}), kw.get("slip", 0.0), kw.get("gtt", False), 8000, None)


def test_no_entry_when_open_not_above_alert_high():
    out, det = _run(BASE + [(101.8, 103, 101, 102.5)])
    assert out["status"] == "no entry" and "not above 102.00" in out["exit_reason"] and out["entry"] is None


def test_enters_tracks_and_exits_at_target_next_open():
    rows = BASE + [(102.5, 104, 102, 103.5), (103.5, 106, 103, 105.0), (105.5, 109, 105, 108.0),
                   (108.5, 109, 107, 108.2)]
    out, det = _run(rows)
    assert out["status"] == "closed" and out["entry"] == 102.5
    assert out["exit"] == 108.5 and out["exit_reason"] == "target"          # close 108 >= 107.1 -> next open
    assert list(out["_closes"]) == [str(d.date()) for d in _df(rows).index[6:9]]
    assert out["R"] == round((108.5 - 102.5) / 3.0, 2) and out["qty"] == 2666


def test_stop_exit_and_open_trade():
    out, _ = _run(BASE + [(102.5, 103, 98, 99.0), (98.0, 99, 97, 98.5)])
    assert out["status"] == "closed" and out["exit"] == 98.0 and out["exit_reason"] == "stop"
    out, _ = _run(BASE + [(102.5, 104, 102, 103.5), (103.5, 104, 103, 103.8)])
    assert out["status"] == "open" and out["ret_pct"] == round((103.8 / 102.5 - 1) * 100, 2)


def test_gtt_stop_fills_intraday():
    out, _ = _run(BASE + [(102.5, 104, 102, 103.5), (103, 103.5, 99.0, 101.0)], gtt=True)
    assert out["status"] == "closed" and out["exit"] == 99.5 and "GTT" in out["exit_reason"]


def test_not_reproduced():
    df = _df(BASE + [(102.5, 104, 102, 103.5)])
    row = {"symbol": "AAA", "strategy": "_trk_mock", "signal_close": 100, "stop": 99,
           "signal_date": str(df.index[4].date())}                       # flat bar: no signal
    out, _ = tc.track_one(row, df, REGISTRY["_trk_mock"]({}), 0.0, False, 8000, None)
    assert out["status"].startswith("not reproduced")


def test_live_open_decides_the_entry_today():
    from datetime import date as _date
    df = _df(BASE)                                                        # cache ends on the signal day
    row = {"symbol": "AAA", "strategy": "_trk_mock", "signal_close": 101.5, "stop": 99.5,
           "signal_date": str(df.index[5].date())}
    strat = REGISTRY["_trk_mock"]({})
    out, _ = tc.track_one(row, df, strat, 0.0, False, 8000, None)
    assert out["status"].startswith("waiting")
    out, _ = tc.track_one(row, df, strat, 0.0, False, 8000, None, live=(_date(2026, 11, 10), 102.4))
    assert out["status"].startswith("open (entered today") and out["entry"] == 102.4
    assert str(out["entry_date"]) == "2026-11-10" and out["qty"] == 2758
    out, _ = tc.track_one(row, df, strat, 0.0, False, 8000, None, live=(_date(2026, 11, 10), 101.9))
    assert out["status"] == "no entry (live open)" and "not above 102.00" in out["exit_reason"]


@register("_trk_bs")
class _BuyStop(_Mock):
    """Buy-stop flavour of the mock: setup on the alert day, filled on the next session above the
    alert high (like the gfs family with entry_mode buy_stop + execution intraday)."""

    def setup_signal(self, ctx):
        return _Mock.entry_signal(self, ctx)

    def validate_open(self, order, open_px, prev_close):
        return True, "ok"


def _run_bs(rows, **ex):
    df = _df(rows)
    row = {"symbol": "AAA", "strategy": "_trk_bs", "signal_close": 101.5, "stop": 99.5,
           "signal_date": str(df.index[5].date())}
    cfg = {"execution": {"mode": "intraday", "hard_stop": False, "same_bar_stop": "ignore", **ex}}
    return tc.track_one(row, df, REGISTRY["_trk_bs"](cfg), 0.0, False, 8000, None)


def test_buy_stop_fills_at_the_trigger_when_it_opens_below():
    out, _ = _run_bs(BASE + [(101.0, 103.0, 100.8, 102.6), (102.6, 103.0, 102.0, 102.8)])
    assert out["status"] == "open" and out["entry"] == 102.0              # trigger = alert high 102


def test_buy_stop_gap_fills_at_open_and_no_trigger_no_entry():
    out, _ = _run_bs(BASE + [(102.7, 103.5, 102.5, 103.0)])
    assert out["entry"] == 102.7
    out, _ = _run_bs(BASE + [(101.0, 101.9, 100.5, 101.2)])
    assert out["status"] == "no entry" and "not triggered (high 101.90)" in out["exit_reason"]


def test_buy_stop_stop_modes():
    rows = BASE + [(101.0, 103.0, 100.8, 102.6), (102.0, 102.5, 99.0, 100.2), (100.0, 100.5, 99.8, 100.1)]
    out, _ = _run_bs(rows)                                                   # close-based: 100.2 > 99.5 -> holds
    assert out["status"] == "open"
    out, _ = _run_bs(rows, hard_stop=True)                                   # resting stop: low 99.0 -> 99.5
    assert out["status"] == "closed" and out["exit"] == 99.5 and "hard stop" in out["exit_reason"]
    out, _ = _run_bs(BASE + [(101.0, 103.0, 99.2, 102.6)], same_bar_stop="assume_hit")
    assert out["status"] == "closed" and out["exit"] == 99.5 and "entry session" in out["exit_reason"]


def test_status_fields_for_the_daily_sheet():
    rows = BASE + [(102.5, 104, 102, 103.5), (103.5, 104, 103, 103.8)]
    out, _ = _run(rows)
    assert out["entry_open"] == 102.5 and out["entry_event"].startswith("ENTRY at 102.50")
    assert out["last_close"] == 103.8 and out["phase"] == "target" and out["last_stop"] == 99.5
