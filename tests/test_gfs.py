"""GFS / GFS+CIP / AGFS (trader/strategies/gfs.py). RSI values are injected so each rule can be
tested on its own; candles, swings and SMA9 come from real OHLC."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import trader.strategies.gfs as gfs
from trader.core.calendar import TradingCalendar
from trader.core.models import Lot, PendingOrder, Position
from trader.strategies.base import SymbolContext, build_strategy

ROOT = Path(__file__).resolve().parents[1]


def _cfg(name, **entry):
    """Strategy config for tests. Unless a test asks for entry_mode="buy_stop", the setup tests
    run the strategy in next-open mode (the alert day's own rules), independent of the config's
    execution mode."""
    c = json.loads((ROOT / f"config/strategies/{name}.json").read_text())
    c["entry"].setdefault("entry_mode", "open_above")
    if entry.get("entry_mode") != "buy_stop":
        c["entry"]["entry_mode"] = "open_above"
        c["execution"] = {"mode": "next_open"}
    else:
        c["execution"] = {"mode": "intraday", "hard_stop": False, "same_bar_stop": "ignore"}
    c["entry"].update(entry)
    return c


def _base(n=298):
    k = np.arange(n)
    close = 60 + 0.16 * k + 2 * np.sin(k / 2.5)
    o = np.r_[close[0], close[:-1]]
    return [(float(a), float(max(a, b) + 0.5), float(min(a, b) - 0.5), float(b)) for a, b in zip(o, close)]


ALERT = [(110.0, 110.5, 107.0, 107.5),            # red
         (107.2, 111.0, 106.8, 110.8)]            # bullish engulfing


def _df(rows):
    idx = pd.bdate_range("2021-01-04", periods=len(rows))
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1e6
    return df


def _ctx(df):
    return SymbolContext("AAA", df, df.index[-1].date(), TradingCalendar(set(), trading_days=[t.date() for t in df.index]))


def _inject(monkeypatch, daily_tail, weekly=65.0, monthly=70.0):
    def fake_rsi(close, period):
        v = np.full(len(close), 50.0)
        v[-len(daily_tail):] = daily_tail
        return pd.Series(v, index=close.index)
    monkeypatch.setattr(gfs, "rsi", fake_rsi)
    monkeypatch.setattr(gfs._GFSBase, "_htf_rsi",
                        lambda self, d, rule, mb, p: weekly if rule.startswith("W") else monthly)


def test_gfs_entry_stop_target(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    df = _df(_base() + ALERT)
    s = build_strategy("gfs", _cfg("gfs"))
    sig = build_strategy("gfs", _cfg("gfs", alert_mode="patterns")).entry_signal(_ctx(df))
    assert sig is not None and "bullish_engulfing" in sig.meta["patterns"]
    lows = df["low"].to_numpy()
    sw = gfs._last_swing(lows, 2, "low", len(df) - 1, 20)
    assert sig.stop == pytest.approx(min(106.8, sw[1]))
    pm = sig.meta["position_meta"]
    assert pm["phase"] == "target" and pm["rsi_target"] == 60.0
    assert pm["target"] is None or pm["target"] > 110.8
    assert sig.meta["alert_high"] == 111.0


@pytest.mark.parametrize("tail, weekly, monthly", [
    ([43.0, 36.5, 41.0], 65, 70),     # RSI went below 37: support broken
    ([50.0, 46.0, 47.0], 65, 70),     # never got down to 44
    ([43.0, 41.0, 40.0], 65, 70),     # not turning up
    ([43.0, 39.5, 41.0], 58, 70),     # weekly < 60
    ([43.0, 39.5, 41.0], 65, 59),     # monthly < 60
])
def test_gfs_rejects(monkeypatch, tail, weekly, monthly):
    _inject(monkeypatch, tail, weekly, monthly)
    # band pinned to 37-44 (the values these cases were written for), independent of gfs.json
    assert build_strategy("gfs", _cfg("gfs", below=3.0, above=4.0)).entry_signal(_ctx(_df(_base() + ALERT))) is None


def test_needs_alert_candle_and_stop_cap(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    plain = _df(_base() + [ALERT[0], (107.3, 108.0, 106.5, 107.9)])      # small green, no pattern
    assert build_strategy("gfs", _cfg("gfs", alert_mode="patterns")).entry_signal(_ctx(plain)) is None
    assert build_strategy("gfs", _cfg("gfs", max_stop_pct=1.0)).entry_signal(_ctx(_df(_base() + ALERT))) is None


def test_agfs_uses_60_and_has_no_rsi_target(monkeypatch):
    _inject(monkeypatch, [63.0, 59.0, 61.0])
    df = _df(_base() + ALERT)
    assert build_strategy("gfs", _cfg("gfs")).entry_signal(_ctx(df)) is None
    sig = build_strategy("agfs", _cfg("agfs")).entry_signal(_ctx(df))
    assert sig is not None and sig.meta["position_meta"]["rsi_target"] is None


def test_gfs_cip_requires_cip(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    df = _df(_base() + ALERT)
    monkeypatch.setattr(gfs, "zones_build", lambda d, tf, asof: type("Z", (), {"zones": []})())
    monkeypatch.setattr(gfs.PriceAction, "change_of_polarity", staticmethod(lambda *a, **k: None))
    assert build_strategy("gfs_cip", _cfg("gfs_cip")).entry_signal(_ctx(df)) is None
    ev = type("E", (), {"zone_low": 104.0, "zone_high": 106.9, "breakout_date": "2022-01-03"})()
    monkeypatch.setattr(gfs.PriceAction, "change_of_polarity", staticmethod(lambda *a, **k: ev))
    sig = build_strategy("gfs_cip", _cfg("gfs_cip")).entry_signal(_ctx(df))
    assert sig is not None and "CIP retest" in sig.reason


def test_open_above_alert_high_switch():
    o = PendingOrder("AAA", "gfs", "ENTRY", "2024-01-01", "2024-01-02", "x", meta={"alert_high": 100.0})
    assert not build_strategy("gfs", _cfg("gfs")).validate_open(o, 99.9, 99.0)[0]
    assert build_strategy("gfs", _cfg("gfs")).validate_open(o, 100.1, 99.0)[0]
    assert build_strategy("gfs", _cfg("gfs", open_above_alert_high=False)).validate_open(o, 99.9, 99.0)[0]


# ---- exits ------------------------------------------------------------------------------------

def _pos(df, entry_i, stop, **meta):
    opened = str(df.index[entry_i].date())
    return Position("AAA", "gfs", [Lot(10, float(df["open"].iloc[entry_i]), opened)], stop=stop,
                    last_price=float(df["close"].iloc[-1]), opened=opened,
                    meta={"phase": "target", "target": None, "rsi_target": 60.0, **meta})


def _cfg_exit(name, **exit_):
    c = _cfg(name)
    c["exit"].update(exit_)
    return c


def test_target1_exits_without_bullish_pattern(monkeypatch):
    _inject(monkeypatch, [55.0, 62.0])
    df = _df(_base() + [(110.0, 110.5, 109.0, 109.6), (109.8, 110.2, 109.3, 109.5)])   # small red: no pattern
    s = build_strategy("gfs", _cfg_exit("gfs", target1_exit="not_bullish"))          # the old rule
    pos = _pos(df, len(df) - 5, 100.0)
    sig = s.exit_signal(_ctx(df), pos)
    assert sig is not None and "target 1" in sig.reason and "RSI 62.0" in sig.reason


def test_target1_with_bullish_pattern_switches_to_trail(monkeypatch):
    _inject(monkeypatch, [55.0, 62.0])
    df = _df(_base() + ALERT)                                  # last bar: bullish engulfing
    s = build_strategy("gfs", _cfg("gfs"))
    pos = _pos(df, len(df) - 5, 100.0)
    assert s.exit_signal(_ctx(df), pos) is None
    assert pos.meta["phase"] == "trail" and "bullish_engulfing" in pos.meta["target1_note"]


def test_swing_high_target(monkeypatch):
    _inject(monkeypatch, [50.0, 52.0])                         # RSI well below 60
    df = _df(_base() + [(110.0, 112.5, 109.0, 109.6), (109.8, 110.2, 109.3, 109.5)])
    s = build_strategy("agfs", _cfg_exit("agfs", target1_exit="not_bullish"))
    pos = _pos(df, len(df) - 5, 100.0, target=112.0, rsi_target=None)
    sig = s.exit_signal(_ctx(df.iloc[:-1]), pos)               # bar with high 112.5, red, no pattern
    assert sig is not None and "previous swing high 112.00" in sig.reason


def test_trail_phase_big_green_stop_and_sma9(monkeypatch):
    _inject(monkeypatch, [55.0, 58.0])
    base = _base()
    big = (110.0, 114.2, 109.8, 114.0)                         # body 4.0 of range 4.4, ATR ~ 2-3
    df = _df(base + [big, (114.0, 115.0, 113.5, 114.8)])
    s = build_strategy("gfs", _cfg("gfs"))
    pos = _pos(df, len(df) - 2, 100.0, phase="trail")
    assert s.stop_level(_ctx(df), pos) == pytest.approx(109.8)
    # SMA9 rule only in the trail phase: a red candle dipping to SMA9
    sma9 = float(pd.Series([r[3] for r in base[-8:]] + [114.0]).mean())
    red = (114.0, 114.2, sma9 - 0.1, 113.0)
    df2 = _df(base + [big, red])
    pos2 = _pos(df2, len(df2) - 2, 100.0, phase="trail")
    sig = s.exit_signal(_ctx(df2), pos2)
    assert sig is not None and "SMA9" in sig.reason
    pos3 = _pos(df2, len(df2) - 2, 100.0)                       # still phase 1: no SMA9 exit
    assert s.exit_signal(_ctx(df2), pos3) is None


def test_close_below_stop_exits(monkeypatch):
    _inject(monkeypatch, [45.0, 44.0])
    df = _df(_base() + [(108.0, 108.2, 104.0, 104.5)])
    s = build_strategy("gfs", _cfg("gfs"))
    sig = s.exit_signal(_ctx(df), _pos(df, len(df) - 3, 105.0))
    assert sig is not None and "below the stop 105.00" in sig.reason


def test_open_at_or_above_target_cancels():
    o = PendingOrder("AAA", "agfs", "ENTRY", "2024-01-01", "2024-01-02", "x",
                     meta={"alert_high": 100.0, "target": 103.0})
    s = build_strategy("agfs", _cfg("agfs"))
    assert s.validate_open(o, 102.0, 99.0)[0]
    ok, why = s.validate_open(o, 103.5, 99.0)
    assert not ok and "target 1" in why


# ---- minimum risk:reward (entry.min_rr) ----------------------------------------------------------

def _swings(monkeypatch, low, high):
    def fake(values, k, kind, end, lookback, above=None):
        v = low if kind == "low" else high
        return None if v is None else (end - 5, v)
    monkeypatch.setattr(gfs, "_last_swing", fake)


def test_min_rr_rejects_close_swing_high(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    _swings(monkeypatch, 105.0, 125.0)               # risk 111-105 = 6, reward 14 -> 1:2.3
    df = _df(_base() + ALERT)
    assert build_strategy("gfs", _cfg("gfs", min_rr=3.0, rr_mode="filter")).entry_signal(_ctx(df)) is None
    sig = build_strategy("gfs", _cfg("gfs", min_rr=2.0)).entry_signal(_ctx(df))
    assert sig is not None and sig.meta["target_kind"] == "swing" and "R:R 1:2.3" in sig.reason


def test_min_rr_accepts_far_swing_high(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    _swings(monkeypatch, 105.0, 130.0)               # reward 19 / risk 6 = 3.2
    sig = build_strategy("gfs", _cfg("gfs", min_rr=3.0)).entry_signal(_ctx(_df(_base() + ALERT)))
    assert sig is not None and sig.meta["target"] == 130.0


def test_min_rr_no_swing_high_uses_3r_target(monkeypatch):
    _inject(monkeypatch, [63.0, 59.0, 61.0])
    _swings(monkeypatch, 105.0, None)
    sig = build_strategy("agfs", _cfg("agfs", min_rr=3.0)).entry_signal(_ctx(_df(_base() + ALERT)))
    assert sig is not None and sig.meta["target_kind"] == "rr"
    assert sig.meta["target"] == pytest.approx(111.0 + 3 * 6.0)
    assert sig.meta["position_meta"]["phase"] == "target"


def test_min_rr_off_keeps_old_behaviour(monkeypatch):
    _inject(monkeypatch, [63.0, 59.0, 61.0])
    _swings(monkeypatch, 105.0, None)
    sig = build_strategy("agfs", _cfg("agfs", min_rr=0)).entry_signal(_ctx(_df(_base() + ALERT)))
    assert sig is not None and sig.meta["target"] is None and sig.meta["position_meta"]["phase"] == "trail"


def test_min_rr_rechecked_at_the_open():
    s = build_strategy("gfs", _cfg("gfs", min_rr=3.0, rr_mode="filter"))
    pm = {"target": 130.0}
    o = PendingOrder("AAA", "gfs", "ENTRY", "2024-01-01", "2024-01-02", "x", stop=105.0,
                     meta={"alert_high": 111.0, "target": 130.0, "target_kind": "swing", "position_meta": pm})
    assert s.validate_open(o, 111.2, 110.0)[0]                      # (130-111.2)/6.2 = 3.03
    ok, why = s.validate_open(o, 112.0, 110.0)                      # 18/7 = 2.57
    assert not ok and "below 1:3" in why
    pm2 = {"target": 129.0}
    o2 = PendingOrder("AAA", "agfs", "ENTRY", "2024-01-01", "2024-01-02", "x", stop=105.0,
                      meta={"alert_high": 111.0, "target": 129.0, "target_kind": "rr", "position_meta": pm2})
    ok, _ = build_strategy("agfs", _cfg("agfs", min_rr=3.0)).validate_open(o2, 113.0, 110.0)
    assert ok and pm2["target"] == pytest.approx(113.0 + 3 * 8.0) and o2.meta["target"] == pm2["target"]


def test_rr_target_exit_text(monkeypatch):
    _inject(monkeypatch, [50.0, 52.0])
    df = _df(_base() + [(110.0, 112.5, 109.0, 109.6), (109.8, 110.2, 109.3, 109.5)])
    c = _cfg("agfs", min_rr=3.0)                               # pinned
    c["exit"]["target1_exit"] = "not_bullish"                  # red bar with no pattern exits (old rule)
    s = build_strategy("agfs", c)
    pos = _pos(df, len(df) - 5, 100.0, target=112.0, rsi_target=None, target_kind="rr")
    sig = s.exit_signal(_ctx(df.iloc[:-1]), pos)
    assert sig is not None and "3R target 112.00" in sig.reason



# ---- alert_mode "up_close" (2026-12-12) -----------------------------------------------------------

def test_up_close_green_and_red(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    s = build_strategy("gfs", _cfg("gfs", alert_mode="up_close", green_rank_bonus=1.0, min_rr=0))
    green = _df(_base() + [ALERT[0], (107.3, 108.0, 106.5, 107.9)])      # plain green, no pattern
    sig = s.entry_signal(_ctx(green))
    assert sig is not None and sig.meta["patterns"] == ["up_close", "green"] and sig.meta["rank_bonus"] == 1.0
    red = _df(_base() + [ALERT[0], (108.5, 108.8, 107.4, 107.8)])        # red, but above yesterday's 107.5
    sig = s.entry_signal(_ctx(red))
    assert sig is not None and sig.meta["patterns"] == ["up_close", "red"] and sig.meta["rank_bonus"] == 0.0


def test_up_close_requires_close_above_previous(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    down = _df(_base() + [ALERT[0], (106.8, 107.6, 106.5, 107.4)])       # green but below 107.5
    assert build_strategy("gfs", _cfg("gfs", alert_mode="up_close", min_rr=0)).entry_signal(_ctx(down)) is None


def test_configs_use_up_close():
    for n in ("gfs", "gfs_cip", "agfs"):
        e = _cfg(n)["entry"]
        assert e["alert_mode"] == "up_close" and e["green_rank_bonus"] == 1.0


# ---- rr_mode "target" (2026-12-13) ---------------------------------------------------------------

def test_rr_mode_target_replaces_close_swing_high(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    _swings(monkeypatch, 105.0, 113.0)               # swing high only 2/6 = 1:0.33 above the alert high
    df = _df(_base() + ALERT)
    assert build_strategy("gfs", _cfg("gfs", min_rr=2.0, rr_mode="filter")).entry_signal(_ctx(df)) is None
    sig = build_strategy("gfs", _cfg("gfs", min_rr=2.0, rr_mode="target")).entry_signal(_ctx(df))
    assert sig is not None and sig.meta["target_kind"] == "rr"
    assert sig.meta["target"] == pytest.approx(111.0 + 2 * 6.0)
    assert sig.meta["position_meta"]["target_kind"] == "rr"


def test_rr_mode_target_keeps_far_swing_high(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    _swings(monkeypatch, 105.0, 130.0)
    sig = build_strategy("gfs", _cfg("gfs", min_rr=2.0, rr_mode="target")).entry_signal(_ctx(_df(_base() + ALERT)))
    assert sig.meta["target_kind"] == "swing" and sig.meta["target"] == 130.0


def test_rr_mode_target_converts_at_the_open():
    s = build_strategy("gfs", _cfg("gfs", min_rr=2.0, rr_mode="target"))
    pm = {"target": 124.0, "target_kind": "swing"}
    o = PendingOrder("AAA", "gfs", "ENTRY", "2024-01-01", "2024-01-02", "x", stop=105.0,
                     meta={"alert_high": 111.0, "target": 124.0, "target_kind": "swing", "position_meta": pm})
    ok, why = s.validate_open(o, 114.0, 110.0)       # (124-114)/9 = 1.11 < 2 -> 2R from the fill
    assert ok and pm["target"] == pytest.approx(114.0 + 2 * 9.0) and pm["target_kind"] == "rr" and "2R" in why


# ---- 1R checkpoint at a new high (exit.ath_checkpoint_r, 2026-12-13) --------------------------------

def test_ath_signal_has_1r_checkpoint_and_screener_shows_it(monkeypatch):
    _inject(monkeypatch, [63.0, 59.0, 61.0])
    _swings(monkeypatch, 105.0, None)                                  # no swing high above
    s = build_strategy("agfs", _cfg("agfs", min_rr=2.0))
    sig = s.entry_signal(_ctx(_df(_base() + ALERT)))
    assert sig.meta["ath"] and sig.meta["checkpoint"] == pytest.approx(111.0 + 6.0)
    assert sig.meta["target"] == pytest.approx(111.0 + 12.0)
    text, shown = s.exit_plan(sig)
    assert shown == pytest.approx(117.0) and "1R" in text and "stop moves to entry" in text
    assert "target 1 = 1R from the fill" in s.describe_entry(sig)


def test_ath_checkpoint_reset_at_the_open():
    s = build_strategy("agfs", _cfg("agfs", min_rr=2.0))
    pm = {"target": 123.0, "checkpoint": 117.0}
    o = PendingOrder("AAA", "agfs", "ENTRY", "2024-01-01", "2024-01-02", "x", stop=105.0,
                     meta={"alert_high": 111.0, "target": 123.0, "target_kind": "rr", "ath": True,
                           "checkpoint": 117.0, "position_meta": pm})
    ok, why = s.validate_open(o, 113.0, 110.0)                         # risk 8
    assert ok and pm["checkpoint"] == pytest.approx(121.0) and pm["target"] == pytest.approx(129.0)
    assert pm["entry_px"] == 113.0 and "checkpoint" in why


def test_checkpoint_without_bullish_candle_moves_stop_to_entry(monkeypatch):
    _inject(monkeypatch, [55.0, 56.0])
    df = _df(_base() + [(110.0, 112.5, 109.0, 109.6), (109.8, 110.2, 109.3, 109.5)])
    s = build_strategy("agfs", _cfg("agfs"))
    pos = _pos(df, len(df) - 5, 100.0, target=118.0, rsi_target=None, target_kind="rr", ath=True,
               checkpoint=112.0, checkpoint_done=False, entry_px=106.0)
    ctx = _ctx(df.iloc[:-1])                                           # bar with high 112.5, red
    assert s.exit_signal(ctx, pos) is None                             # no exit at 1R
    assert pos.meta["checkpoint_done"] and pos.meta["breakeven"] == 106.0 and pos.meta["phase"] == "target"
    assert s.stop_level(_ctx(df), pos) == 106.0                        # stop lifted to entry


def test_checkpoint_with_bullish_candle_trails(monkeypatch):
    _inject(monkeypatch, [55.0, 56.0])
    df = _df(_base() + ALERT)                                          # last bar: bullish engulfing, high 111
    s = build_strategy("agfs", _cfg("agfs"))
    pos = _pos(df, len(df) - 5, 100.0, target=118.0, rsi_target=None, target_kind="rr", ath=True,
               checkpoint=110.5, checkpoint_done=False, entry_px=106.0)
    assert s.exit_signal(_ctx(df), pos) is None
    assert pos.meta["phase"] == "trail" and "1R checkpoint" in pos.meta["target1_note"]


def test_min_entry_price_is_the_alert_high():
    sig = type("S", (), {"meta": {"alert_high": 111.0}})()
    assert build_strategy("gfs", _cfg("gfs")).min_entry_price(sig) == 111.0
    assert build_strategy("gfs", _cfg("gfs", open_above_alert_high=False)).min_entry_price(sig) is None



# ---- buy-stop entry (entry_mode "buy_stop", 2026-12-14) ----------------------------------------------

def _bs_df(trigger_bar):
    return _df(_base() + ALERT + [trigger_bar])          # ALERT[-1] = alert candle, high 111.0


def test_buy_stop_triggers_above_the_alert_high(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])            # setup RSI as of the alert day
    s = build_strategy("gfs", _cfg("gfs", entry_mode="buy_stop", min_rr=0))
    assert s.intraday
    sig = s.entry_signal(_ctx(_bs_df((110.5, 112.0, 110.0, 111.5))))      # opens below, trades to 112
    assert sig is not None and sig.meta["trigger"] == 111.0
    assert s.entry_fill_price(sig, pd.Series({"open": 110.5})) == 111.0
    assert s.entry_fill_price(sig, pd.Series({"open": 111.8})) == 111.8   # gap above: the open
    assert s.entry_signal(_ctx(_bs_df((110.5, 110.9, 109.0, 110.0)))) is None   # never above 111


def test_buy_stop_skips_the_open_above_check():
    s = build_strategy("gfs", _cfg("gfs", entry_mode="buy_stop", min_rr=0))
    o = PendingOrder("AAA", "gfs", "ENTRY", "2024-01-01", "2024-01-02", "x", stop=105.0,
                     meta={"alert_high": 111.0, "trigger": 111.0})
    assert s.validate_open(o, 111.0, 110.0)[0]                            # fill AT the trigger is fine


def test_buy_stop_screener_text_and_min_entry():
    s = build_strategy("agfs", _cfg("agfs", entry_mode="buy_stop", min_rr=0))
    sig = type("S", (), {"meta": {"alert_high": 111.0}, "stop": 105.0})()
    assert "buy-stop at 111.00" in s.describe_entry(sig) and s.min_entry_price(sig) == 111.0


def test_configs_use_buy_stop_with_close_based_stops():
    for n in ("gfs", "gfs_cip", "agfs"):
        c = json.loads((ROOT / f"config/strategies/{n}.json").read_text())
        assert c["entry"]["entry_mode"] == "buy_stop"
        assert c["execution"] == {"mode": "intraday", "hard_stop": False, "same_bar_stop": "ignore"}


# ---- 2026-12-17: target 1 exits only on a bearish pattern; SMA9 -> SMA20 after 3R ----------------
def test_configs_use_bearish_target1_and_sma_switch():
    for n in ("gfs", "gfs_cip", "agfs"):
        x = _cfg(n)["exit"]
        assert x["target1_exit"] == "bearish" and x["sma_switch_r"] == 3.0 and x["sma_period_after"] == 20


def test_target1_neutral_bar_trails_under_bearish_rule(monkeypatch):
    _inject(monkeypatch, [55.0, 62.0])
    df = _df(_base() + [(110.0, 110.5, 109.0, 109.6), (109.8, 110.2, 109.3, 109.5)])   # small red: no pattern
    s = build_strategy("gfs", _cfg("gfs"))
    pos = _pos(df, len(df) - 5, 100.0)
    assert s.exit_signal(_ctx(df), pos) is None
    assert pos.meta["phase"] == "trail" and "no bearish pattern" in pos.meta["target1_note"]


def test_target1_bearish_pattern_exits(monkeypatch):
    _inject(monkeypatch, [55.0, 62.0])
    df = _df(_base() + [(109.0, 110.6, 108.8, 110.5), (110.8, 111.0, 108.5, 108.7)])   # bearish engulfing
    s = build_strategy("gfs", _cfg("gfs"))
    pos = _pos(df, len(df) - 5, 100.0)
    sig = s.exit_signal(_ctx(df), pos)
    assert sig is not None and "target 1" in sig.reason and "bearish_engulfing" in sig.reason


def test_target1_bullish_pattern_still_trails_under_bearish_rule(monkeypatch):
    _inject(monkeypatch, [55.0, 62.0])
    df = _df(_base() + ALERT)
    s = build_strategy("gfs", _cfg("gfs"))
    pos = _pos(df, len(df) - 5, 100.0)
    assert s.exit_signal(_ctx(df), pos) is None and pos.meta["phase"] == "trail"


def _sma_case(high_since_entry):
    base = _base()
    entry_i = len(base) - 5
    rows = base[:-1] + [(base[-1][0], max(base[-1][1], high_since_entry), base[-1][2], base[-1][3])]
    df = _df(rows)
    entry = float(df["open"].iloc[entry_i])
    pos = _pos(df, entry_i, entry - 5.0, phase="trail")       # initial risk 5
    return df, pos, entry


def test_sma9_until_3r_then_sma20_sticky(monkeypatch):
    _inject(monkeypatch, [55.0, 58.0])
    s = build_strategy("gfs", _cfg("gfs"))
    df, pos, entry = _sma_case(0)
    s.stop_level(_ctx(df), pos)                                 # records initial_stop
    assert pos.meta["initial_stop"] == pytest.approx(entry - 5.0)
    assert s._sma_len(_ctx(df), pos) == 9                       # high since entry below 3R
    df3, pos3, entry3 = _sma_case(entry + 15.0)                 # high reaches exactly 3R
    s.stop_level(_ctx(df3), pos3)
    assert s._sma_len(_ctx(df3), pos3) == 20 and "SMA9 -> SMA20" in pos3.meta["sma_switch_note"]
    assert s._sma_len(_ctx(df3.iloc[:-1]), pos3) == 20          # sticky even if that bar is gone


def test_after_3r_red_touching_sma9_but_not_sma20_holds(monkeypatch):
    _inject(monkeypatch, [55.0, 58.0])
    base = _base()
    c0 = base[-1][3]
    run = []
    for j in range(12):                                         # steady climb: SMA20 well below SMA9
        o = c0 + j
        run.append((o, o + 1.3, o - 0.2, o + 1.0))
    closes = pd.Series([r[3] for r in base + run])
    last = float(closes.iloc[-1])
    trial_close = last - 0.5
    s9 = float(pd.concat([closes.iloc[-8:], pd.Series([trial_close])]).mean())
    s20 = float(pd.concat([closes.iloc[-19:], pd.Series([trial_close])]).mean())
    assert s20 < s9 - 2.0
    red = (last + 0.2, last + 0.4, s9 - 0.1, trial_close)       # red, low just under SMA9, above SMA20
    assert red[2] > s20
    df = _df(base + run + [red])
    entry_i = len(base)
    entry = float(df["open"].iloc[entry_i])
    meta = dict(phase="trail", initial_stop=entry - 2.0)        # risk 2 -> 3R = entry + 6, reached in the run
    s = build_strategy("gfs", _cfg("gfs"))
    pos = _pos(df, entry_i, entry - 2.0, **meta)
    assert s.exit_signal(_ctx(df), pos) is None                 # SMA20 after 3R: holds
    assert pos.meta["sma_switch"]
    s_old = build_strategy("gfs", _cfg_exit("gfs", sma_switch_r=0))
    sig = s_old.exit_signal(_ctx(df), _pos(df, entry_i, entry - 2.0, **meta))
    assert sig is not None and "SMA9" in sig.reason             # old rule: SMA9 exits
    pos_lo = _pos(df, entry_i, entry - 20.0, phase="trail", initial_stop=entry - 20.0)   # 3R = +60, not reached
    sig = s.exit_signal(_ctx(df), pos_lo)
    assert sig is not None and "SMA9" in sig.reason


# ---- 2026-12-25: max_ret20_pct (real pullback) and min_atr_pct (active stock) -----------------
def _ret20_atr(df):
    from trader.core.indicators import atr
    ret20 = (df["close"].iloc[-1] / df["close"].iloc[-21] - 1) * 100
    a = atr(df["high"], df["low"], df["close"], 14).iloc[-1] / df["close"].iloc[-1] * 100
    return float(ret20), float(a)


def test_gates_off_by_default_and_in_reason(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    df = _df(_base() + ALERT)
    base = build_strategy("gfs", _cfg("gfs", alert_mode="patterns")).entry_signal(_ctx(df))
    assert base is not None and "20-day return" not in base.reason          # keys absent = off
    ret20, atr_pct = _ret20_atr(df)
    sig = build_strategy("gfs", _cfg("gfs", alert_mode="patterns", max_ret20_pct=ret20 + 0.5,
                                     min_atr_pct=atr_pct - 0.1)).entry_signal(_ctx(df))
    assert sig is not None
    assert f"20-day return {ret20:+.1f}%" in sig.reason and "ATR " in sig.reason


def test_max_ret20_blocks_a_shallow_pullback(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    df = _df(_base() + ALERT)
    ret20, _ = _ret20_atr(df)
    s = build_strategy("gfs", _cfg("gfs", alert_mode="patterns", max_ret20_pct=ret20 - 0.5))
    assert s.entry_signal(_ctx(df)) is None
    assert build_strategy("gfs", _cfg("gfs", alert_mode="patterns", max_ret20_pct=None)).entry_signal(_ctx(df)) is not None


def test_min_atr_blocks_a_quiet_stock(monkeypatch):
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    df = _df(_base() + ALERT)
    _, atr_pct = _ret20_atr(df)
    assert build_strategy("gfs", _cfg("gfs", alert_mode="patterns", min_atr_pct=atr_pct + 0.1)).entry_signal(_ctx(df)) is None
    assert build_strategy("agfs", _cfg("agfs", min_atr_pct=999.0)).entry_signal(_ctx(df)) is None   # whole family


# ---- 2026-12-25: classic exit (always at target 1, RSI target only) and stop buffer -----------
def test_target1_always_exits_even_on_bullish_bar(monkeypatch):
    _inject(monkeypatch, [55.0, 62.0])
    df = _df(_base() + ALERT)                                   # bullish engulfing bar, RSI 62
    s = build_strategy("gfs", _cfg_exit("gfs", target1_exit="always"))
    pos = _pos(df, len(df) - 5, 100.0)
    sig = s.exit_signal(_ctx(df), pos)
    assert sig is not None and sig.reason.startswith("target 1: daily RSI 62.0 >= 60")


def test_price_targets_off_ignores_swing_high(monkeypatch):
    _inject(monkeypatch, [55.0, 58.0])                          # RSI below 60
    df = _df(_base() + ALERT)
    hi = float(df["high"].iloc[-1])
    on = build_strategy("gfs", _cfg_exit("gfs", target1_exit="always"))
    pos = _pos(df, len(df) - 5, 100.0, target=hi - 1.0)         # price target already reached
    assert on.exit_signal(_ctx(df), pos) is not None
    off = build_strategy("gfs", _cfg_exit("gfs", target1_exit="always", price_targets=False))
    pos2 = _pos(df, len(df) - 5, 100.0, target=hi - 1.0)
    assert off.exit_signal(_ctx(df), pos2) is None              # only the RSI target counts
    assert "sell the whole position" in off.describe_exit() and off.exit_plan(
        type("S", (), {"meta": {}})())[1] is None


def test_stop_buffer_atr_widens_the_stop(monkeypatch):
    from trader.core.indicators import atr
    _inject(monkeypatch, [43.0, 39.5, 41.0])
    df = _df(_base() + ALERT)
    base = build_strategy("gfs", _cfg("gfs", alert_mode="patterns")).entry_signal(_ctx(df))
    wide = build_strategy("gfs", _cfg("gfs", alert_mode="patterns", stop_buffer_atr=0.5)).entry_signal(_ctx(df))
    a14 = float(atr(df["high"], df["low"], df["close"], 14).iloc[-1])
    assert wide.stop == pytest.approx(base.stop - 0.5 * a14)
    assert "- 0.5 ATR" in wide.reason
    assert build_strategy("gfs", _cfg("gfs", alert_mode="patterns", stop_buffer_atr=50, max_stop_pct=10)
                          ).entry_signal(_ctx(df)) is None      # max_stop_pct checked after the buffer
