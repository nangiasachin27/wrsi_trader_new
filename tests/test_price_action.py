"""PriceAction utilities (change of polarity, sideways, alert candles) and the two S/R
price-action strategies built on them (sr_bounce_breakout, sr_cip_retest)."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from trader.backtest.runner import run_backtest
from trader.core.calendar import TradingCalendar
from trader.core.config import load_settings
from trader.core.fractal_levels import zones_build
from trader.core.models import Lot, PendingOrder, Position
from trader.core.price_action import PriceAction
from trader.portfolio.state import StateStore
from trader.strategies.base import SymbolContext, build_strategy

S = load_settings()


@dataclass
class Z:                       # minimal zone (anything with .low/.high works)
    low: float
    high: float
    touches: int = 3


def _frame(closes, opens=None, pad=0.6, start="2023-01-02"):
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]] if opens is None else np.asarray(opens, dtype=float)
    idx = pd.bdate_range(start, periods=len(c))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + pad, "low": np.minimum(o, c) - pad,
                         "close": c, "volume": 1e6}, index=idx)


def cip_frame(fail=False, amp=2.5, noise=1.2, seed=5):
    """Sideways base, a bullish breakout over its top, a run-up, a pullback and a hammer retest."""
    rng = np.random.default_rng(seed)
    n0 = 160
    base = list(100 + amp * np.sin(np.arange(n0) / 5.0) + rng.normal(0, noise, n0))
    top = max(base[-60:])
    seq = base + [top - 0.5, top + 2.5]                                     # b-1, b (breakout)
    seq += [top + 4, top + 6, top + 8, top + 7.5]
    seq += ([top - 4.0] if fail else [top + 5]) + [top + 3.5, top + 2.0]
    c = np.array(seq)
    o = np.r_[c[0], c[:-1]]
    h, lo = np.maximum(o, c) + 0.6, np.minimum(o, c) - 0.6
    c, o = np.r_[c, top + 1.6], np.r_[o, top + 1.4]                       # hammer retest
    h, lo = np.r_[h, top + 1.8], np.r_[lo, top - 0.4]
    idx = pd.bdate_range("2023-01-02", periods=len(c))
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1e6}, index=idx)
    df.iloc[n0 + 1, 0] = top - 0.4                                          # bullish breakout candle
    return df, n0 + 1, top


# ---- change_of_polarity ---------------------------------------------------------------------
def _cip_simple(retest_close=106.5, between=None, rally_high=112.0, retest_low=105.1):
    closes = [100, 101, 102, 103, 104.5, 104.8, 106.5]                     # breakout at idx 6
    closes += between or [108, 110, rally_high - 0.6, 109, 107.5]
    closes += [retest_close]
    df = _frame(closes)
    df.iloc[6, 0] = 104.6                                                   # bullish breakout candle
    if retest_low is not None:
        df.iloc[-1, df.columns.get_loc("low")] = retest_low                # dips back to the zone
    return df


def test_cip_up_resistance_retested_as_support():
    ev = PriceAction.change_of_polarity(_cip_simple(), [Z(104.0, 105.0)], atr_period=3)
    assert ev is not None and ev.direction == "up" and ev.breakout_idx == 6 and ev.level == 105.0
    assert ev.move_atr >= 1.5


def test_cip_needs_the_retest_and_a_hold():
    zone = [Z(104.0, 105.0)]
    # break and run but no retest yet: price is still far above the level -> not a CIP
    assert PriceAction.change_of_polarity(_cip_simple(retest_close=110.0, retest_low=None), zone,
                                          atr_period=3) is None
    # broke out but never ran away from the level (< 1.5 ATR) before coming back
    flat = _cip_simple(between=[105.5, 105.8, 105.6, 105.4, 105.3])
    assert PriceAction.change_of_polarity(flat, zone, atr_period=3) is None
    # failed breakout: a close back below the zone between break and retest cancels it
    fail = _cip_simple(between=[108, 110, 103.5, 107, 107.5])
    assert PriceAction.change_of_polarity(fail, zone, atr_period=3) is None
    # closes back inside/below the level on the retest bar -> not held
    assert PriceAction.change_of_polarity(_cip_simple(retest_close=104.9), zone, atr_period=3) is None


def test_cip_down_support_retested_as_resistance():
    closes = [110, 109, 108, 107, 105.5, 105.2, 103.5, 102, 100, 98.5, 101, 102.5, 103.5]
    df = _frame(closes)
    df.iloc[6, 0] = 105.4                                                   # bearish breakdown candle
    df.iloc[-1, df.columns.get_loc("high")] = 104.9
    ev = PriceAction.change_of_polarity(df, [Z(105.0, 106.0)], direction="down", atr_period=3)
    assert ev is not None and ev.direction == "down" and ev.level == 105.0


def test_cip_on_real_zone_engine():
    df, b, top = cip_frame()
    zones = [z for z in zones_build(df, "daily", df.index[-1].date()).zones if z.valid]
    ev = PriceAction.change_of_polarity(df, zones)
    assert ev is not None and ev.breakout_idx == b and ev.zone_high <= top + 0.6
    assert PriceAction.is_sideways(df, i=b - 1)


# ---- other helpers --------------------------------------------------------------------------
def test_is_sideways_vs_trend():
    rng = np.random.default_rng(1)
    flat = _frame(100 + rng.normal(0, 0.8, 200))
    trend = _frame(np.linspace(100, 200, 200) + rng.normal(0, 0.5, 200))
    assert PriceAction.is_sideways(flat) and not PriceAction.is_sideways(trend)


def test_bullish_alert_and_last_bullish_low():
    df, _, _ = cip_frame()
    assert PriceAction.bullish_alert(df) == ["hammer"]
    assert PriceAction.bullish_alert(df, names=("bullish_engulfing",)) == []
    lb = PriceAction.last_bullish_low(df)
    assert lb == float(df["low"].iloc[-1])                                  # the hammer is bullish


# ---- strategies -----------------------------------------------------------------------------
def _cfg(name):
    return json.loads(open(f"config/strategies/{name}.json").read())


def _ctx(df, sym="AAA"):
    return SymbolContext(sym, df, df.index[-1].date(),
                         TradingCalendar(set(), trading_days=[t.date() for t in df.index]))


def test_open_above_alert_high_rule():
    s = build_strategy("sr_cip_retest", _cfg("sr_cip_retest"))
    o = PendingOrder("AAA", "sr_cip_retest", "ENTRY", "2024-01-01", "2024-01-02", "x", meta={"alert_high": 100.0})
    assert s.validate_open(o, 100.5, 99.0)[0] and not s.validate_open(o, 100.0, 99.0)[0]


def _pos(strategy, opened, stop, **meta):
    return Position("AAA", strategy, [Lot(10, 100.0, opened)], stop, 100.0, opened=opened, meta=meta)


def test_bounce_breakout_target_exit_without_breakout():
    s = build_strategy("sr_bounce_breakout", _cfg("sr_bounce_breakout"))
    df = _frame([100, 101, 103, 104.5])                     # high 105.1 touches 105, close 104.5
    p = _pos("sr_bounce_breakout", df.index[0].date().isoformat(), 98.0,
             phase="range", target_low=105.0, target_high=106.0)
    p.stop = s.stop_level(_ctx(df), p)
    sig = s.exit_signal(_ctx(df), p)
    assert sig is not None and "target" in sig.reason and p.meta["phase"] == "range"


def test_bounce_breakout_trails_after_breakout_candle():
    s = build_strategy("sr_bounce_breakout", _cfg("sr_bounce_breakout"))
    opened = "2023-01-02"
    p = _pos("sr_bounce_breakout", opened, 98.0, phase="range", target_low=105.0, target_high=106.0)
    df = _frame([100, 102, 104, 107])                       # bullish close 107 > 106: breakout
    p.stop = s.stop_level(_ctx(df), p)
    assert p.meta["phase"] == "trend" and p.stop == float(df["low"].iloc[-1])
    assert s.exit_signal(_ctx(df), p) is None               # stays in past the target
    df2 = _frame([100, 102, 104, 107, 109, 108.0], opens=[100, 102, 104, 104, 107, 109.5])
    p.stop = s.stop_level(_ctx(df2), p)                     # last bullish candle = 109 (low 106.4)
    assert p.stop == float(df2["low"].iloc[-2])
    df3 = _frame([100, 102, 104, 107, 109, 106.0], opens=[100, 102, 104, 104, 107, 109.5])
    p.stop = s.stop_level(_ctx(df3), p)
    assert "trailing stop" in s.exit_signal(_ctx(df3), p).reason


def test_cip_retest_exits_on_trail_or_sma20():
    s = build_strategy("sr_cip_retest", _cfg("sr_cip_retest"))
    closes = list(np.linspace(100, 120, 30))
    df = _frame(closes)
    p = _pos("sr_cip_retest", df.index[-3].date().isoformat(), 90.0)
    p.stop = s.stop_level(_ctx(df), p)
    assert p.stop == float(df["low"].iloc[-1]) and s.exit_signal(_ctx(df), p) is None
    below_sma = _frame(closes + [110.0], opens=closes + [119.0])
    p2 = _pos("sr_cip_retest", df.index[-3].date().isoformat(), 90.0)
    assert "trailing stop" in s.exit_signal(_ctx(below_sma), _pos("sr_cip_retest", p.opened, p.stop)).reason
    p2.stop = 50.0
    assert "SMA20" in s.exit_signal(_ctx(below_sma), p2).reason


def test_cip_retest_end_to_end_backtest(tmp_path):
    df, b, top = cip_frame()
    alert_high, alert_low = float(df["high"].iloc[-1]), float(df["low"].iloc[-1])
    # next day opens above the alert high and rallies, then breaks down below SMA20
    ext_c = [top + 3, top + 4, top + 5, top + 2.0, top - 3]
    ext_o = [alert_high + 0.3, top + 3, top + 4, top + 5, top + 2]
    ext = _frame(ext_c, opens=ext_o, start=(df.index[-1] + pd.offsets.BDay(1)).date().isoformat())
    data = {"AAA": pd.concat([df, ext])}
    s = copy.deepcopy(S)
    s.universe["lists"]["one"] = ["AAA"]
    cfg = copy.deepcopy(s.strategies["sr_cip_retest"])
    cfg.update(enabled=True, universe="one", exclude_filters=[])
    s.strategies = {"sr_cip_retest": cfg}
    s.filters = {}
    s.risk["portfolio"]["regime_gross_exposure"]["enabled"] = False
    s.risk["portfolio"]["cash_sleeve"] = {"enabled": False}
    s.system["universe_history"] = {"enabled": False}
    s.system["execution"] = {**s.system["execution"], "slippage_bps": 0, "stop_orders": "close"}
    idx = data["AAA"].index
    _, trades = run_backtest(s, data, idx[150].date(), idx[-1].date(), str(tmp_path / "bt"))
    buys = [t for t in trades if t["side"] == "BUY"]
    sells = [t for t in trades if t["side"] == "SELL"]
    assert len(buys) == 1 and buys[0]["date"] == ext.index[0].date().isoformat()
    assert abs(buys[0]["price"] - ext_o[0]) < 0.01 and abs(buys[0]["stop"] - alert_low) < 0.01
    assert len(sells) == 1


def test_position_meta_is_frozen_at_entry(tmp_path):
    from trader.brokers.paper import PaperBroker
    from trader.data.historical import HistoricalProvider
    from trader.engine.orchestrator import Engine
    from trader.portfolio.state import Portfolio
    s = copy.deepcopy(S)
    s.strategies = {}
    s.filters = {}
    s.system["universe_history"] = {"enabled": False}
    idx = pd.bdate_range("2023-01-02", periods=5)
    data = {"AAA": _frame([100.0] * 5)}
    eng = Engine(s, HistoricalProvider(data), PaperBroker(s.fees, 0), StateStore(tmp_path),
                 TradingCalendar(set(), trading_days=[t.date() for t in idx]))
    eng.strategies = {"sr_cip_retest": build_strategy("sr_cip_retest", _cfg("sr_cip_retest"))}
    pf = Portfolio(cash=1_000_000.0)
    o = PendingOrder("AAA", "sr_cip_retest", "ENTRY", idx[1].date().isoformat(), idx[2].date().isoformat(),
                     "t", 1.0, 95.0, 100.0, meta={"alert_high": 99.0, "position_meta": {"cip_zone_high": 98.5}})
    assert eng._buy(pf, o, 100.0, idx[1].date(), idx[2].date())
    assert pf.positions["AAA"].meta == {"initial_stop": 95.0, "cip_zone_high": 98.5}


def test_bounce_breakout_entry_on_hammer_at_support():
    from trader.core.fractal_levels import fractal_result
    rng = np.random.default_rng(1)
    base = list(100 + 2.5 * np.sin(np.arange(160) / 5.0) + rng.normal(0, 1.2, 160))
    df = _frame(base + [base[-1] - 1, base[-1] - 2])
    z = fractal_result(df, "daily", float(df["close"].iloc[-1]), df.index[-1].date()).sup[0]
    hammer = pd.DataFrame({"open": [z.high + 0.3], "high": [z.high + 0.7], "low": [z.high - 0.4],
                           "close": [z.high + 0.6], "volume": [1e6]}, index=[df.index[-1] + pd.offsets.BDay(1)])
    d2 = pd.concat([df, hammer])
    s = build_strategy("sr_bounce_breakout", _cfg("sr_bounce_breakout"))
    sig = s.entry_signal(_ctx(d2))
    assert sig is not None and "hammer at support" in sig.reason
    assert sig.stop == float(d2["low"].iloc[-1]) and sig.meta["alert_high"] == float(d2["high"].iloc[-1])
    pm = sig.meta["position_meta"]
    assert pm["phase"] == "range" and pm["target_low"] > float(d2["close"].iloc[-1])
    # same candle in a trending market: no signal
    cfg = _cfg("sr_bounce_breakout")
    cfg["entry"]["sideways"]["adx_max"] = 0.0
    assert build_strategy("sr_bounce_breakout", cfg).entry_signal(_ctx(d2)) is None


# ---- sr_cip_retest v2 switches (defaults = original rules) --------------------------------
def _cip(**exit_kw):
    cfg = _cfg("sr_cip_retest")
    cfg["exit"].update(exit_kw)
    return build_strategy("sr_cip_retest", cfg)


def test_cip_sma_exit_armed_only_after_a_close_above():
    closes = list(np.linspace(120, 100, 30))              # falling: close below SMA20 from day one
    df = _frame(closes)
    opened = df.index[-3].date().isoformat()
    assert "SMA20" in _cip().exit_signal(_ctx(df), _pos("sr_cip_retest", opened, 50.0)).reason
    s = _cip(sma_exit_mode="after_close_above")
    p = _pos("sr_cip_retest", opened, 50.0)
    assert s.exit_signal(_ctx(df), p) is None and not p.meta.get("sma_armed")
    up = _frame(closes + [125.0], opens=closes + [101.0])  # closes above SMA20: armed, no exit
    assert s.exit_signal(_ctx(up), p) is None and p.meta["sma_armed"]
    down = _frame(closes + [125.0, 99.0], opens=closes + [101.0, 124.0])
    assert "SMA20" in s.exit_signal(_ctx(down), p).reason


def test_cip_trail_only_after_one_r():
    s = _cip(trail_after_r=1.0)
    closes = [100.0, 101.0, 102.0, 103.0]
    df = _frame(closes, opens=[99.0, 100.0, 101.0, 102.0])   # all bullish, lows 98.4..101.4
    p = Position("AAA", "sr_cip_retest", [Lot(10, 100.0, df.index[0].date().isoformat())], 95.0, 100.0,
                 opened=df.index[0].date().isoformat(), meta={"initial_stop": 95.0})
    assert s.stop_level(_ctx(df), p) == 95.0 and not p.meta.get("trail_on")   # +3 < 1R (5)
    df2 = _frame(closes + [105.5], opens=[99.0, 100.0, 101.0, 102.0, 103.0])
    assert s.stop_level(_ctx(df2), p) == float(df2["low"].iloc[-1]) and p.meta["trail_on"]


def test_cip_stop_mode_zone_low():
    df, b, top = cip_frame()
    cfg = _cfg("sr_cip_retest")
    sig1 = build_strategy("sr_cip_retest", cfg).entry_signal(_ctx(df))
    cfg["entry"]["stop_mode"] = "zone_low"
    sig2 = build_strategy("sr_cip_retest", cfg).entry_signal(_ctx(df))
    assert sig1.stop == float(df["low"].iloc[-1])
    assert sig2.stop == sig2.meta["position_meta"]["cip_zone_low"] or abs(
        sig2.stop - sig2.meta["position_meta"]["cip_zone_low"]) < 1e-3


def test_unscored_candidates_get_the_configured_neutral_score(tmp_path):
    """A strategy that excludes every scoring filter scores 0 by default (starved when others
    compete); system.ranking.unscored_score = 0.5 lets it compete evenly."""
    from trader.brokers.paper import PaperBroker
    from trader.data.historical import HistoricalProvider
    from trader.engine.orchestrator import Engine
    df, _, _ = cip_frame()
    for val, want in ((None, 0.0), (0.5, 0.5)):
        s = copy.deepcopy(S)
        s.universe["lists"]["one"] = ["AAA"]
        cfg = copy.deepcopy(s.strategies["sr_cip_retest"])
        cfg.update(enabled=True, universe="one", exclude_filters=list(s.filters))   # every filter out
        s.strategies = {"sr_cip_retest": cfg}
        s.risk["portfolio"]["regime_gross_exposure"]["enabled"] = False
        s.system["universe_history"] = {"enabled": False}
        if val is not None:
            s.system["ranking"] = {"unscored_score": val}
        wd = tmp_path / f"u{val}"
        idx = df.index
        eng = Engine(s, HistoricalProvider({"AAA": df, "NIFTY500": df}), PaperBroker(s.fees, 0), StateStore(wd),
                     TradingCalendar(set(), trading_days=[t.date() for t in idx] + [(idx[-1] + pd.offsets.BDay(1)).date()]))
        eng.run_eod(idx[-1].date())
        rows = [json.loads(l) for l in (wd / "journal.jsonl").read_text().splitlines()]
        short = [r for r in rows if r["event"] == "SHORTLIST"]
        assert short and short[0]["candidates"][0]["score"] == want
