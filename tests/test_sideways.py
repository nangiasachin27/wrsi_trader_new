"""Idle-cash sleeve (risk_config portfolio.cash_sleeve) and the oversold_snapback strategy."""
from __future__ import annotations

import copy
import json
from datetime import date

import numpy as np
import pandas as pd

from trader.backtest.runner import run_backtest
from trader.core.calendar import TradingCalendar
from trader.core.config import load_settings
from trader.core.models import Lot, Position, Signal
from trader.data.historical import HistoricalProvider
from trader.portfolio.state import Portfolio, StateStore
from trader.strategies.base import Strategy, SymbolContext, build_strategy, register as register_strategy

S = load_settings()


@register_strategy("buy_aaa_once_sleeve")
class BuyOnce(Strategy):
    """Buys AAA once on the scan of `day` (set by the test); never exits."""
    day = None

    def entry_signal(self, ctx):
        if ctx.asof != self.day or getattr(self, "_done", False):
            return None
        self._done = True
        return Signal("AAA", self.name, "ENTRY", ctx.asof.isoformat(), "test", 1.0, 90.0, 100.0)
    def exit_signal(self, ctx, pos): return None
    def add_signal(self, ctx, pos): return None
    def stop_level(self, ctx, pos): return pos.stop


def _bars(close, idx):
    c = np.asarray(close, dtype=float)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


def _settings(sleeve=None, buy=False):
    s = copy.deepcopy(S)
    s.universe["lists"]["one"] = ["AAA"]
    s.strategies = ({"buy_aaa_once_sleeve": {"enabled": True, "universe": "one", "exclude_filters": []}}
                    if buy else {})
    s.filters = {}
    s.risk["capital"]["allocation_pct"]["buy_aaa_once_sleeve"] = 100
    s.risk["capital"]["mode"] = "fixed"
    s.risk["portfolio"]["regime_gross_exposure"]["enabled"] = False
    s.risk["portfolio"]["cash_sleeve"] = sleeve or {"enabled": False}
    s.system["universe_history"] = {"enabled": False}
    s.system["execution"] = {**s.system["execution"], "slippage_bps": 0, "stop_orders": "close"}
    return s


def _run(s, data, tmp_path, name):
    idx = next(iter(data.values())).index
    eq, trades = run_backtest(s, data, idx[0].date(), idx[-1].date(), str(tmp_path / name))
    pf = StateStore(tmp_path / name).load_portfolio(0.0)
    j = tmp_path / name / "journal.jsonl"
    journal = [json.loads(l) for l in j.read_text().splitlines()] if j.exists() else []
    return eq, trades, pf, journal


LIQ = {"enabled": True, "reserve_pct": 2.0, "liquid": {"enabled": True, "default_yield_pct": 5.0,
                                                        "yield_pct_by_year": {}}}


def test_liquid_leg_earns_yield_on_idle_cash_only(tmp_path):
    idx = pd.bdate_range("2023-01-02", "2023-12-29")
    data = {"AAA": _bars([100.0] * len(idx), idx)}
    _, trades, pf, journal = _run(_settings(LIQ), data, tmp_path, "liq")
    gain = pf.cash / 1_000_000 - 1
    assert 0.045 < gain < 0.05                    # ~5% on the 98% that is not reserve
    assert trades == [] and pf.sleeve["interest"] > 0
    assert any(r["event"] == "SLEEVE_INTEREST" for r in journal)


def test_sleeve_disabled_leaves_state_untouched(tmp_path):
    idx = pd.bdate_range("2023-01-02", periods=40)
    data = {"AAA": _bars([100.0] * len(idx), idx)}
    eq, _, pf, _ = _run(_settings(), data, tmp_path, "off")
    assert pf.sleeve == {} and float(eq["equity"].iloc[-1]) == 1_000_000
    assert "sleeve" not in json.loads((tmp_path / "off" / "portfolio.json").read_text())
    assert (eq["sleeve_value"] == 0).all()


GOLD = {"enabled": True, "reserve_pct": 2.0, "liquid": {"enabled": False},
        "gold": {"enabled": True, "symbol": "GOLDBEES", "sma_period": 5, "max_pct_of_equity": 30.0,
                 "rebalance_band_pct": 2.0}}


def test_gold_leg_follows_its_sma_and_is_capped(tmp_path):
    idx = pd.bdate_range("2023-01-02", periods=60)
    up = list(np.linspace(50, 60, 30))
    gold = up + list(np.linspace(60, 48, 30))          # rises, then falls below its SMA
    data = {"AAA": _bars([100.0] * 60, idx), "GOLDBEES": _bars(gold, idx)}
    eq, trades, pf, journal = _run(_settings(GOLD), data, tmp_path, "gold")
    sig = [r for r in journal if r["event"] == "SLEEVE_SIGNAL"]
    assert [r["gold_on"] for r in sig][:2] == [True, False]
    share = eq["sleeve_value"] / eq["equity"]
    assert 0.25 < float(share.max()) <= 0.30 + 0.02     # capped at 30% of equity (+ the 2% band)
    assert pf.sleeve["gold_qty"] == 0 and float(eq["sleeve_value"].iloc[-1]) == 0
    assert trades == []                                 # never in the strategy trade log
    tr = [r for r in journal if r["event"] == "SLEEVE_TRADE"]
    assert tr[0]["side"] == "BUY" and tr[-1]["side"] == "SELL"


def test_stock_buys_come_first_and_only_the_net_gold_change_trades(tmp_path):
    idx = pd.bdate_range("2023-01-02", periods=40)
    gold = list(np.linspace(50, 70, 40))                # always above its SMA
    data = {"AAA": _bars([100.0] * 40, idx), "GOLDBEES": _bars(gold, idx)}
    BuyOnce.day = idx[20].date()
    big = {**GOLD, "gold": {**GOLD["gold"], "max_pct_of_equity": 95.0}}
    _, t_off, _, _ = _run(_settings(None, buy=True), data, tmp_path, "nosleeve")
    BuyOnce.day = idx[20].date()
    _, t_on, pf, journal = _run(_settings(big, buy=True), data, tmp_path, "sleeve")
    buy_off = [t for t in t_off if t["side"] == "BUY"]
    buy_on = [t for t in t_on if t["side"] == "BUY"]
    assert len(buy_on) == 1 and buy_on[0]["qty"] == buy_off[0]["qty"]   # full size despite 95% gold
    day = idx[21].date().isoformat()
    sold = [r for r in journal if r["event"] == "SLEEVE_TRADE" and r["date"] == day]
    assert len(sold) == 1 and sold[0]["side"] == "SELL"
    assert sold[0]["qty"] * sold[0]["price"] < buy_on[0]["qty"] * buy_on[0]["price"] * 1.3
    assert pf.cash >= 0


def test_equity_csv_header_migrates(tmp_path):
    st = StateStore(tmp_path)
    st.equity_path.write_text("date,cash,positions_value,equity,n_positions\n2023-01-02,100.00,0.00,100.00,0\n")
    st.append_equity(date(2023, 1, 3), Portfolio(cash=100.0))
    eq = st.equity_frame()
    assert list(eq.columns) == ["cash", "positions_value", "equity", "n_positions", "sleeve_value"]
    assert len(eq) == 2 and (eq["sleeve_value"] == 0).all()


# ---- oversold_snapback --------------------------------------------------------------------
SNAP = json.loads(open("config/strategies/oversold_snapback.json").read())


def _snap(**entry):
    cfg = copy.deepcopy(SNAP)
    cfg["entry"].update(entry)
    return build_strategy("oversold_snapback", cfg)


def _dip_frame(trend_up=True):
    idx = pd.bdate_range("2022-01-03", periods=260)
    base = np.linspace(100, 160, 257) if trend_up else np.linspace(200, 150, 257)
    c = list(base) + [base[-1] * 0.97, base[-1] * 0.94, base[-1] * 0.91]
    df = pd.DataFrame({"open": c, "high": np.array(c) * 1.01, "low": np.array(c) * 0.99,
                       "close": c, "volume": 1e6}, index=idx)
    df.iloc[-1, df.columns.get_loc("low")] = c[-1] * 0.995      # close near the low: IBS small
    df.iloc[-1, df.columns.get_loc("high")] = c[-1] * 1.03
    return df


def _ctx(df, sym="AAA"):
    return SymbolContext(sym, df, df.index[-1].date(), TradingCalendar(set(), trading_days=[t.date() for t in df.index]))


def test_snapback_entry_on_sharp_dip_in_uptrend():
    s = _snap()
    sig = s.entry_signal(_ctx(_dip_frame()))
    assert sig is not None and sig.meta["rsi2"] < 10 and sig.meta["ibs"] <= 0.25
    assert sig.stop < sig.ref_price


def test_snapback_no_entry_below_sma200_or_high_close():
    assert _snap().entry_signal(_ctx(_dip_frame(trend_up=False))) is None
    df = _dip_frame()
    df.iloc[-1, df.columns.get_loc("high")] = df["close"].iloc[-1] * 1.001   # closed at the high
    assert _snap().entry_signal(_ctx(df)) is None


def test_snapback_liquidity_rank_is_point_in_time_top_n():
    df = _dip_frame()
    data = {"BIG": df.assign(volume=5e6), "MID": df.assign(volume=2e6), "SMALL": df.assign(volume=1e5)}
    s = _snap(liquidity_top_n=2)
    asof = df.index[-1].date()
    s.prepare(asof, HistoricalProvider(data), list(data))
    assert s._liquid == {"BIG", "MID"}
    assert s.entry_signal(_ctx(data["SMALL"], "SMALL")) is None
    assert s.entry_signal(_ctx(data["BIG"], "BIG")) is not None


def _pos(opened, stop):
    return Position("AAA", "oversold_snapback", [Lot(10, 100.0, opened)], stop, 100.0, opened=opened)


def test_snapback_exits():
    s = _snap()
    idx = pd.bdate_range("2023-01-02", periods=20)
    flat = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6}, index=idx)
    opened = idx[12].date().isoformat()
    up = flat.copy(); up.iloc[-1, up.columns.get_loc("close")] = 103.0
    assert "snapback done" in s.exit_signal(_ctx(up), _pos(opened, 90.0)).reason
    dn = flat.copy(); dn.iloc[-1, dn.columns.get_loc("close")] = 89.0
    assert "disaster stop" in s.exit_signal(_ctx(dn), _pos(opened, 90.0)).reason
    held7 = flat.copy(); held7.iloc[-1, held7.columns.get_loc("close")] = 99.0     # below SMA5
    assert "time stop" in s.exit_signal(_ctx(held7), _pos(idx[13].date().isoformat(), 90.0)).reason
    assert s.exit_signal(_ctx(held7), _pos(idx[15].date().isoformat(), 90.0)) is None
