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
from trader.screener import print_scan, run_scan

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


# ---- 2026-12-22: signal age (how many sessions in a row the setup has passed) -----------------
class _FiresFrom:
    """Fake strategy: fires on every day from `start` on (and not before)."""
    def __init__(self, start, stop=None):
        self.start, self.stop = pd.Timestamp(start), pd.Timestamp(stop) if stop else None

    def entry_signal(self, ctx):
        t = ctx.daily.index[-1]
        return object() if t >= self.start and (self.stop is None or t <= self.stop) else None


def test_signal_age_counts_the_run():
    from trader.screener import signal_age
    data, idx = _data(n=1)
    sym = next(iter(data))
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx])
    prov = HistoricalProvider(data)
    asof = date(2026, 12, 4)
    age, first, fclose, capped = signal_age(_FiresFrom("2026-12-04"), sym, prov, cal, asof)
    assert (age, first, capped) == (1, asof, False)            # first day = fresh
    age, first, fclose, capped = signal_age(_FiresFrom("2026-12-01"), sym, prov, cal, asof)
    assert (age, first) == (4, date(2026, 12, 1))              # Mon..Thu: 4 sessions in a row
    assert fclose == pytest.approx(float(data[sym].loc["2026-12-01", "close"]))
    age, *_rest, capped = signal_age(_FiresFrom("2025-01-01"), sym, prov, cal, asof, lookback=5)
    assert age == 6 and capped                                 # still passing at the lookback edge


def test_scan_reports_age_columns():
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    cands = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    assert {"age", "first_seen", "run_pct"} <= set(cands.columns)
    fresh = cands[cands["age"] == 1]
    assert (fresh["first_seen"] == "2026-12-04").all() and (fresh["run_pct"] == 0).all()
    off = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4), age=False)[0]
    assert off["age"].isna().all()


def test_scan_reports_ath_columns(tmp_path):
    from trader.data.ath import AthHistory

    class _NoOlder:
        def _fetch(self, key, start, end):
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    s = _settings(data)
    hist = AthHistory(_NoOlder(), {k: f"NSE_EQ|{k}" for k in data}, tmp_path)
    cands = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4), ath=True, ath_history=hist)[0]
    assert {"ath", "from_ath_pct", "ath_date", "ath_since", "ath_full"} <= set(cands.columns)
    for r in cands.itertuples():
        d = data[r.symbol].loc[:"2026-12-04"]
        assert r.from_ath_pct == pytest.approx(round((d["close"].iloc[-1] / d["high"].max() - 1) * 100, 2))
        assert (r.ath == "NEW ATH") == (d["high"].iloc[-1] >= d["high"].iloc[:-1].max())
    assert cands["ath_full"].all()
    off = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    assert "ath" not in off.columns


# ---- 2026-12-22: signal age (how many sessions in a row the setup has passed) -----------------
class _FiresFrom:
    """Fake strategy: fires on every day from `start` on (and not before)."""
    def __init__(self, start, stop=None):
        self.start, self.stop = pd.Timestamp(start), pd.Timestamp(stop) if stop else None

    def entry_signal(self, ctx):
        t = ctx.daily.index[-1]
        return object() if t >= self.start and (self.stop is None or t <= self.stop) else None


def test_signal_age_counts_the_run():
    from trader.screener import signal_age
    data, idx = _data(n=1)
    sym = next(iter(data))
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx])
    prov = HistoricalProvider(data)
    asof = date(2026, 12, 4)
    age, first, fclose, capped = signal_age(_FiresFrom("2026-12-04"), sym, prov, cal, asof)
    assert (age, first, capped) == (1, asof, False)            # first day = fresh
    age, first, fclose, capped = signal_age(_FiresFrom("2026-12-01"), sym, prov, cal, asof)
    assert (age, first) == (4, date(2026, 12, 1))              # Mon..Thu: 4 sessions in a row
    assert fclose == pytest.approx(float(data[sym].loc["2026-12-01", "close"]))
    age, *_rest, capped = signal_age(_FiresFrom("2025-01-01"), sym, prov, cal, asof, lookback=5)
    assert age == 6 and capped                                 # still passing at the lookback edge


def test_scan_reports_age_columns():
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    cands = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    assert {"age", "first_seen", "run_pct"} <= set(cands.columns)
    fresh = cands[cands["age"] == 1]
    assert (fresh["first_seen"] == "2026-12-04").all() and (fresh["run_pct"] == 0).all()
    off = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4), age=False)[0]
    assert off["age"].isna().all()


def test_scan_reports_ath_columns(tmp_path):
    from trader.data.ath import AthHistory

    class _NoOlder:
        def _fetch(self, key, start, end):
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    s = _settings(data)
    hist = AthHistory(_NoOlder(), {k: f"NSE_EQ|{k}" for k in data}, tmp_path)
    cands = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4), ath=True, ath_history=hist)[0]
    assert {"ath", "from_ath_pct", "ath_date", "ath_since", "ath_full"} <= set(cands.columns)
    for r in cands.itertuples():
        d = data[r.symbol].loc[:"2026-12-04"]
        assert r.from_ath_pct == pytest.approx(round((d["close"].iloc[-1] / d["high"].max() - 1) * 100, 2))
        assert (r.ath == "NEW ATH") == (d["high"].iloc[-1] >= d["high"].iloc[:-1].max())
    assert cands["ath_full"].all()
    off = run_scan(s, HistoricalProvider(data), cal, date(2026, 12, 4))[0]
    assert "ath" not in off.columns


def test_scan_reports_delta_columns():
    class _Src:
        def get_window(self, sym, days):
            return {"delta": 600, "delta_pct": 12.5} if sym.endswith("0") else None
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    cands = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4),
                     delta=True, delta_source=_Src())[0]
    assert {"delta", "delta_pct"} <= set(cands.columns)
    for r in cands.itertuples():
        assert (r.delta == 600) == r.symbol.endswith("0")
        assert r.delta_days == (5 if r.strategy == "weekly_rsi_sma20" else 1)   # its config: delta_days 5
    assert "delta" not in run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))[0].columns


def test_divergence_columns_per_timeframe(monkeypatch):
    from trader import screener
    from trader.core import divergence as dv

    class _P:
        def get_daily(self, sym, asof):
            return None

    monkeypatch.setattr(dv, "detect_all", lambda df, tfs, cfg, cal: {
        "D": dv.Divergence("none", "D"), "W": dv.Divergence("bearish", "W", "highs", "a", "b", 1, 2, 70, 60, 5),
        "M": dv.Divergence("none", "M", enough_data=False)})
    r = screener.rsi_divergence(_P(), "X", date(2026, 12, 4), {})
    assert (r["div_D"], r["div_W"], r["div_M"]) == ("None", "Bearish", "-")
    assert r["div_detail"].startswith("W: bearish (price closing high 1.00 -> 2.00")


def test_scan_has_divergence_columns_and_prints_them(capsys):
    data, idx = _data()
    cal = TradingCalendar(set(), trading_days=[t.date() for t in idx] + [date(2026, 12, 7)])
    cands, filt = run_scan(_settings(data), HistoricalProvider(data), cal, date(2026, 12, 4))
    for c in ("div_D", "div_W", "div_M"):
        assert set(cands[c]) <= {"Bullish", "Bearish", "None", "-"}
    print_scan(date(2026, 12, 4), cands, filt, ["x"], 1e6)
    table = capsys.readouterr().out.split("CANDIDATE(S)")[1]
    assert "div D" in table and "WHAT TO BUY" in table and "div_detail" not in table


def test_gfs_list_is_ordered_by_divergence_and_others_keep_their_place(capsys):
    from trader.screener import order_by_pick
    c = pd.DataFrame({"rank": [1, 2, 3, 4, 5, 6], "symbol": list("ABCDEF"),
                      "strategy": ["gfs", "agfs", "gfs", "gfs", "agfs", "gfs"],
                      "div_D": ["Bearish", "Bullish", "None", "Bullish", "Bearish", "None"],
                      "div_W": ["Bullish", "None", "None", "None", "None", "None"],
                      "div_M": ["None", "None", "Bearish", "None", "None", "None"],
                      "div_shift": ["No", "No", "No", "No", "No", "Yes"]})
    o = order_by_pick(c, {"gfs": "bullish"})
    assert list(o["symbol"]) == ["D", "B", "F", "C", "E", "A"]              # B and E (agfs) did not move
    assert list(o["pick"]) == ["1 PREFER", "-", "1 PREFER", "2 OK", "-", "3 SKIP"]
    o = order_by_pick(c, {"gfs": "skip_bearish"})                            # bullish is not moved up
    assert list(o["symbol"]) == ["C", "B", "D", "F", "E", "A"] and "1 PREFER" not in set(o["pick"])
    assert "pick" not in order_by_pick(c, {}).columns and "pick" not in order_by_pick(c, {"pullback_ma": "bullish"}).columns
    assert order_by_pick(c.iloc[:0], {"gfs": "bullish"}).empty


def test_divergence_notes_are_printed_without_delta(capsys):
    c = pd.DataFrame({"rank": [1], "pick": ["2 OK"], "symbol": ["A"], "strategy": ["gfs"], "score": [1.0], "div_D": ["None"],
                      "div_W": ["None"], "div_M": ["None"], "div_shift": ["No"], "div_detail": [""], "signal_close": [1.0],
                      "entry_min": [None], "stop": [1.0], "risk_pct": [1.0], "target": [None], "target_pct": [None],
                      "qty": [1], "value": [1.0], "exit_mechanism": ["x"], "exit_rules": ["x"], "entry": ["x"]})
    print_scan(date(2026, 12, 4), c, pd.DataFrame(), ["gfs"], 1e6)
    assert "Choosing: leave out 3 SKIP" in capsys.readouterr().out
    print_scan(date(2026, 12, 4), c.assign(strategy="agfs"), pd.DataFrame(), ["agfs"], 1e6)
    out = capsys.readouterr().out
    assert "Choosing: 1 PREFER = all three" in out and "leave out 3 SKIP" not in out


def test_agfs_prefers_only_all_three_and_never_skips():
    from trader.screener import pick_label
    row = lambda d, w, r: {"div_D": d, "div_W": w, "range_shift": r, "div_shift": "No"}   # noqa: E731
    f = lambda *a: pick_label(row(*a), "all_three")                                        # noqa: E731
    assert f("Bullish", "None", "Yes") == f("None", "Bullish", "Yes") == "1 PREFER"
    assert f("Bullish", "None", "No") == f("Bullish", "Bearish", "Yes") == f("Bearish", "None", "No") == "2 OK"


def test_range_shift_uses_the_strategys_own_level_and_zone(monkeypatch):
    from trader import screener
    from trader.core.price_action import PriceAction
    seen = []
    monkeypatch.setattr(PriceAction, "rsi_shift", staticmethod(lambda d, k, tf, **kw: seen.append((k, kw)) or None))
    for n in ("gfs", "agfs"):
        assert screener.own_range_shift(None, S.strategies[n]["entry"]) == "No"
    e = S.strategies["agfs"]["entry"]
    assert [k for k, _ in seen] == ["bullish_range_shift", "strong_bullish"]
    assert seen[1][1] == {"tolerance": e["below"], "band": e["above"], "recent": e["touch_bars"]}
    assert screener.own_range_shift(None, S.strategies["weekly_rsi_sma20"]["entry"]) == "-"


def test_the_order_is_on_for_gfs_and_agfs_only():
    assert S.filters["rsi_divergence"]["screener_order"] == {"gfs": "skip_bearish", "agfs": "all_three"}


# ---- 2026-12-28: gfs / agfs age counts from the RSI support, not from an unbroken run -------------------
ZONE = {"daily_rsi_level": 60.0, "touch_bars": 3, "below": 3.0, "above": 4.0}


def _walk(targets):
    """A daily chart whose RSI follows `targets` (last days), after a long quiet climb."""
    from trader.core.indicators import rsi
    c = list(100 * np.cumprod(1 + np.tile([0.012, -0.006], 60)))
    for t in targets:
        lo, hi = c[-1] * .8, c[-1] * 1.2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if rsi(pd.Series(c + [mid]), 14).iloc[-1] < t else (lo, mid)
        c.append(mid)
    x = pd.Series(c, index=pd.bdate_range("2026-01-01", periods=len(c)))
    return pd.DataFrame({k: x for k in ("open", "high", "low", "close")})


def test_a_red_candle_does_not_reset_the_age():
    from trader.screener import support_age
    d = _walk([71, 73, 70.8, 62.3, 59.3, 65.8, 62.9, 65.3])                  # ETERNAL, 16 to 28 Dec 2026
    a = support_age(ZONE, d)
    assert a["age"] == 3 and a["day"] == d.index[-4].date() and a["rsi"] == pytest.approx(59.3, abs=.01)
    assert support_age(ZONE, d.iloc[:-2])["age"] == 1                        # the first day up was fresh


def test_a_lower_rsi_low_is_a_new_support():
    from trader.screener import support_age
    a = support_age(ZONE, _walk([77, 71, 62.8, 63.9, 60.9, 66.7]))           # RKFORGE, 18 to 28 Dec 2026
    assert a["age"] == 1 and a["rsi"] == pytest.approx(60.9, abs=.01)


def test_an_older_pullback_is_not_mixed_in():
    from trader.screener import support_age
    assert support_age(ZONE, _walk([58, 63, 72, 70, 62, 65]))["age"] == 1    # RSI was over 70 in between
    assert support_age({}, _walk([58, 63])) is None                          # no daily RSI level: old rule


def test_older_support_goes_behind_inside_its_pick():
    from trader.screener import order_by_pick
    b = {"div_D": "None", "div_W": "None", "div_shift": "No", "range_shift": "Yes"}
    c = pd.DataFrame([{"rank": i + 1, "symbol": s, "strategy": "agfs", "age": a, **b, "div_D": d}
                      for i, (s, a, d) in enumerate([("OLD", 3, "None"), ("NEW", 1, "None"), ("BEST", 5, "Bullish")])])
    assert list(order_by_pick(c, {"agfs": "all_three"}, {"agfs": 3})["symbol"]) == ["BEST", "NEW", "OLD"]
    assert list(order_by_pick(c, {"agfs": "all_three"})["symbol"]) == ["BEST", "OLD", "NEW"]
    assert "_old" not in order_by_pick(c, {"agfs": "all_three"}, {"agfs": 3}).columns


# ---- 2026-12-28: gfs / agfs age counts from the RSI support, not from an unbroken run -------------------
ZONE = {"daily_rsi_level": 60.0, "touch_bars": 3, "below": 3.0, "above": 4.0}


def _walk(targets):
    """A daily chart whose RSI follows `targets` (last days), after a long quiet climb."""
    from trader.core.indicators import rsi
    c = list(100 * np.cumprod(1 + np.tile([0.012, -0.006], 60)))
    for t in targets:
        lo, hi = c[-1] * .8, c[-1] * 1.2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if rsi(pd.Series(c + [mid]), 14).iloc[-1] < t else (lo, mid)
        c.append(mid)
    x = pd.Series(c, index=pd.bdate_range("2026-01-01", periods=len(c)))
    return pd.DataFrame({k: x for k in ("open", "high", "low", "close")})


def test_a_red_candle_does_not_reset_the_age():
    from trader.screener import support_age
    d = _walk([71, 73, 70.8, 62.3, 59.3, 65.8, 62.9, 65.3])                  # ETERNAL, 16 to 28 Dec 2026
    a = support_age(ZONE, d)
    assert a["age"] == 3 and a["day"] == d.index[-4].date() and a["rsi"] == pytest.approx(59.3, abs=.01)
    assert support_age(ZONE, d.iloc[:-2])["age"] == 1                        # the first day up was fresh


def test_a_lower_rsi_low_is_a_new_support():
    from trader.screener import support_age
    a = support_age(ZONE, _walk([77, 71, 62.8, 63.9, 60.9, 66.7]))           # RKFORGE, 18 to 28 Dec 2026
    assert a["age"] == 1 and a["rsi"] == pytest.approx(60.9, abs=.01)


def test_an_older_pullback_is_not_mixed_in():
    from trader.screener import support_age
    assert support_age(ZONE, _walk([58, 63, 72, 70, 62, 65]))["age"] == 1    # RSI was over 70 in between
    assert support_age({}, _walk([58, 63])) is None                          # no daily RSI level: old rule


def test_older_support_goes_behind_inside_its_pick():
    from trader.screener import order_by_pick
    b = {"div_D": "None", "div_W": "None", "div_shift": "No", "range_shift": "Yes"}
    c = pd.DataFrame([{"rank": i + 1, "symbol": s, "strategy": "agfs", "age": a, **b, "div_D": d}
                      for i, (s, a, d) in enumerate([("OLD", 3, "None"), ("NEW", 1, "None"), ("BEST", 5, "Bullish")])])
    assert list(order_by_pick(c, {"agfs": "all_three"}, {"agfs": 3})["symbol"]) == ["BEST", "NEW", "OLD"]
    assert list(order_by_pick(c, {"agfs": "all_three"})["symbol"]) == ["BEST", "OLD", "NEW"]
    assert "_old" not in order_by_pick(c, {"agfs": "all_three"}, {"agfs": 3}).columns
