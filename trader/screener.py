"""Read-only screener (2026-12-06): today's entry suggestions from the strategies, without touching
the paper-trading state.

It runs the normal EOD entry scan (same strategies, same filters, same ranking as `eod`) on a
throw-away state folder with an empty book and unlimited slots, then reports:

  candidates   every stock that gave an entry signal and passed all filters: strategy, rank/score,
               signal close, stop, risk %, a suggested quantity for a fresh book (--capital or the config's
               base_capital), how to enter
               and how the trade is exited
  filtered     every stock that gave a signal but was blocked, with the filter and its reason

Nothing in state/ is read or written. Exits for positions you already hold are not covered here -
that is what `eod` does.
"""
from __future__ import annotations

import copy
import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from trader import scan_report
from trader.brokers.paper import PaperBroker
from trader.core.calendar import TradingCalendar
from trader.core.config import Settings
from trader.core.indicators import rsi
from trader.core.models import Signal
from trader.engine.orchestrator import Engine
from trader.portfolio.state import StateStore
from trader.risk.sizing import effective_risk, size_entry
from trader.scan_report import print_divergence_shift  # noqa: F401 - used by the cli and tests
from trader.data.ath import AthHistory, ath_info
from trader.strategies.base import SymbolContext

def make_ath_history(settings: Settings):
    """AthHistory on Upstox (needs UPSTOX_ACCESS_TOKEN); None without a token = cache-only ATH."""
    try:
        from trader.core.config import ROOT
        from trader.data.upstox import UpstoxProvider
        cache = ROOT / settings.system["paths"]["cache_dir"]
        up = UpstoxProvider(settings.system["data"], settings.system["timezone"],
                            settings.universe["instruments"], cache)
        return AthHistory(up, settings.universe["instruments"], cache / "_ath")
    except Exception:                                       # noqa: BLE001 - TokenError etc.
        return None


def make_delta_source(settings: Settings):
    """DeltaSource on Upstox 1-minute candles (needs UPSTOX_ACCESS_TOKEN); None without a token."""
    try:
        from trader.core.config import ROOT
        from trader.data.delta import DeltaSource
        from trader.data.upstox import UpstoxProvider
        cache = ROOT / settings.system["paths"]["cache_dir"]
        up = UpstoxProvider(settings.system["data"], settings.system["timezone"],
                            settings.universe["instruments"], cache)
        return DeltaSource(up, settings.universe["instruments"], cache / "_delta", settings.system["timezone"])
    except Exception:                                       # noqa: BLE001 - TokenError etc.
        return None


AGE_LOOKBACK = 20          # how many sessions back signal_age looks for the first day of a run


def signal_age(strat, sym: str, provider, cal: TradingCalendar, asof: date,
               lookback: int = AGE_LOOKBACK) -> tuple[int | None, date | None, float | None, bool]:
    """How long has this setup been passing? Re-runs the strategy's own entry rules (filters are
    not re-checked) on each earlier session, stepping back one bar at a time until a day where
    it does NOT fire. Returns (age, first_day, first_close, capped): age 1 = today is the first
    day the rules pass (a fresh signal); age 3 = it also passed on the two sessions before, so
    the move may already be under way. capped = still passing `lookback` sessions back."""
    try:
        df = provider.get_daily(sym, asof)
    except Exception:                                       # noqa: BLE001 - informational only
        return None, None, None, False
    if df is None or df.empty or df.index[-1].date() != asof:
        return None, None, None, False
    age, first = 1, len(df) - 1
    for k in range(1, lookback + 1):
        if len(df) - k < 2:
            break
        dk = df.iloc[:len(df) - k]
        try:
            sig = strat.entry_signal(SymbolContext(sym, dk, dk.index[-1].date(), cal))
        except Exception:                                   # noqa: BLE001 - too little history etc.
            sig = None
        if sig is None:
            break
        age, first = age + 1, len(dk) - 1
    return age, df.index[first].date(), float(df["close"].iloc[first]), age > lookback


def support_age(entry: dict, daily: pd.DataFrame, lookback: int = AGE_LOOKBACK) -> dict | None:
    """Age of a gfs / agfs signal = sessions since daily RSI made its support low (2026-12-28, user: ETERNAL took
    support on 22 Dec; a red candle on the 24th must not make the signal of the 28th look fresh). 1 = RSI turned up
    today for the first time. Only the daily chart counts: a day the stock turned up from the strategy's RSI zone
    belongs to the pullback even if another rule (stop too far, weekly RSI) blocked it. The pullback ends after more
    than touch_bars sessions without such a day, or where RSI was over 10 points above the level. A lower RSI low
    inside it is a new support and starts the count again. None for strategies without a daily RSI level."""
    level = entry.get("daily_rsi_level")
    if level is None or daily is None or len(daily) < 30:
        return None
    level, touch = float(level), int(entry.get("touch_bars") or 3)
    close = daily["close"].iloc[-int(entry.get("rsi_window") or 750):]
    r = rsi(close, int(entry.get("rsi_period", 14)))
    low = r.rolling(touch).min()
    turn = (low.between(level - float(entry.get("below", 0)), level + float(entry.get("above", 0)))
            & (close > close.shift()) & (r > r.shift())).to_numpy()
    v, last = r.to_numpy(dtype=float), len(close) - 1
    first, quiet = last, 0
    for j in range(last - 1, max(last - lookback, 1) - 1, -1):
        if quiet > touch or not v[j] <= level + 10:
            break
        first, quiet = (j, 0) if turn[j] else (first, quiet + 1)
    lo = max(first - touch + 1, 0)
    k = lo + int(np.nanargmin(v[lo: last + 1]))
    return {"age": last - k, "day": close.index[k].date(), "close": float(close.iloc[k]), "rsi": float(v[k])}


def parse_money(text: str) -> float:
    """'500000', '5L', '5 lakh', '2.5cr', '1,00,000' -> rupees."""
    t = text.strip().lower().replace(",", "").replace("rs", "").replace("₹", "").strip()
    mult = 1.0
    for suffix, m in (("crore", 1e7), ("cr", 1e7), ("lakhs", 1e5), ("lakh", 1e5), ("lac", 1e5), ("l", 1e5),
                      ("k", 1e3)):
        if t.endswith(suffix):
            t, mult = t[: -len(suffix)].strip(), m
            break
    try:
        v = float(t) * mult
    except ValueError:
        raise ValueError(f"cannot read an amount from {text!r} - use e.g. 500000, 5L, 2.5cr") from None
    if v <= 0:
        raise ValueError("capital must be positive")
    return v


DIV_COLS = {"D": "div_D", "W": "div_W", "M": "div_M"}      # daily / weekly / monthly


def rsi_divergence(provider, sym: str, asof: date, cfg: dict, cal: TradingCalendar | None = None) -> dict:
    """RSI divergence columns: div_D, div_W, div_M = Bullish / Bearish / None per chart ("-" = not
    enough data); div_detail = the two swings behind each reading (CSV only)."""
    from trader.core.divergence import detect_all
    try:
        res = detect_all(provider.get_daily(sym, asof), list(DIV_COLS), cfg, cal)
    except Exception:                                       # noqa: BLE001 - informational only
        return {**{c: "-" for c in DIV_COLS.values()}, "div_detail": ""}
    return {**{DIV_COLS[t]: d.kind.capitalize() if d.enough_data else "-" for t, d in res.items()},
            "div_detail": "; ".join(d.describe() for d in res.values() if d.kind != "none")}


PREFER, OKAY, SKIP = "1 PREFER", "2 OK", "3 SKIP"
DIV_NOTES = {      # what the 2021-26 study says about each strategy's list (claude/divergence-as-ranking-test.md)
    "gfs": "leave out 3 SKIP (bearish divergence on D or W), it helped in 2021-23 and 2024-26. Bullish is NOT put "
           "first any more: on closing prices those signals did no better (38 trades)",
    "agfs": "1 PREFER = all three: no bearish + bullish divergence (D or W) + range_shift Yes (RSI holding 60). "
            "Rare, about once a month; 51 trades in 2021-26 averaged +2.5% against +1.9%, not proven. A bearish D "
            "or W alone is no reason to skip; div_M Bearish is a weak warning. Age 3+ (older support) is listed "
            "behind the younger ones: it earned less in 2021-23 and 2024-26",
    "weekly_rsi_sma20": "between similar stocks prefer the one whose div_W is not Bearish; ignore div_D and div_M",
    "breakout_trend": "a recent div_shift = Yes is a small plus; do not choose by divergence otherwise",
    "new_high_momentum": "do not move bullish-divergence stocks up, they did worse; div_D / div_W information only",
    "sr_reversal": "do not choose by divergence, it made results worse",
    "pullback_ma": "do not choose by divergence, it made results worse",
}


def pick_label(row: dict, rule: str = "bullish") -> str:
    """rule 'skip_bearish' (gfs), 'all_three' (agfs) or 'bullish' (gfs until 2026-12-29) - see screener_order in config/filters/rsi_divergence.json."""
    d = (row.get("div_D"), row.get("div_W"))
    bear, bull = "Bearish" in d, "Bullish" in d
    if rule == "all_three":
        return PREFER if bull and not bear and row.get("range_shift") == "Yes" else OKAY
    if bear:
        return SKIP
    if rule == "skip_bearish":
        return OKAY
    return PREFER if bull or row.get("div_shift") == "Yes" else OKAY


def order_by_pick(cands: pd.DataFrame, rules: dict[str, str], old_last: dict[str, int] | None = None) -> pd.DataFrame:
    """Label and re-order the candidates of the strategies in `rules` (best pick first, then the engine's
    rank). old_last {strategy: n}: inside a pick, signals of age n or more go behind the younger ones. They only swap places among themselves: the rows of every other strategy stay where they are."""
    names = set(rules) & set(cands["strategy"]) if not cands.empty else set()
    if not names:
        return cands
    out = cands.copy()
    out.insert(1, "pick", [pick_label(r, rules[r["strategy"]]) if r["strategy"] in names else "-"
                           for r in out.to_dict("records")])
    for st in names:
        at = out.index[out["strategy"] == st]
        part = out.loc[at]
        n = (old_last or {}).get(st)
        num = pd.to_numeric(part["age"].astype(str).str.rstrip("+"), errors="coerce") if n and "age" in part else None
        old = num >= n if num is not None else pd.Series(False, index=at)
        out.loc[at] = part.assign(_old=old).sort_values(["pick", "_old"], kind="stable").drop(columns="_old").to_numpy()
    return out.infer_objects()


def own_range_shift(daily: pd.DataFrame, entry: dict) -> str:
    """Yes / No: has RSI just done a range shift at the strategy's OWN daily RSI level - below it, crossed
    above, came back into the strategy's entry zone and turned up within its touch_bars? gfs = 40 (bullish
    range shift), agfs = 60 (strong bullish). "-" for strategies without such a level."""
    level = entry.get("daily_rsi_level")
    if level not in (40, 60):
        return "-"
    from trader.core.price_action import PriceAction
    kind = "bullish_range_shift" if level == 40 else "strong_bullish"
    ev = PriceAction.rsi_shift(daily, kind, "daily", tolerance=float(entry.get("below", 1)),
                               band=float(entry.get("above", 3)), recent=int(entry.get("touch_bars", 3)))
    return "Yes" if ev is not None else "No"


def divergence_shift_list(settings: Settings, provider, asof: date, symbols: list[str],
                          calendar: TradingCalendar) -> pd.DataFrame:
    """Every stock in `symbols` (not only the strategies' candidates) with a bullish divergence and an RSI
    range shift at the same daily low: the ones to buy next and those of the last 60 sessions still held
    under the exit rule - trader/core/divergence_shift.py."""
    from trader.core.divergence_shift import open_trades
    cfg, rows = settings.filters.get("rsi_divergence") or {}, []
    for sym in symbols:
        try:
            d = provider.get_daily(sym, asof)
            if d is None or d.empty or d.index[-1].date() != asof:
                continue
            hits = open_trades(d, cfg, calendar)
        except Exception:                                   # noqa: BLE001 - informational only
            continue
        for x, p in hits:
            rows.append({"symbol": sym, "age": x.age, "since": x.since, "close": round(float(d["close"].iloc[-1]), 2),
                         "entry": f"{'' if p.entry_known else '~'}{p.entry:.2f}",
                         "risk_pct": round((p.entry - x.stop) / p.entry * 100, 2), "first_stop": x.stop,
                         "level_3R": round(p.level_3r, 2), "stop_after_3R": round(p.stop_after_3r, 2),
                         "stop_now": round(p.stop_now, 2),
                         "gain_pct": round((float(d["close"].iloc[-1]) / p.entry - 1) * 100, 1), "exit_by": p.exit_by,
                         "status": p.status, "why": x.describe()})
    out = pd.DataFrame(rows)
    return out if out.empty else out.sort_values(["age", "risk_pct"]).reset_index(drop=True)


def target_type(meta: dict, cfg: dict) -> str:
    """How target 1 was set: 'swing high', '2R' or '1R, then 2R' (gfs family); 'target' for other strategies."""
    rr = float((cfg.get("entry") or {}).get("min_rr") or 0)
    if meta.get("ath") and meta.get("checkpoint"):
        return f"{float((cfg.get('exit') or {}).get('ath_checkpoint_r') or 0):g}R, then {rr:g}R"
    return {"rr": f"{rr:g}R", "swing": "swing high"}.get(meta.get("target_kind"), "target")


def run_scan(settings: Settings, provider, calendar: TradingCalendar, asof: date,
             strategies: list[str] | None = None,
             capital: float | None = None, age: bool = True, ath: bool = False,
             ath_pct: float = 2.0, ath_history=None, delta: bool = False,
             delta_source=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """capital: size the suggestions for a fresh book of this many rupees (default: the config's
    capital.base_capital). Per-trade risk %, position cap %, min notional etc. still come from
    risk_config, so they scale with it."""
    s = copy.deepcopy(settings)
    if capital is not None:
        s.risk["capital"]["base_capital"] = float(capital)
    if strategies:
        for name, cfg in s.strategies.items():
            cfg["enabled"] = name in strategies
    # A buy-stop strategy (gfs family, entry_mode buy_stop + execution intraday) is filled by the
    # engine on its TRIGGER session; the screener instead lists TODAY's setups as buy-stops for the
    # next session, so it scans those strategies in next-open mode (their setup_signal).
    from trader.strategies.base import build_strategy as _bs
    for name, cfg in s.strategies.items():
        if cfg.get("enabled") and (cfg.get("execution") or {}).get("mode") == "intraday" \
                and hasattr(_bs(name, cfg), "setup_signal"):
            cfg["execution"] = {**cfg["execution"], "mode": "next_open"}
    s.risk["portfolio"]["max_positions"] = 100_000          # every candidate gets a "slot"
    s.risk["portfolio"]["cash_sleeve"] = {"enabled": False}
    s.system.setdefault("universe_history", {})["enabled"] = False   # scan today's list
    with tempfile.TemporaryDirectory(prefix="scan_") as tmp:
        eng = Engine(s, provider, PaperBroker(s.fees, s.system["execution"]["slippage_bps"]),
                     StateStore(Path(tmp)), calendar)
        orders = eng.run_eod(asof)
        jpath = Path(tmp) / "journal.jsonl"
        journal = [json.loads(line) for line in jpath.read_text().splitlines()] if jpath.exists() else []

    rank = {}
    for r in journal:
        if r.get("event") == "SHORTLIST":
            rank = {(c["symbol"], c["strategy"]): (c["rank"], c["score"]) for c in r["candidates"]}
    cap = eng.capital
    base_cash = cap.initial_cash()
    if ath and ath_history is None:
        ath_history = make_ath_history(s)
    if delta and delta_source is None:
        delta_source = make_delta_source(s)
    rows = []
    for o in orders:
        if o.action != "ENTRY":
            continue
        strat = eng.strategies[o.strategy]
        close, stop = float(o.ref_price or 0), float(o.stop or 0)
        rk, sc = rank.get((o.symbol, o.strategy), (None, o.score))
        sig = Signal(o.symbol, o.strategy, o.action, o.created, o.reason, o.score, o.stop, o.ref_price, o.meta)
        # 2026-12-13: size, risk_pct and target_pct from the LOWEST possible fill when the strategy
        # only buys above some level (gfs family: above the alert high); otherwise from the close
        emin = strat.min_entry_price(sig)
        ref = max(float(emin), close) if emin else close
        risk, mode, _ = effective_risk(s.risk, strat.cfg)
        amt = cap.risk_amount(o.strategy, base_cash, mode, risk["per_trade"]["risk_pct_of_base"])
        qty, _why = size_entry(amt, ref, stop, cap.strategy_base(o.strategy, base_cash, mode), base_cash, risk) \
            if ref > 0 else (0, "")
        mech, target = strat.exit_plan(sig)
        if target and ref > 0 and target <= ref:
            mech += " - NOTE: already at/past the target, would exit at the first EOD after entry"
        # 2026-12-22: signal age - 1 = first day the rules pass; higher = the same setup has been on
        # the list for that many sessions and the entry is getting stale
        ag, first_day, first_close, capped = signal_age(strat, o.symbol, provider, calendar, asof) \
            if age else (None, None, None, False)
        try:
            sup = support_age(strat.cfg.get("entry") or {}, provider.get_daily(o.symbol, asof)) if age else None
        except Exception:                                   # noqa: BLE001 - informational only
            sup = None
        if sup is not None:                                 # gfs / agfs: count from the RSI support, not the run
            ag, first_day, first_close, capped = sup["age"], sup["day"], sup["close"], False
        # 2026-12-26: RSI divergence, settings from config/filters/rsi_divergence.json
        div = rsi_divergence(provider, o.symbol, asof, s.filters.get("rsi_divergence") or {}, calendar)
        try:
            from trader.core.divergence_shift import divergence_with_shift, exit_plan
            dd = provider.get_daily(o.symbol, asof)
            ds = divergence_with_shift(dd, s.filters.get("rsi_divergence") or {})
            div["div_shift"] = "Yes" if ds is not None and not exit_plan(dd, ds, calendar).closed else "No"
            div["range_shift"] = own_range_shift(dd, strat.cfg.get("entry") or {})
        except Exception:                                       # noqa: BLE001 - informational only
            div.setdefault("div_shift", "-")
            div["range_shift"] = "-"
        athr = {}
        if ath:
            try:
                dfa = provider.get_daily(o.symbol, asof)
            except Exception:                                   # noqa: BLE001 - informational only
                dfa = None
            pre = ath_history.pre_peak(o.symbol, dfa.index[0].date()) \
                if ath_history is not None and dfa is not None and not dfa.empty else None
            athr = ath_info(dfa, pre, ath_pct)
        dlt = {}
        if delta:
            from trader.filters.delta_flow import session_days, window_days
            n_d = window_days(strat.cfg)
            dv = None
            if delta_source is not None:
                try:
                    dd = provider.get_daily(o.symbol, asof)
                except Exception:                           # noqa: BLE001
                    dd = None
                days = session_days(dd, asof, n_d)
                dv = delta_source.get_window(o.symbol, days) if days else None
            dlt = {"delta": dv["delta"] if dv else None, "delta_pct": dv["delta_pct"] if dv else None,
                   "delta_days": n_d}
        rows.append({"rank": rk, "symbol": o.symbol, "strategy": o.strategy, "score": round(float(sc), 3),
                     "age": (f"{AGE_LOOKBACK}+" if capped else ag) if ag is not None else None,
                     "first_seen": first_day.isoformat() if first_day else None,
                     "run_pct": round((close / first_close - 1) * 100, 2) if first_close and close else None,
                     "support_rsi": round(sup["rsi"], 1) if sup else None,
                     **div,
                     "signal_close": round(close, 2), "entry_min": round(ref, 2) if emin else None,
                     "stop": round(stop, 2),
                     "risk_pct": round((ref - stop) / ref * 100, 2) if ref > 0 and stop else None,
                     "qty": int(qty), "value": round(qty * ref, 0),
                     "target": round(target, 2) if target else None,
                     "target_pct": round((target - ref) / ref * 100, 2) if target and ref > 0 else None,
                     "target_type": target_type(o.meta, strat.cfg) if target else None,
                     "target_2": round(float(o.meta["target"]), 2) if target and o.meta.get("ath")
                     and o.meta.get("checkpoint") and o.meta.get("target") else None,
                     "exit_mechanism": mech, **athr, **dlt,
                     "entry": strat.describe_entry(sig), "exit_rules": strat.describe_exit(), "why": o.reason})
    cands = pd.DataFrame(rows)
    if not cands.empty:
        cands = cands.sort_values(["rank", "strategy"], na_position="last").reset_index(drop=True)
        dcfg = s.filters.get("rsi_divergence") or {}
        cands = order_by_pick(cands, dcfg.get("screener_order") or {}, dcfg.get("old_support_last"))
    filt = pd.DataFrame([{"symbol": r["symbol"], "strategy": r["strategy"], "blocked_by": r["filter"],
                          "reason": r["reason"]} for r in journal if r.get("event") == "ENTRY_FILTERED"])
    if not filt.empty:
        filt = filt.sort_values(["strategy", "blocked_by", "symbol"]).reset_index(drop=True)
    return cands, filt


def print_scan(asof: date, cands: pd.DataFrame, filt: pd.DataFrame, enabled: list[str], base_capital: float,
               wide: bool = False, risk_pct: float = 0.0, max_pos_pct: float = 0.0) -> None:
    """The console report; layout in trader/scan_report.py."""
    scan_report.print_scan(asof, cands, filt, enabled, base_capital, wide, risk_pct, max_pos_pct, DIV_NOTES)
