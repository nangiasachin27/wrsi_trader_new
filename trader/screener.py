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

import pandas as pd

from trader.brokers.paper import PaperBroker
from trader.core.calendar import TradingCalendar
from trader.core.config import Settings
from trader.core.models import Signal
from trader.engine.orchestrator import Engine
from trader.portfolio.state import StateStore
from trader.risk.sizing import effective_risk, size_entry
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
    "gfs": "list is ordered by pick: take 1 PREFER first (bullish divergence, no bearish), then 2 OK, leave out "
           "3 SKIP (bearish on D or W). 2021-26: skipping bearish helped, bullish first added a little; not proven",
    "agfs": "1 PREFER = all three: no bearish + bullish divergence (D or W) + range_shift Yes (RSI holding 60). "
            "Rare, about once a month; 77 trades in 2021-26 averaged +3.4% against +1.8%, not proven. A bearish D "
            "or W alone is no reason to skip; div_M Bearish is a weak warning",
    "weekly_rsi_sma20": "between similar stocks prefer the one whose div_W is not Bearish; ignore div_D and div_M",
    "breakout_trend": "a recent div_shift = Yes is a small plus; do not choose by divergence otherwise",
    "new_high_momentum": "do not move bullish-divergence stocks up, they did worse; div_D / div_W information only",
    "sr_reversal": "do not choose by divergence, it made results worse",
    "pullback_ma": "do not choose by divergence, it made results worse",
}


def pick_label(row: dict, rule: str = "bullish") -> str:
    """rule 'bullish' (gfs) or 'all_three' (agfs) - see screener_order in config/filters/rsi_divergence.json."""
    d = (row.get("div_D"), row.get("div_W"))
    bear, bull = "Bearish" in d, "Bullish" in d
    if rule == "all_three":
        return PREFER if bull and not bear and row.get("range_shift") == "Yes" else OKAY
    if bear:
        return SKIP
    return PREFER if bull or row.get("div_shift") == "Yes" else OKAY


def order_by_pick(cands: pd.DataFrame, rules: dict[str, str]) -> pd.DataFrame:
    """Label and re-order the candidates of the strategies in `rules` (best pick first, then the engine's
    rank). They only swap places among themselves: the rows of every other strategy stay where they are."""
    names = set(rules) & set(cands["strategy"]) if not cands.empty else set()
    if not names:
        return cands
    out = cands.copy()
    out.insert(1, "pick", [pick_label(r, rules[r["strategy"]]) if r["strategy"] in names else "-"
                           for r in out.to_dict("records")])
    for st in names:
        at = out.index[out["strategy"] == st]
        out.loc[at] = out.loc[at].sort_values("pick", kind="stable").to_numpy()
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


def print_divergence_shift(df: pd.DataFrame, n_symbols: int, calendar: TradingCalendar | None = None) -> None:
    print(f"\nDIVERGENCE + RANGE SHIFT, daily, {n_symbols} stocks (whole list, not tied to a strategy)")
    print("price made a lower low, RSI a higher low, and that RSI low held the 40 level. Paper-track: most of "
          "these lose, the winners are bigger")
    new = df[df["age"] == 1] if not df.empty else df
    old = df[df["age"] > 1] if not df.empty else df
    if not df.empty:
        print("EXIT RULE  1) sell at the next open after a CLOSE below first_stop  2) price reaches level_3R: do "
              "not sell, raise the stop to stop_after_3R (also on a close)  3) sell what is left on exit_by "
              "(session 60)")
        last = max(df["exit_by"])
        if calendar is not None and calendar.holidays and last[:4] > str(max(calendar.holidays).year):
            print(f"NOTE: config/holidays.json has no {last[:4]} holidays yet, so exit_by can be a few sessions "
                  f"early (update it with scripts/fetch_holidays.py)")
    print(f"\nNEW TODAY - buy at the next open ({len(new)})" + ("" if len(new) else "\n  none"))
    if len(new):
        print("entry (~) = today's close. After buying: R = your price - first_stop, 3R level = price + 3 x R, "
              "stop after 3R = price + R")
        print(new.drop(columns=["why", "age", "stop_now", "gain_pct", "status"]).to_string(index=False))
        for r in new.itertuples():
            print(f"  {r.symbol}: {r.why}" + ("  (an earlier setup of this stock is still open below)"
                                              if r.symbol in set(old["symbol"]) else ""))
    print(f"\nSTILL OPEN if bought at the open after 'since' - too late to buy now ({len(old)})"
          + ("" if len(old) else "\n  none"))
    if len(old):
        o = old.assign(sell=old["status"].str.startswith("SELL")).sort_values(["sell", "age"], ascending=[False, True])
        print(o.drop(columns=["why", "sell", "level_3R", "stop_after_3R"]).to_string(index=False))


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
                     **div,
                     "signal_close": round(close, 2), "entry_min": round(ref, 2) if emin else None,
                     "stop": round(stop, 2),
                     "risk_pct": round((ref - stop) / ref * 100, 2) if ref > 0 and stop else None,
                     "qty": int(qty), "value": round(qty * ref, 0),
                     "target": round(target, 2) if target else None,
                     "target_pct": round((target - ref) / ref * 100, 2) if target and ref > 0 else None,
                     "exit_mechanism": mech, **athr, **dlt,
                     "entry": strat.describe_entry(sig), "exit_rules": strat.describe_exit(), "why": o.reason})
    cands = pd.DataFrame(rows)
    if not cands.empty:
        cands = cands.sort_values(["rank", "strategy"], na_position="last").reset_index(drop=True)
        cands = order_by_pick(cands, (s.filters.get("rsi_divergence") or {}).get("screener_order") or {})
    filt = pd.DataFrame([{"symbol": r["symbol"], "strategy": r["strategy"], "blocked_by": r["filter"],
                          "reason": r["reason"]} for r in journal if r.get("event") == "ENTRY_FILTERED"])
    if not filt.empty:
        filt = filt.sort_values(["strategy", "blocked_by", "symbol"]).reset_index(drop=True)
    return cands, filt


def print_scan(asof: date, cands: pd.DataFrame, filt: pd.DataFrame, enabled: list[str], base_capital: float,
               wide: bool = False, risk_pct: float = 0.0, max_pos_pct: float = 0.0) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200 if wide else 70)
    pd.set_option("display.max_rows", 500)
    print(f"\nSCREENER {asof}  strategies: {', '.join(enabled) or 'none'}")
    print(f"qty/value = suggested size for a fresh Rs{base_capital / 1e5:g}L book at the signal close, or at "
          f"entry_min where the strategy only buys above a level (risk_pct and target_pct use the same price): "
          f"risk {risk_pct:g}% (Rs{base_capital * risk_pct / 100:,.0f}) per trade, max {max_pos_pct:g}% "
          f"(Rs{base_capital * max_pos_pct / 100:,.0f}) per position; the engine re-sizes at the actual open")
    if not cands.empty:
        tot = cands["value"].sum()
        print(f"total if all are bought: Rs{tot:,.0f} ({tot / base_capital * 100:.0f}% of the book)"
              + (" - more than the book: take them from the top of the list until the money runs out"
                 if tot > base_capital else ""))
        zero = int((cands["qty"] == 0).sum())
        if zero:
            print(f"{zero} candidate(s) show qty 0: the trade would be below the minimum trade size "
                  f"(risk_config per_trade.min_notional) or the per-position cap at this capital")
    if not cands.empty and "age" in cands.columns and cands["age"].notna().any():
        print("age = sessions the strategy's rules have passed in a row, today included (1 = first day = "
              "fresh; 2+ = the same setup was already on the list - first_seen is the fresh day, run_pct "
              "the close's move since then); filters are not re-checked for earlier days")
    if not cands.empty and "ath" in cands.columns and cands["ath"].notna().any():
        part = cands[cands["ath"].notna() & ~cands["ath_full"].astype(bool)]
        print("ath = NEW ATH (today's high is the highest on record) / near ATH (close within the --ath-pct "
              "of it); from_ath_pct = close vs that high; ath_date = when it was made"
              + ("" if part.empty else
                 f". WARNING: {len(part)} candidate(s) checked against the cache only (no UPSTOX_ACCESS_TOKEN "
                 f"or fetch failed) - their high is only since {part['ath_since'].min()}"))
    if not cands.empty and "div_D" in cands.columns:
        print("div_D / div_W / div_M = RSI divergence on the daily / weekly / monthly chart (completed bars): "
              "Bearish = price higher high, RSI lower high; Bullish = price lower low, RSI higher low. "
              "div_shift = Yes: a bullish daily divergence and an RSI range shift at 40 on the same low (rare). "
              "range_shift = Yes: RSI was below the strategy's own level, crossed it, came back and held it "
              "(gfs 40, agfs 60)")
        for r in cands[cands["div_detail"].astype(bool)].itertuples():
            print(f"  {r.symbol}: {r.div_detail}")
    if not cands.empty and "delta" in cands.columns:
        miss = int(cands["delta"].isna().sum())
        print("delta = ESTIMATED volume delta of the signal day from 1-minute candles (volume of minutes that "
              "closed up minus minutes that closed down, in shares); delta_pct = delta / day's volume x 100 "
              "(-100..+100, comparable across stocks). delta_days = sessions added up (the strategy's "
              "delta_days: 1 = signal day, 5 = its week). + = buying pressure, - = selling pressure. Not true "
              "bid/ask delta. Information only: on gfs signals of 2022-26 a higher delta did not give better trades"
              + (f". {miss} candidate(s) without a value (no UPSTOX_ACCESS_TOKEN, no minute data, or the "
                 f"day's candles not final yet)" if miss else ""))
    if not cands.empty and "div_D" in cands.columns:
        ordered = set(cands.loc[cands["pick"] != "-", "strategy"]) if "pick" in cands.columns else set()
        print("\nUSING DIVERGENCE TO CHOOSE")
        for st in cands["strategy"].unique():
            if st not in ("gfs", "agfs") or st in ordered:       # these two notes describe the ordered list
                print(f"  {st}: {DIV_NOTES.get(st, 'not tested, information only')}")
    print(f"\n{len(cands)} CANDIDATE(S)")
    if cands.empty:
        print("  none")
    else:
        cols = ["rank"] + (["pick"] if "pick" in cands.columns else []) + ["symbol", "strategy", "score"] + \
            [c for c in (*DIV_COLS.values(), "div_shift", "range_shift") if c in cands.columns] + \
            (["age", "first_seen", "run_pct"] if "age" in cands.columns else []) + \
            (["ath", "from_ath_pct", "ath_date"] if "ath" in cands.columns else []) + \
            (["delta", "delta_pct", "delta_days"] if "delta" in cands.columns else []) + \
            ["signal_close", "entry_min", "stop", "risk_pct", "target", "target_pct", "qty", "value",
             "exit_mechanism"]
        show = cands[cols].copy()
        opt = [c for c in ["entry_min", "target", "target_pct", "age", "first_seen", "run_pct",
                           "ath", "from_ath_pct", "ath_date", "delta", "delta_pct"] if c in show]
        show[opt] = show[opt].astype(object).where(show[opt].notna(), "-")
        if "ath" in show:
            show["ath"] = show["ath"].replace("", "-")
        print(show.to_string(index=False))
        print("\nHOW TO TRADE THEM")
        for st, g in cands.groupby("strategy", sort=False):
            print(f"  {st}")
            print(f"    exit rules: {g['exit_rules'].iloc[0]}  (each stock's own plan: exit_mechanism)")
            if g["entry"].nunique() == 1:
                print(f"    entry: {g['entry'].iloc[0]}  ({', '.join(g['symbol'])})")
            else:
                for _, r in g.iterrows():
                    print(f"    entry {r['symbol']:<12}: {r['entry']}")
    print(f"\n{len(filt)} SIGNAL(S) BLOCKED BY A FILTER")
    if filt.empty:
        print("  none")
    else:
        print(filt.to_string(index=False))
