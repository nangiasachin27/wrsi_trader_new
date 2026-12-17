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


def run_scan(settings: Settings, provider, calendar: TradingCalendar, asof: date,
             strategies: list[str] | None = None,
             capital: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        rows.append({"rank": rk, "symbol": o.symbol, "strategy": o.strategy, "score": round(float(sc), 3),
                     "signal_close": round(close, 2), "entry_min": round(ref, 2) if emin else None,
                     "stop": round(stop, 2),
                     "risk_pct": round((ref - stop) / ref * 100, 2) if ref > 0 and stop else None,
                     "qty": int(qty), "value": round(qty * ref, 0),
                     "target": round(target, 2) if target else None,
                     "target_pct": round((target - ref) / ref * 100, 2) if target and ref > 0 else None,
                     "exit_mechanism": mech,
                     "entry": strat.describe_entry(sig), "exit_rules": strat.describe_exit(), "why": o.reason})
    cands = pd.DataFrame(rows)
    if not cands.empty:
        cands = cands.sort_values(["rank", "strategy"], na_position="last").reset_index(drop=True)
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
              + (" - more than the book: take them in rank order until the money runs out"
                 if tot > base_capital else ""))
        zero = int((cands["qty"] == 0).sum())
        if zero:
            print(f"{zero} candidate(s) show qty 0: the trade would be below the minimum trade size "
                  f"(risk_config per_trade.min_notional) or the per-position cap at this capital")
    print(f"\n{len(cands)} CANDIDATE(S)")
    if cands.empty:
        print("  none")
    else:
        show = cands[["rank", "symbol", "strategy", "score", "signal_close", "entry_min", "stop", "risk_pct",
                      "target", "target_pct", "qty", "value", "exit_mechanism"]].copy()
        opt = ["entry_min", "target", "target_pct"]
        show[opt] = show[opt].astype(object).where(show[opt].notna(), "-")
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
