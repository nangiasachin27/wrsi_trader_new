"""
Forward-track a list of screener candidates through their own strategy's entry and exit rules,
day by day, from the cached daily data. Read-only (nothing in state/ is touched).

    python scripts/track_candidates.py test/candidates.csv --date 2026-12-11
    python scripts/track_candidates.py test/candidates.csv --date 2026-12-11 --detail test/track_days.csv
    python scripts/track_candidates.py test/agfs_2026-12-11.csv --date 2026-12-11 --out test/agfs_tracked.csv
    python scripts/track_candidates.py test/candidates.csv --date 2026-12-11 --live   # on the entry day itself

Input CSV: one row per candidate with at least `symbol`, `strategy` (any strategy in
config/strategies, enabled or not), `signal_close`, `stop`; `sno` and `signal_date` are optional.
A screener CSV (python -m trader.cli scan ... --csv) works as it is.
--date is the signal day (the screener's --date); a `signal_date` column overrides it per row.

For each row:
  1. The signal is re-created by running the strategy on the signal day, so entry and exit use the
     strategy's full state (alert high, targets, phase ...). If it does not come back (the cache
     or the config changed since the screener ran) the row is marked "not reproduced".
  2. Entry on the NEXT trading day, through the strategy's own open check (validate_open, e.g. the
     R:R re-check):
       - next-open strategies: at that day's open (gfs family in open_above mode: only if it opens
         above the alert high);
       - buy-stop strategies (gfs family with entry_mode buy_stop): when that day's high trades
         above the alert high - filled at the alert high, or at the open if it gapped above.
     Not filled -> status "no entry" with the reason; the stock is not retried later.
  3. Every day from the entry day on, the same close-based management as the engine:
     stop_level() then exit_signal() at the close; an exit fills at the next open.
     (execution.stop_orders "gtt" is honoured: a low through the stop sells at min(open, stop).)
  4. Stops when it exits or the data runs out (status "open").
--live (on the entry day, before the cache has today's bar): today's open comes from Upstox
(get_open_quotes, needs UPSTOX_ACCESS_TOKEN) for rows whose entry day is today; the entry check runs
on it and the row shows "open (entered today on the live open)" or "no entry (live open)". Exits
start from the first completed daily bar (re-run after the close + fetch_history).
Prices include the configured slippage (system_config execution.slippage_bps); fees are ignored.

Output (default <input>_tracked.csv): the input columns, then
  status, entry_date, entry, exit_date, exit, exit_reason, days, ret_pct, R, pnl_rs, qty,
  best_pct (highest close vs entry), worst_pct (lowest close), last_stop,
  then one column per trading day (YYYY-MM-DD) with that day's close while the trade is open.
R = return / initial risk (entry - initial stop); pnl_rs and qty assume the config's risk per
trade (base_capital x risk_pct_of_base, e.g. Rs 8,000) sized at the actual entry.
--detail writes a long table: one row per stock per day with close, stop, phase and what happened.
Also written every run: <input>_status.csv (--status to rename) - the daily status sheet of the
stocks that were ENTERED: symbol, strategy, date (entry day), open, event (ENTRY at ... (why)),
stop / close / phase (latest), status, exit_date, exit, exit_reason, ret_pct, R, then one column per
trading day AFTER the entry day (DD-MM-YYYY) with that day's close - run it daily after
fetch_history and a new column appears.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trader.core.calendar import TradingCalendar
from trader.core.config import ROOT, load_settings
from trader.core.models import Lot, PendingOrder, Position
from trader.data.historical import load_csv_dir
from trader.strategies.base import SymbolContext, build_strategy


def _d(x) -> date:
    return pd.Timestamp(x).date()


def track_one(row: dict, df: pd.DataFrame, strat, slip: float, gtt: bool, risk_rs: float,
              end: date | None, live: tuple[date, float] | None = None) -> tuple[dict, list[dict]]:
    sym, sig_day = row["symbol"], _d(row["signal_date"])
    out = {"status": "", "entry_date": None, "entry": None, "exit_date": None, "exit": None,
           "exit_reason": "", "days": None, "ret_pct": None, "R": None, "pnl_rs": None, "qty": None,
           "best_pct": None, "worst_pct": None, "last_stop": None}
    detail: list[dict] = []
    if end is not None:
        df = df.loc[:pd.Timestamp(end)]
    days = list(df.index)
    cal = TradingCalendar(set(), trading_days=[t.date() for t in days])
    if pd.Timestamp(sig_day) not in df.index:
        out["status"] = f"no data for the signal day {sig_day}"
        return out, detail
    i_sig = days.index(pd.Timestamp(sig_day))
    ex = (getattr(strat, "cfg", {}) or {}).get("execution") or {}
    buy_stop = bool(getattr(strat, "intraday", False))
    if buy_stop and not hasattr(strat, "setup_signal"):
        out["status"] = "intraday-execution strategy without a setup_signal: not simulated by this script"
        return out, detail

    # 1. re-create the signal (buy-stop strategies: the alert-day setup)
    ctx0 = SymbolContext(sym, df.iloc[:i_sig + 1], sig_day, cal)
    sig = strat.setup_signal(ctx0) if buy_stop else strat.entry_signal(ctx0)
    if sig is None:
        out["status"] = "not reproduced (no signal on that day with today's cache/config)"
        return out, detail
    close_now = float(df["close"].iloc[i_sig])
    note = []
    if row.get("stop") is not None and not pd.isna(row["stop"]) and sig.stop and abs(sig.stop - float(row["stop"])) > 0.01:
        note.append(f"stop re-created as {sig.stop:.2f} (csv {float(row['stop']):.2f})")
    if row.get("signal_close") is not None and not pd.isna(row["signal_close"]) \
            and abs(close_now / float(row["signal_close"]) - 1) > 0.005:
        note.append(f"cache close {close_now:.2f} vs csv {float(row['signal_close']):.2f}")

    # 2. entry at the next open
    if i_sig + 1 >= len(days):
        if live is None:
            out["status"] = "waiting for the entry day (no later data yet)"
            return out, detail
        # --live: the entry day is today and the cache has no bar for it yet - decide the entry
        # on today's live open; exits start with the first completed daily bar
        e_day, o_px = pd.Timestamp(live[0]), float(live[1])
    else:
        e_day, o_px = days[i_sig + 1], float(df["open"].iloc[i_sig + 1])
    prev_close = close_now
    raw_open = o_px
    is_live = i_sig + 1 >= len(days)
    if buy_stop:
        # buy-stop at the alert high for this one session: filled when the high trades above it,
        # at the trigger, or at the open on a gap above it
        trig = float(sig.meta["alert_high"])
        sig.meta["trigger"] = trig
        if is_live:
            if not o_px > trig:
                out["status"] = "buy-stop pending (live)"
                out["exit_reason"] = (f"opened {o_px:.2f}, buy-stop at {trig:.2f} not triggered at the open - "
                                      f"decided at the close (re-run after fetch_history)")
                return out, detail
            hi = o_px
        else:
            hi = float(df["high"].iloc[i_sig + 1])
            if not hi > trig:
                out["status"] = "no entry"
                out["exit_reason"] = f"buy-stop {trig:.2f} not triggered (high {hi:.2f})"
                detail.append({"symbol": sym, "date": e_day.date(), "open": o_px, "event": f"NO ENTRY: {out['exit_reason']}"})
                return out, detail
        o_px = max(o_px, trig)                         # the buy-stop fill (before slippage)
    order = PendingOrder(sym, strat.name, "ENTRY", sig_day.isoformat(), e_day.date().isoformat(),
                         sig.reason, sig.score or 0.0, sig.stop, sig.ref_price, copy.deepcopy(sig.meta or {}))
    ok, why = strat.validate_open(order, o_px, prev_close)
    if not ok:
        out["status"] = "no entry" + (" (live open)" if is_live else "")
        out["exit_reason"] = why
        detail.append({"symbol": sym, "date": e_day.date(), "open": o_px, "event": f"NO ENTRY: {why}"})
        return out, detail
    fill = o_px * (1 + slip)
    stop0 = float(order.stop if order.stop is not None else sig.stop)
    risk_ps = fill - stop0
    qty = int(math.floor(risk_rs / risk_ps)) if risk_ps > 0 and risk_rs > 0 else 0
    meta = copy.deepcopy((order.meta or {}).get("position_meta") or {})
    meta.setdefault("initial_stop", stop0)
    pos = Position(sym, strat.name, [Lot(max(qty, 1), fill, e_day.date().isoformat())], stop=stop0,
                   last_price=fill, opened=e_day.date().isoformat(), meta=meta)
    out.update({"entry_date": e_day.date(), "entry": round(fill, 2), "qty": qty, "entry_open": round(raw_open, 2),
                "entry_event": f"ENTRY at {fill:.2f} ({why})", "phase": meta.get("phase", ""), "last_close": None})
    detail.append({"symbol": sym, "date": e_day.date(), "open": o_px, "event": f"ENTRY at {fill:.2f} ({why})",
                   "stop": round(stop0, 2)})
    if is_live:                                        # live entry, nothing after it yet
        out.update({"status": "open (entered today on the live open)", "last_stop": round(stop0, 2),
                    "days": 0, "_closes": {}})
        if note:
            out["exit_reason"] = "; ".join(note)
        return out, detail

    closes: dict[str, float] = {}
    exit_px, exit_day, reason = None, None, ""
    hard = buy_stop and ex.get("hard_stop", True)        # buy-stop strategies' resting stop
    k = i_sig + 1
    if buy_stop and ex.get("same_bar_stop", "assume_hit") == "assume_hit" \
            and float(df["low"].iloc[k]) <= stop0 + 1e-9:
        exit_px, exit_day = stop0 * (1 - slip), days[k]
        reason = f"stop {stop0:.2f} hit on the entry session (low {float(df['low'].iloc[k]):.2f}; assumed after the entry)"
        detail.append({"symbol": sym, "date": days[k].date(), "event": reason})
        k = len(days)
    while k < len(days):
        day, bar = days[k], df.iloc[k]
        # resting stop during the session: GTT (system-wide) or a buy-stop strategy's hard stop
        # (from the session after entry; the entry session is handled above)
        if (gtt or (hard and k > i_sig + 1)) and pos.stop and float(bar["low"]) <= pos.stop:
            px = min(float(bar["open"]), pos.stop)
            exit_px, exit_day = px * (1 - slip), day
            reason = (f"{'GTT' if gtt else 'hard'} stop {pos.stop:.2f} hit (low {float(bar['low']):.2f}"
                      f"{', gapped below - filled at the open' if float(bar['open']) < pos.stop else ''})")
            detail.append({"symbol": sym, "date": day.date(), "close": float(bar["close"]), "stop": round(pos.stop, 2),
                           "event": reason})
            break
        ctx = SymbolContext(sym, df.iloc[:k + 1], day.date(), cal)
        pos.last_price = ctx.last_close
        closes[day.date().isoformat()] = round(ctx.last_close, 2)
        pos.stop = strat.stop_level(ctx, pos) or pos.stop
        sig_x = strat.exit_signal(ctx, pos)
        ev = {"symbol": sym, "date": day.date(), "close": round(ctx.last_close, 2), "stop": round(pos.stop, 2),
              "phase": pos.meta.get("phase", ""), "event": ""}
        if pos.meta.get("target1_note") and not any(d.get("note") == pos.meta["target1_note"] for d in detail):
            ev["note"] = pos.meta["target1_note"]
        if sig_x is not None and getattr(sig_x, "action", "EXIT") != "TRIM":
            ev["event"] = f"EXIT signal: {sig_x.reason}"
            detail.append(ev)
            reason = sig_x.reason
            if k + 1 < len(days):
                exit_day = days[k + 1]
                exit_px = float(df["open"].iloc[k + 1]) * (1 - slip)
                detail.append({"symbol": sym, "date": exit_day.date(), "open": float(df["open"].iloc[k + 1]),
                               "event": f"EXIT at {exit_px:.2f}"})
            else:
                out["status"] = "exit at next open (signal on the last day of data)"
            break
        if sig_x is not None:
            ev["event"] = f"TRIM signal ignored by this script: {sig_x.reason}"
        detail.append(ev)
        k += 1

    held = pd.Series(closes, dtype=float)
    out["last_stop"] = round(pos.stop, 2) if pos.stop else None
    out["phase"] = pos.meta.get("phase", "")
    out["last_close"] = round(float(held.iloc[-1]), 2) if len(held) else None
    if len(held):
        out["best_pct"] = round((held.max() / fill - 1) * 100, 2)
        out["worst_pct"] = round((held.min() / fill - 1) * 100, 2)
    if exit_px is not None:
        out.update({"status": "closed", "exit_date": exit_day.date(), "exit": round(exit_px, 2),
                    "exit_reason": reason, "days": (exit_day.date() - e_day.date()).days})
        last = exit_px
    else:
        out["status"] = out["status"] or "open"
        out["exit_reason"] = out["exit_reason"] or reason
        last = float(held.iloc[-1]) if len(held) else fill
        out["days"] = (days[-1].date() - e_day.date()).days
    out["ret_pct"] = round((last / fill - 1) * 100, 2)
    out["R"] = round((last - fill) / risk_ps, 2) if risk_ps > 0 else None
    out["pnl_rs"] = round((last - fill) * qty) if qty else None
    if note:
        out["exit_reason"] = (out["exit_reason"] + " | " if out["exit_reason"] else "") + "; ".join(note)
    out["_closes"] = closes
    return out, detail


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="candidates CSV (symbol, strategy, signal_close, stop)")
    ap.add_argument("--date", help="signal day YYYY-MM-DD (unless the CSV has a signal_date column)")
    ap.add_argument("--end", help="last day to simulate (default: latest cached bar)")
    ap.add_argument("--data-dir", help="CSV dir (default: system cache_dir)")
    ap.add_argument("--out", help="output CSV (default: <input>_tracked.csv)")
    ap.add_argument("--detail", help="also write a day-by-day long table here")
    ap.add_argument("--status", help="daily status sheet of the ENTERED stocks (default: <input>_status.csv)")
    ap.add_argument("--live", action="store_true",
                    help="during the entry day: take today's open from Upstox (UPSTOX_ACCESS_TOKEN) for rows "
                         "whose entry day is today and not yet in the cache")
    a = ap.parse_args()

    src = Path(a.csv)
    rows = pd.read_csv(src, sep=None, engine="python")          # comma or tab separated
    rows.columns = [c.strip() for c in rows.columns]
    # a screener CSV has text columns named entry/exit - keep them, under names that don't clash
    for c in ("entry", "exit", "exit_date", "entry_date", "status"):
        if c in rows.columns:
            rows = rows.rename(columns={c: f"{c}_screener"})
    need = {"symbol", "strategy"}
    if not need <= set(rows.columns):
        raise SystemExit(f"the CSV needs columns {sorted(need)}; it has {list(rows.columns)}")
    if "signal_date" not in rows.columns:
        if not a.date:
            raise SystemExit("give --date (the screener date) or a signal_date column")
        rows["signal_date"] = a.date
    rows["symbol"] = rows["symbol"].astype(str).str.strip().str.upper()
    rows["strategy"] = rows["strategy"].astype(str).str.strip()

    s = load_settings()
    unknown = sorted(set(rows["strategy"]) - set(s.strategies))
    if unknown:
        raise SystemExit(f"unknown strategy name(s): {unknown}; known: {sorted(s.strategies)}")
    strats = {n: build_strategy(n, copy.deepcopy(s.strategies[n])) for n in rows["strategy"].unique()}
    ex = s.system.get("execution", {})
    slip = float(ex.get("slippage_bps", 0)) / 1e4
    gtt = ex.get("stop_orders") == "gtt"
    pt, capc = s.risk.get("per_trade", {}), s.risk.get("capital", {})
    risk_rs = float(capc.get("base_capital", 0)) * float(pt.get("risk_pct_of_base", 0)) / 100
    data = load_csv_dir(a.data_dir or ROOT / s.system["paths"]["cache_dir"])
    end = _d(a.end) if a.end else None

    live_opens: dict[str, float] = {}
    today = None
    if a.live:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        from trader.data.upstox import UpstoxProvider
        today = datetime.now(ZoneInfo(s.system.get("timezone", "Asia/Kolkata"))).date()
        cal = TradingCalendar({date.fromisoformat(h) for h in s.holidays})
        due = [r["symbol"] for r in rows.to_dict("records") if r["symbol"] in data
               and pd.Timestamp(r["signal_date"]) in data[r["symbol"]].index
               and data[r["symbol"]].index[-1] == pd.Timestamp(r["signal_date"])
               and cal.next_trading_day(_d(r["signal_date"])) == today]
        if due:
            prov = UpstoxProvider(s.system["data"], s.system["timezone"], s.universe["instruments"],
                                  ROOT / s.system["paths"]["cache_dir"])
            known = [x for x in dict.fromkeys(due) if x in s.universe["instruments"]]
            live_opens = prov.get_open_quotes(known, today)
            missing = sorted(set(known) - set(live_opens))
            print(f"--live: today's open for {len(live_opens)} of {len(set(due))} stock(s) due to enter on {today}"
                  + (f"; no open yet for {', '.join(missing)}" if missing else ""))
        else:
            print(f"--live: no row's entry day is today ({today}) - nothing to fetch")

    results, details, day_cols = [], [], set()
    for row in rows.to_dict("records"):
        df = data.get(row["symbol"])
        if df is None:
            r = {"status": "no cached data"}
        else:
            lv = (today, live_opens[row["symbol"]]) if row["symbol"] in live_opens else None
            r, det = track_one(row, df, strats[row["strategy"]], slip, gtt, risk_rs, end, lv)
            details += det
        closes = r.pop("_closes", {})
        day_cols |= set(closes)
        results.append({**row, **r, **closes})

    out = pd.DataFrame(results)
    full = out.copy()
    fixed = list(rows.columns) + ["status", "entry_date", "entry", "exit_date", "exit", "exit_reason", "days",
                                  "ret_pct", "R", "pnl_rs", "qty", "best_pct", "worst_pct", "last_stop"]
    fixed = [c for c in dict.fromkeys(fixed) if c in out.columns]
    out = out[fixed + sorted(day_cols)]
    dst = Path(a.out) if a.out else src.with_name(src.stem + "_tracked.csv")
    out.to_csv(dst, index=False)

    # console summary
    st = out["status"].fillna("")
    entered = out[out["entry"].notna()]
    closed = out[st == "closed"]
    noent = st.str.startswith("no entry")
    opened = st.str.startswith("open") | st.str.startswith("exit at")
    print(f"{len(out)} candidates  |  entered {len(entered)}  |  no entry {int(noent.sum())}  |  "
          f"closed {len(closed)}  |  still open {int(opened.sum())}  |  other {int((~noent & ~opened & (st != 'closed')).sum())}")
    entered = entered[entered["ret_pct"].notna()]          # live entries have no return yet
    if len(entered):
        wins = (entered["ret_pct"] > 0).sum()
        print(f"entered trades: {wins} up / {len(entered) - wins} down, average {entered['ret_pct'].mean():+.2f}%, "
              f"average R {entered['R'].mean():+.2f}"
              + (f", P&L Rs {entered['pnl_rs'].sum():+,.0f} at Rs {risk_rs:,.0f} risk per trade" if risk_rs else "")
              + "  (open trades at their last close)")
    cols = ["symbol", "strategy", "status", "entry_date", "entry", "exit_date", "exit", "ret_pct", "R", "days",
            "exit_reason"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500):
        show = out[[c for c in cols if c in out.columns]].astype(object)
        print(show.where(show.notna(), "-").to_string(index=False))
    print(f"\nwrote {dst}  ({len(day_cols)} day column(s))")

    # daily status sheet: one row per entered stock - entry, current stop / close / phase, then the
    # close of every day after the entry day (DD-MM-YYYY), so each daily run adds a column
    ent = full[full["entry"].notna()].copy()
    if len(ent):
        after = []
        for c in sorted(day_cols):
            if (ent["entry_date"].astype(str) < c).any():
                after.append(c)
        for c in after:                                      # entry-day close is not an "after" column
            ent.loc[ent["entry_date"].astype(str) >= c, c] = None
        ren = {c: pd.Timestamp(c).strftime("%d-%m-%Y") for c in after}
        sheet = pd.DataFrame({
            "symbol": ent["symbol"], "strategy": ent["strategy"],
            "date": pd.to_datetime(ent["entry_date"]).dt.strftime("%d-%m-%Y"),
            "open": ent["entry_open"], "event": ent["entry_event"], "stop": ent["last_stop"],
            "close": ent["last_close"], "phase": ent["phase"], "status": ent["status"],
            "exit_date": pd.to_datetime(ent["exit_date"]).dt.strftime("%d-%m-%Y"), "exit": ent["exit"],
            "exit_reason": ent["exit_reason"], "ret_pct": ent["ret_pct"], "R": ent["R"]})
        sheet = pd.concat([sheet, ent[after].rename(columns=ren)], axis=1)
        sdst = Path(a.status) if a.status else src.with_name(src.stem + "_status.csv")
        sheet.to_csv(sdst, index=False)
        last5 = [ren[c] for c in after[-5:]]
        with pd.option_context("display.width", 250, "display.max_colwidth", 40, "display.max_rows", 500):
            v = sheet[["symbol", "date", "open", "stop", "close", "phase", "status"] + last5].astype(object)
            print("\nentered stocks (stop/close/phase = latest; last 5 day columns):")
            print(v.where(v.notna(), "").to_string(index=False))
        print(f"wrote {sdst}  ({len(sheet)} entered stock(s), {len(after)} day column(s) after entry)")
    if a.detail:
        pd.DataFrame(details).to_csv(a.detail, index=False)
        print(f"wrote {a.detail}  ({len(details)} rows)")


if __name__ == "__main__":
    main()
