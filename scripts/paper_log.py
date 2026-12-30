"""Forward paper test of gfs, agfs and weekly_rsi_sma20 - runs by itself after every session.

    python scripts/paper_log.py                    # today, bars from Upstox (UPSTOX_ACCESS_TOKEN)
    python scripts/paper_log.py --source cache     # bars from data_cache (run fetch_history first)
    python scripts/paper_log.py --report           # only rebuild and print the summary

Two records, both in paper/ (committed by the screener workflow; state/ is never touched):

1. ACCOUNTS  paper/<strategy>/   one Rs 10L account per strategy, run by the normal engine exactly like a
             backtest: same entries, stops, exits, costs, position sizes and limits. gfs skips a bearish
             divergence on D or W, as in the reference run g2126_close.
2. SIGNALS   paper/signals.csv   every candidate of the screener, also gfs "3 SKIP" ones, written down on
             the signal day; paper/trades.csv follows each one through its own entry and exit rules.
             No money limit, a stock is not taken again while its earlier signal is still open.
             Pyramiding (weekly_rsi_sma20) is only in the account, not here.
paper/summary.md is the report.

The rules are FROZEN on the first run (paper/frozen.json: strategy, filter, risk and fee settings). Later
edits in config/ do not change this test; the summary says so when they differ. The stock list is always
the current one. A missed day is caught up on the next run (logged_on shows when it was written). A session
counts only when 90% of the stocks have its bar; otherwise nothing is saved and the script exits with 3.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta
from datetime import time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_candidates import track_one  # noqa: E402

from trader.backtest.runner import summarize, trade_log  # noqa: E402
from trader.brokers.paper import PaperBroker  # noqa: E402
from trader.core.calendar import TradingCalendar  # noqa: E402
from trader.core.config import ROOT, Settings, load_settings  # noqa: E402
from trader.data.base import DataProvider  # noqa: E402
from trader.engine.orchestrator import Engine  # noqa: E402
from trader.portfolio.state import StateStore  # noqa: E402
from trader.screener import run_scan  # noqa: E402
from trader.strategies.base import build_strategy  # noqa: E402

STRATEGIES = ["gfs", "agfs", "weekly_rsi_sma20"]
START = date(2026, 12, 31)          # first session of the test
INDEX = "NIFTY500"
MARK = {"trades": 100, "pf": 1.1}   # agreed 2026-12-30, before the first trade
FEES_PCT = 0.25                     # signals only: round-trip charges (slippage is already in the prices)
PRICE_KEYS = ("initial_stop", "target", "entry_px", "checkpoint", "breakeven", "alert_high", "alert_low",
              "swing_high", "trigger", "entry_avg_cost")
SIGNAL_COLS = ["signal_date", "logged_on", "strategy", "symbol", "size", "pick", "rank", "score", "age", "div_D", "div_W",
               "div_M", "signal_close", "entry_min", "stop", "risk_pct", "target", "target_type"]
FINAL = ("closed", "no entry", "not reproduced", "repeat")
log = logging.getLogger("paper")


class Bars(DataProvider):
    """Daily bars, each stock loaded once; the day's open is read from its bar (the session is over)."""

    def __init__(self, load):
        self._load, self._mem = load, {}

    def all(self, sym: str) -> pd.DataFrame:
        if sym not in self._mem:
            try:
                self._mem[sym] = self._load(sym)
            except Exception as e:  # noqa: BLE001 - remembered, so one bad stock is tried and logged once
                log.warning("%s: no bars (%s)", sym, e)
                self._mem[sym] = None
        if self._mem[sym] is None:
            raise KeyError(sym)
        return self._mem[sym]

    def get_daily(self, symbol: str, end: date) -> pd.DataFrame:
        return self.all(symbol).loc[: pd.Timestamp(end)]

    def get_open_quotes(self, symbols: list[str], on: date) -> dict[str, float]:
        out, ts = {}, pd.Timestamp(on)
        for s in symbols:
            try:
                df = self.all(s)
            except KeyError:
                continue
            if ts in df.index:
                out[s] = float(df.at[ts, "open"])
        return out


def cache_loader(folder: Path):
    def load(sym: str) -> pd.DataFrame:
        d = pd.read_csv(folder / f"{sym}.csv", parse_dates=["date"], index_col="date").sort_index()
        return d[["open", "high", "low", "close", "volume"]]
    return load


def live_loader(s: Settings, today: date):
    from trader.data.upstox import UpstoxProvider
    folder = ROOT / s.system["paths"]["cache_dir"]
    prov = UpstoxProvider(s.system["data"], s.system["timezone"], s.universe["instruments"], folder)
    prov.check_token()

    def load(sym: str) -> pd.DataFrame:
        d = prov.get_daily(sym, today)
        jump = (d["open"] / d["close"].shift() - 1).tail(10).abs().max() if len(d) > 1 else 0
        meta = folder / f"{sym}.meta.json"
        if jump > 0.2 and meta.exists() and json.loads(meta.read_text()).get("full") != today.isoformat():
            # split or bonus: the last days are adjusted, the older ones not yet -> load the full history again
            log.warning("%s: price jump of %.0f%%, full history loaded again", sym, jump * 100)
            meta.unlink()
            prov._fresh.discard((sym, today))
            d = prov.get_daily(sym, today)
        return d
    return load


# ---- frozen rules ------------------------------------------------------------------------------------
def rules_of(s: Settings) -> dict:
    return {"strategies": {n: s.strategies[n] for n in STRATEGIES}, "filters": s.filters, "risk": s.risk, "fees": s.fees,
            "execution": s.system["execution"], "ranking": s.system.get("ranking", {})}


def _plain(x):
    """The rules without comments, for comparing."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items() if not str(k).startswith("_")}
    return [_plain(v) for v in x] if isinstance(x, list) else x


def freeze(s: Settings, folder: Path) -> tuple[dict, list[str]]:
    """(frozen rules, names of the parts of config/ that differ from them now)."""
    f, now = folder / "frozen.json", rules_of(s)
    if not f.exists():
        try:
            head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            head = ""
        folder.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"frozen_on": date.today().isoformat(), "commit": head, **now}, indent=1), encoding="utf-8")
    z = json.loads(f.read_text(encoding="utf-8"))
    diff = [f"{part}/{k}" for part in ("strategies", "filters") for k in sorted(set(z[part]) | set(now[part]))
            if _plain(z[part].get(k)) != _plain(now[part].get(k))]
    return z, diff + [p for p in ("risk", "fees", "execution", "ranking") if _plain(z[p]) != _plain(now[p])]


def settings_for(s: Settings, z: dict, name: str, skip_bearish: bool) -> Settings:
    x = copy.deepcopy(s)
    x.strategies = {name: {**copy.deepcopy(z["strategies"][name]), "enabled": True}}
    x.filters, x.risk, x.fees = copy.deepcopy(z["filters"]), copy.deepcopy(z["risk"]), copy.deepcopy(z["fees"])
    x.system["execution"], x.system["ranking"] = copy.deepcopy(z["execution"]), copy.deepcopy(z["ranking"])
    x.system.setdefault("universe_history", {})["enabled"] = False
    x.filters["rsi_divergence"].setdefault("price", "close")
    x.filters["rsi_divergence"].update({"enabled": skip_bearish, "mode": "filter", "timeframes": ["D", "W"],
                                        "allow": ["bullish", "none"]})
    return x


# ---- sessions ----------------------------------------------------------------------------------------
def sessions_to_do(bars: Bars, symbols: list[str], last: date | None, asof: date, cal: TradingCalendar,
                   min_pct: float, start: date = START) -> tuple[list[date], str]:
    """Finished sessions after `last`, oldest first, and a reason if the newest one cannot be used yet."""
    n, count = 0, {}
    lo = pd.Timestamp(last + timedelta(days=1) if last else start)
    for sym in symbols:
        try:
            d = bars.all(sym)
        except KeyError:
            continue
        n += 1
        for t in d.loc[lo: pd.Timestamp(asof)].index:
            count[t.date()] = count.get(t.date(), 0) + 1
    if n < 0.9 * len(symbols):
        return [], f"only {n} of {len(symbols)} stocks have any bars"
    good = sorted(d for d, k in count.items() if 100 * k / n >= min_pct)
    out, d = [], lo.date()
    while d <= asof:
        if d in good:
            out.append(d)
        elif cal.is_trading_day(d) and (count.get(d, 0) >= 0.5 * n or not any(g > d for g in good)):
            return out, f"only {count.get(d, 0)} of {n} stocks have a bar for {d}"   # wait for it
        d += timedelta(days=1)                    # no bars but later ones exist: an unlisted holiday
    return out, ""


def adjust_for_splits(store: StateStore, bars: Bars, last: date | None, d: date) -> None:
    """Upstox rewrites old prices after a split or bonus: move open positions to the new price level. Also
    moves orders due on a day that turned out to be a holiday to d."""
    if last is None or not store.pf_path.exists():
        return
    pf, orders = store.load_portfolio(0.0), store.load_pending()

    def factor(sym: str, old: float) -> float:
        try:
            now = float(bars.get_daily(sym, last)["close"].iloc[-1])
        except (KeyError, IndexError):
            return 1.0
        return now / old if old and abs(now / old - 1) > 0.02 else 1.0

    for p in pf.positions.values():
        f = factor(p.symbol, p.last_price)
        if f != 1.0:
            for lot in p.lots:
                cost, lot.price = lot.qty * lot.price, lot.price * f
                lot.qty = max(1, round(cost / lot.price))
            p.stop, p.last_price = (p.stop or 0) * f, p.last_price * f
            p.meta = {k: v * f if k in PRICE_KEYS and isinstance(v, (int, float)) else v for k, v in p.meta.items()}
            store.journal(date=d, symbol=p.symbol, event="PRICE_ADJUSTED", factor=round(f, 4))
    for o in orders:
        f = factor(o.symbol, o.ref_price) if o.ref_price and o.action in ("ENTRY", "ADD") else 1.0
        if f != 1.0:
            o.stop, o.ref_price = (o.stop or 0) * f, o.ref_price * f
        if o.exec_date < d.isoformat():
            o.exec_date = d.isoformat()
    store.save_portfolio(pf)
    store.save_pending(orders)


def run_accounts(s: Settings, z: dict, bars: Bars, cal: TradingCalendar, folder: Path, last: date | None, d: date) -> None:
    for name in STRATEGIES:
        x = settings_for(s, z, name, skip_bearish=name == "gfs")
        store = StateStore(folder / name)
        adjust_for_splits(store, bars, last, d)
        eng = Engine(x, bars, PaperBroker(x.fees, x.system["execution"]["slippage_bps"]), store, cal)
        eng.run_open(d)
        eng.run_eod(d)


def log_signals(s: Settings, z: dict, bars: Bars, cal: TradingCalendar, folder: Path, d: date, today: date,
                sizes: dict[str, str]) -> int:
    rows = []
    for name in STRATEGIES:
        x = settings_for(s, z, name, skip_bearish=False)
        cands, _ = run_scan(x, bars, cal, d)
        for r in cands.to_dict("records"):
            rows.append({**{c: r.get(c) for c in SIGNAL_COLS}, "signal_date": d.isoformat(), "logged_on": today.isoformat(),
                         "size": sizes.get(r["symbol"], "large" if sizes else "")})
    f = folder / "signals.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=SIGNAL_COLS)
    new = pd.DataFrame(rows, columns=SIGNAL_COLS)
    (new if old.empty else pd.concat([old, new]) if len(new) else old).to_csv(f, index=False)
    return len(rows)


# ---- following the signals ---------------------------------------------------------------------------
def follow(s: Settings, z: dict, bars: Bars, folder: Path, last: date) -> pd.DataFrame:
    """paper/trades.csv: one row per signal with its result so far. Finished rows are never recomputed."""
    f = folder / "signals.csv"
    if not f.exists():
        return pd.DataFrame()
    sig = pd.read_csv(f)
    out_f, key = folder / "trades.csv", ["signal_date", "strategy", "symbol"]
    done = {}
    if out_f.exists() and out_f.stat().st_size > 5:
        old = pd.read_csv(out_f)
        done = {tuple(r[k] for k in key): r for r in old.to_dict("records") if str(r["status"]).startswith(FINAL)}
    strats = {n: build_strategy(n, copy.deepcopy(z["strategies"][n])) for n in STRATEGIES}
    slip = float(z["execution"].get("slippage_bps", 0)) / 1e4
    risk = float(z["risk"]["capital"]["base_capital"]) * float(z["risk"]["per_trade"]["risk_pct_of_base"]) / 100
    rows, busy = [], {}                                   # busy: (strategy, stock) -> date it is free again
    for r in sig.sort_values(key).to_dict("records"):
        k, who = tuple(r[x] for x in key), (r["strategy"], r["symbol"])
        res = done.get(k)
        if res is None:
            if r["signal_date"] < busy.get(who, ""):
                res = {"status": "repeat (earlier signal still open)"}
            else:
                try:
                    df = bars.get_daily(r["symbol"], last)
                    res, _ = track_one(dict(r), df, strats[r["strategy"]], slip, False, risk, last)
                    idx = bars.get_daily(INDEX, last)["close"]
                    if res.get("entry_date"):
                        a = idx.loc[: pd.Timestamp(res["entry_date"]) - pd.Timedelta(days=1)]
                        b = idx.loc[: pd.Timestamp(res.get("exit_date") or last)]
                        res["index_pct"] = round((b.iloc[-1] / a.iloc[-1] - 1) * 100, 2)
                        gap = (df["open"] / df["close"].shift() - 1).loc[pd.Timestamp(res["entry_date"]):].iloc[1:]
                        res["note"] = "CHECK: price jump, split or demerger?" if len(gap) and gap.abs().max() > 0.2 else ""
                except Exception as e:  # noqa: BLE001 - one stock must not stop the log
                    res = {"status": f"error: {e}"}
            res = {**r, **{c: res.get(c) for c in ("status", "entry_date", "entry", "exit_date", "exit", "exit_reason", "days",
                                                  "ret_pct", "R", "last_stop", "index_pct", "note")}}
        st = str(res["status"])
        if not st.startswith(("no entry", "repeat", "not reproduced", "error")):
            free = res.get("exit_date")
            busy[who] = str(free)[:10] if st == "closed" else "9999"
        rows.append(res)
    t = pd.DataFrame(rows)
    t.to_csv(out_f, index=False)
    return t


# ---- report ------------------------------------------------------------------------------------------
def _pf(x: pd.Series) -> float | None:
    return round(x[x > 0].sum() / -x[x < 0].sum(), 2) if (x < 0).any() else None


def _n(v, fmt="{:.2f}") -> str:
    return "-" if v is None or pd.isna(v) else fmt.format(v)


def report(folder: Path, trades: pd.DataFrame, index_close: pd.Series | None, base: float, diff: list[str]) -> str:
    o = ["# Paper test: gfs, agfs, weekly_rsi_sma20", ""]
    st = json.loads((folder / "progress.json").read_text()) if (folder / "progress.json").exists() else {}
    if not st:
        return "\n".join(o + [f"Not started. The first session is {START}."])
    last = st["last_session"]
    o += [f"{st['first_session']} to {last}. Rs {base / 1e5:g}L per strategy, separate accounts. Rules frozen on {st['frozen_on']}.", "",
          "## Accounts", "",
          f"| Strategy | Value | Return | {INDEX} | Worst fall | Closed trades | Profit factor | Winners | Open | Verdict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    ix = None
    if index_close is not None and len(index_close):
        a, b = index_close.loc[: pd.Timestamp(st["first_session"]) - pd.Timedelta(days=1)], index_close.loc[: pd.Timestamp(last)]
        ix = (b.iloc[-1] / a.iloc[-1] - 1) * 100 if len(a) and len(b) else None
    held = []
    for name in STRATEGIES:
        store = StateStore(folder / name)
        eq, pf = store.equity_frame(), store.load_portfolio(base)
        m = summarize(eq, pf.trades, base)
        q = pd.concat([pd.Series([base]), eq["equity"]])
        ret, n = (eq["equity"].iloc[-1] / base - 1) * 100, m["closed_trades"]
        if n < MARK["trades"]:
            v = f"wait, {n} of {MARK['trades']} trades"
        else:
            ok = (m["profit_factor"] or 0) >= MARK["pf"] and ix is not None and ret > ix
            v = "PASS" if ok else "FAIL"
        o.append(f"| {name} | {eq['equity'].iloc[-1] / 1e5:.2f}L | {ret:+.1f}% | {_n(ix, '{:+.1f}%')} | {(q / q.cummax() - 1).min() * 100:.1f}% "
                 f"| {n} | {_n(m['profit_factor'])} | {_n(m['win_rate_pct'], '{:.0f}%')} | {len(pf.positions)} | {v} |")
        trade_log(pf.trades).to_csv(folder / name / "trade_log.csv", index=False)
        held += [[name, p.symbol, p.opened, f"{p.avg_cost:.2f}", f"{p.last_price:.2f}",
                  f"{(p.last_price / p.avg_cost - 1) * 100:+.1f}%", f"{p.stop:.2f}"] for p in pf.positions.values()]
    o += ["", f"Pass = at least {MARK['trades']} closed trades, profit factor {MARK['pf']} or more, and a return above {INDEX}. "
          "Do not judge before that.", "",
          "## Every signal, taken with equal money", "",
          "| Group | Signals entered | Closed | Average after charges | Better than index by | Profit factor | Winners | Still open |",
          "|---|---|---|---|---|---|---|---|"]
    if len(trades):
        t = trades.copy()
        for c in ("ret_pct", "index_pct"):
            t[c] = pd.to_numeric(t[c], errors="coerce")
        t["net"], stat = t["ret_pct"] - FEES_PCT, t["status"].astype(str)
        entered = t["entry_date"].notna() & ~stat.str.startswith("no entry")
        bear = (t["div_D"] == "Bearish") | (t["div_W"] == "Bearish")
        gf, ag = t["strategy"] == "gfs", t["strategy"] == "agfs"
        young = pd.to_numeric(t["age"].astype(str).str.rstrip("+"), errors="coerce") < 3
        for label, mask in [("gfs, 2 OK", gf & ~bear), ("gfs, 3 SKIP (bearish)", gf & bear), ("agfs, all", ag),
                            ("agfs, 1 PREFER", ag & (t["pick"] == "1 PREFER")), ("agfs, support age 1-2", ag & young),
                            ("agfs, support age 3+", ag & ~young), ("weekly_rsi_sma20", t["strategy"] == "weekly_rsi_sma20"),
                            *[(f"gfs 2 OK, {z} cap", gf & ~bear & (t["size"] == z)) for z in ("large", "mid", "small")]]:
            e = t[mask & entered]
            c = e[e["status"] == "closed"]
            o.append(f"| {label} | {len(e)} | {len(c)} | {_n(c['net'].mean(), '{:+.2f}%')} | "
                     f"{_n((c['net'] - c['index_pct']).mean(), '{:+.2f}%')} | {_n(_pf(c['net']))} | "
                     f"{_n((c['net'] > 0).mean() * 100 if len(c) else None, '{:.0f}%')} | {len(e) - len(c)} |")
        odd = t[t["note"].fillna("").astype(str).str.startswith("CHECK") | stat.str.startswith(("error", "not reproduced", "no data"))]
        if len(odd):
            o += ["", "**Look at these by hand:** " + "; ".join(
                f"{r.symbol} {r.strategy} {r.signal_date} ({r.note if str(r.note).startswith('CHECK') else r.status})" for r in odd.itertuples())]
    o += ["", f"Charges of {FEES_PCT}% a trade are taken off. A repeat signal is not taken while the first one is open. "
          "Sizes are the NSE lists of October 2026."]
    if held:
        o += ["", "## Open positions in the accounts", "", "| Strategy | Stock | Bought | Price | Now | Change | Stop |",
              "|---|---|---|---|---|---|---|"] + ["| " + " | ".join(h) + " |" for h in held]
    if diff:
        o += ["", f"Note: config/ now differs from the frozen rules in {', '.join(diff)}. This test keeps the frozen rules."]
    return "\n".join(o)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["live", "cache"], default="live")
    ap.add_argument("--data-dir", help="cache: folder with the price files (default data_cache)")
    ap.add_argument("--dir", default=str(ROOT / "paper"), help="where the records are kept")
    ap.add_argument("--start", default=START.isoformat(), help="first session, only used by the first run")
    ap.add_argument("--asof", help="last session to use, YYYY-MM-DD (default: the latest finished one)")
    ap.add_argument("--report", action="store_true", help="print paper/summary.md, change nothing")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
    log.setLevel(logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(a.dir)
    if a.report:
        f = folder / "summary.md"
        print(f.read_text(encoding="utf-8") if f.exists() else "no summary yet")
        return 0

    s = load_settings()
    now = datetime.now(ZoneInfo(s.system["timezone"]))
    asof = date.fromisoformat(a.asof) if a.asof else now.date() - timedelta(days=0 if now.time() >= clock(15, 45) else 1)
    start = date.fromisoformat(a.start)
    if asof < start:
        print(f"Paper test starts with the session of {start}; nothing to do yet.")
        return 0
    cal = TradingCalendar({date.fromisoformat(h) for h in s.holidays})
    bars = Bars(live_loader(s, now.date()) if a.source == "live"
                else cache_loader(Path(a.data_dir) if a.data_dir else ROOT / s.system["paths"]["cache_dir"]))
    sf = ROOT / "config" / "size_groups.json"
    sizes = {x: g for g, xs in json.loads(sf.read_text(encoding="utf-8"))["groups"].items() for x in xs} if sf.exists() else {}

    prog = folder / "progress.json"
    st = json.loads(prog.read_text()) if prog.exists() else {}
    last = date.fromisoformat(st["last_session"]) if st else None
    todo, wait = sessions_to_do(bars, list(s.universe["lists"]["default"]), last, asof, cal,
                                float(s.system["data"].get("min_fresh_pct", 90)), start)
    if todo and pd.Timestamp(todo[-1]) not in bars.all(INDEX).index:
        todo, wait = [d for d in todo if pd.Timestamp(d) in bars.all(INDEX).index], f"no {INDEX} bar for {todo[-1]}"

    diff: list[str] = []
    if todo or st:
        z, diff = freeze(s, folder)
    base = float(s.risk["capital"]["base_capital"]) if not (todo or st) else float(z["risk"]["capital"]["base_capital"])
    for d in todo:
        with tempfile.TemporaryDirectory(prefix="paper_") as tmp:       # a session is saved completely or not at all
            work = Path(tmp) / "paper"
            shutil.copytree(folder, work)
            run_accounts(s, z, bars, cal, work, last, d)
            n = log_signals(s, z, bars, cal, work, d, now.date(), sizes)
            st = {"first_session": st.get("first_session", d.isoformat()), "last_session": d.isoformat(), "frozen_on": z["frozen_on"]}
            (work / "progress.json").write_text(json.dumps(st))
            shutil.copytree(work, folder, dirs_exist_ok=True)
        last = d
        print(f"{d}: saved, {n} signal(s)", file=sys.stderr)
    trades = follow(s, z, bars, folder, last) if last else pd.DataFrame()
    idx = bars.all(INDEX)["close"] if last else None
    text = report(folder, trades, idx, base, diff)
    if last:
        (folder / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    if wait:
        print(f"\nNOT UP TO DATE: {wait}. It will be caught up on the next run.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
