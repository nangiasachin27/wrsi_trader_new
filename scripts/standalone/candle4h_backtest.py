"""Backtest of the 4h candle swing strategy (rules and settings: config/candle4h.json).

    python scripts/standalone/fetch_30m.py --start 2023-01-01 --end 2023-12-31          (once)
    python scripts/standalone/candle4h_backtest.py --start 2023-01-01 --end 2023-12-31
    python scripts/standalone/candle4h_backtest.py --start ... --end ... --set entry.trigger=high --label high

Two results are printed:
  ACCOUNT       one account, limited cash, strongest stocks first
  EVERY SIGNAL  the same rules with unlimited cash: is the setup itself any good?
Output: state/candle4h_<start>_<end>_<label>/ trades.csv, all_signals.csv, daily_equity.csv, summary.json

Fill rules (30-minute bars, when a bar allows two readings the worse one is used):
  - alert known when its 4h candle closes; the order works from the next 30-minute bar
  - buy at the trigger, or at the open if it opened above; stop at the stop price, or at the open below it
  - stop and target in one bar = stop; trigger and stop in one bar = bought and stopped out
  - a newer alert replaces the waiting order of the same stock; one position per stock
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trader.brokers.paper import compute_fees               # noqa: E402
from trader.core.universe_history import UniverseHistory    # noqa: E402

FIELDS = ["open", "high", "low", "close", "volume"]
SPLIT, OPEN, CLOSE = pd.Timedelta(hours=13, minutes=15), pd.Timedelta(hours=9, minutes=15), pd.Timedelta(hours=15, minutes=30)


# ---- data ------------------------------------------------------------------------------------
def load_30m(folder: Path, sym: str, start, end) -> pd.DataFrame:
    parts = [pd.read_csv(f, parse_dates=["ts"]) for f in sorted(folder.glob(f"{sym}_20??-??-??.csv.gz"))]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=FIELDS)
    d = pd.concat(parts).drop_duplicates("ts").set_index("ts").sort_index()
    tod = d.index - d.index.normalize()
    return d[(tod >= OPEN) & (tod < CLOSE)].loc[str(start):str(end)][FIELDS].astype(float)


def align_to_daily(m: pd.DataFrame, daily: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Put 30m prices on the daily file's split/bonus basis. Returns (bars, days rescaled)."""
    day = m.index.normalize()
    last = m["close"].groupby(day).last()
    ratio = (daily["close"].reindex(last.index) / last)
    ratio = ratio.where((ratio - 1).abs() > 0.05, 1.0).fillna(1.0)
    k = ratio.reindex(day).to_numpy()
    if (k != 1).any():
        m = m.copy()
        for c in FIELDS[:4]:
            m[c] = m[c].to_numpy() * k
        m["volume"] = m["volume"].to_numpy() / k
    return m, int((ratio != 1).sum())


def candles_4h(m: pd.DataFrame) -> pd.DataFrame:
    """One row per (day, slot): slot 0 = 09:15-13:15, slot 1 = 13:15-15:30."""
    day = m.index.normalize()
    slot = ((m.index - day) >= SPLIT).astype(int)
    g = m.groupby([day, slot])
    c = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "volume": g["volume"].sum()})
    c.index.names = ["day", "slot"]
    return c


def signals(c4: pd.DataFrame, daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """c4 + move %, alert flag and rank value. Daily values are taken from the PREVIOUS trading day."""
    a, s = cfg["alert"], cfg["selection"]
    c = c4.copy()
    c["move"] = (c["close"] / c["open"] - 1) * 100
    d = pd.DataFrame({f"sma{n}": daily["close"].rolling(n).mean() for n in s["sma_days"]})
    d["ret"] = (daily["close"] / daily["close"].shift(s["rank_days"]) - 1) * 100
    d = d.shift(1).reindex(c.index.get_level_values("day"))
    ok = (c["move"] > a["min_move_pct"]) & (c["move"] < a["max_move_pct"]) & (c["low"] < c["close"])
    c["raw"] = ok
    for n in s["sma_days"]:
        ok &= c["close"].to_numpy() > d[f"sma{n}"].to_numpy()
    if s["min_volume_x"]:
        avg = c.groupby(level="slot")["volume"].transform(lambda v: v.shift(1).rolling(s["volume_days"]).mean())
        c["vol_x"] = c["volume"] / avg
        ok &= c["vol_x"] >= s["min_volume_x"]
    c["rank"] = d["ret"].to_numpy()
    c["alert"] = ok & c["rank"].notna()
    return c


# ---- simulation ------------------------------------------------------------------------------
def simulate(bars: dict, sig: dict, member, cfg: dict, fees: dict, start, end, unlimited: bool = False):
    """bars: {sym: 30m frame}, sig: {sym: signals()}. Returns (trades, equity Series, counters)."""
    e, x, z, slip = cfg["entry"], cfg["exit"], cfg["size"], cfg["slippage_bps"] / 1e4
    syms = sorted(bars)
    idx = pd.DatetimeIndex(sorted(set().union(*[b.index for b in bars.values()])))
    idx = idx[(idx >= pd.Timestamp(start)) & (idx < pd.Timestamp(end) + pd.Timedelta(days=1))]
    O, H, L, C = (np.column_stack([bars[s][f].reindex(idx).to_numpy() for s in syms]) for f in FIELDS[:4])
    day = idx.normalize()
    slot = ((idx - day) >= SPLIT).astype(int)
    key = np.asarray(day.asi8) * 2 + slot
    slot_end = np.append(key[1:] != key[:-1], True)
    day_end = np.append(day[1:] != day[:-1], True)
    # 4h candles by (day, slot)
    look: dict = {}
    for j, s in enumerate(syms):
        for (d_, k_), r in zip(sig[s].index, sig[s][["low", "close", "high", "move", "alert", "rank"]].itertuples(index=False)):
            if r.move > min(x["trail_move_pct"], cfg["alert"]["min_move_pct"]):
                look.setdefault((d_, k_), []).append((j, r))
    cap = float(cfg["capital"])
    cash, pos, orders, trades, eq = (1e15 if unlimited else cap), {}, {}, [], []
    last = np.full(len(syms), np.nan)
    n = dict(alerts=0, entered=0, expired=0, stop_first=0, replaced=0, no_cash=0, adds=0, adds_no_cash=0,
             partials=0, same_bar_stop=0)
    equity = cap

    def buy(p, px, value, t):
        nonlocal cash
        px = px * (1 + slip)
        q = int(value / px)
        if q < 1 or q * px < z["min_notional"]:
            return False
        fee = compute_fees("BUY", q * px, fees)
        if q * px + fee > cash:
            return False
        cash -= q * px + fee
        p["qty"] += q
        p["cost"] += q * px + fee
        p["fees"] += fee
        return True

    def sell(p, px, q):
        nonlocal cash
        px = px * (1 - slip)
        fee = compute_fees("SELL", q * px, fees)
        cash += q * px - fee
        p["got"] += q * px - fee
        p["fees"] += fee
        p["qty"] -= q

    def close(j, px, t, why):
        p = pos.pop(j)
        sell(p, px, p["qty"])
        pnl = p["got"] - p["cost"]
        trades.append({"symbol": syms[j], "alert": p["alert"], "entry_time": p["t"], "entry": round(p["entry"], 2),
                       "first_stop": round(p["stop0"], 2), "risk_pct": round((1 - p["stop0"] / p["entry"]) * 100, 2),
                       "exit_time": t, "exit": round(px, 2), "last_stop": round(p["stop"], 2), "reason": why,
                       "adds": p["adds"], "partial": p["half"], "invested": round(p["cost"]), "fees": round(p["fees"], 1),
                       "pnl": round(pnl, 1), "pnl_pct": round(pnl / p["cost"] * 100, 3),
                       "R": round(pnl / p["risk"], 3), "max_R": round(p["mfe"], 2), "rank": round(p["rank"], 1)})

    for i, t in enumerate(idx):
        o, h, l, c = O[i], H[i], L[i], C[i]
        # 1. open positions
        for j in list(pos):
            if np.isnan(o[j]):
                continue
            p = pos[j]
            if o[j] <= p["stop"]:
                close(j, o[j], t, "opened below stop")
                continue
            if p["add_next"]:
                p["add_next"] = False
                if buy(p, o[j], z["add_pct"] / 100 * (cap if unlimited else equity), t):
                    p["adds"] += 1
                    n["adds"] += 1
                else:
                    n["adds_no_cash"] += 1
            if l[j] <= p["stop"]:
                close(j, p["stop"], t, "first stop" if p["stop"] == p["stop0"] else "trailed stop")
                continue
            p["mfe"] = max(p["mfe"], (h[j] - p["entry"]) / (p["entry"] - p["stop0"]))
            if not p["half"] and h[j] >= p["target"]:
                q = int(p["qty"] * x["partial_pct"] / 100)
                if q >= 1:
                    sell(p, max(o[j], p["target"]), q)
                    n["partials"] += 1
                p["half"] = True
        # 2. waiting orders, strongest first
        for j in sorted(orders, key=lambda k: -orders[k]["rank"]):
            if np.isnan(o[j]):
                continue
            q = orders[j]
            if o[j] <= q["stop"]:
                del orders[j]
                n["stop_first"] += 1
            elif h[j] > q["trigger"]:
                del orders[j]
                px = max(o[j], q["trigger"])
                p = dict(qty=0, cost=0.0, got=0.0, fees=0.0, entry=px, stop=q["stop"], stop0=q["stop"], t=t, adds=0,
                         half=False, add_next=False, mfe=0.0, rank=q["rank"], alert=q["t"],
                         target=px + x["partial_r"] * (px - q["stop"]))
                if not buy(p, px, z["first_pct"] / 100 * (cap if unlimited else equity), t):
                    n["no_cash"] += 1
                    continue
                p["risk"] = p["qty"] * (px - q["stop"])
                pos[j] = p
                n["entered"] += 1
                if l[j] <= q["stop"]:
                    n["same_bar_stop"] += 1
                    close(j, q["stop"], t, "first stop")
            elif l[j] <= q["stop"]:
                del orders[j]
                n["stop_first"] += 1
        last = np.where(np.isnan(c), last, c)
        # 3. a 4h candle has just closed
        if slot_end[i]:
            for j in list(orders):
                orders[j]["left"] -= 1
                if orders[j]["left"] <= 0:
                    del orders[j]
                    n["expired"] += 1
            for j, r in look.get((day[i], slot[i]), []):
                if j in pos:
                    p = pos[j]
                    if r.move > x["trail_move_pct"] and r.low > p["stop"]:
                        p["stop"] = r.low
                        p["add_next"] = p["adds"] < z["max_adds"]
                elif r.alert and member(syms[j], t.date()):
                    n["alerts"] += 1
                    n["replaced"] += j in orders
                    orders[j] = dict(trigger=r.close if e["trigger"] == "close" else r.high, stop=r.low,
                                     left=e["valid_candles"], rank=r.rank, t=t)
        if day_end[i]:
            mtm = sum(p["qty"] * last[j] for j, p in pos.items())
            equity = cash + mtm if not unlimited else cap
            eq.append((day[i], cash + mtm - (1e15 - cap if unlimited else 0), mtm, len(pos)))
    for j in list(pos):
        close(j, last[j], idx[-1], "open at the end")
    return pd.DataFrame(trades), pd.DataFrame(eq, columns=["date", "equity", "invested", "positions"]).set_index("date"), n


# ---- report ----------------------------------------------------------------------------------
def pf(x) -> float:
    lose = -x[x < 0].sum()
    return round(float(x[x > 0].sum() / lose), 2) if lose else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=date.fromisoformat, required=True)
    ap.add_argument("--end", type=date.fromisoformat, required=True)
    ap.add_argument("--set", action="append", default=[], help="section.key=value from config/candle4h.json")
    ap.add_argument("--label", default="base")
    ap.add_argument("--data-dir", default=str(ROOT / "data_cache"))
    a = ap.parse_args()
    cfg = json.loads((ROOT / "config" / "candle4h.json").read_text(encoding="utf-8"))
    for spec in a.set:
        path, _, val = spec.partition("=")
        node, keys = cfg, path.split(".")
        for k in keys[:-1]:
            node = node.get(k, {})
        if keys[-1] not in node:
            raise SystemExit(f"--set {spec}: no such setting in config/candle4h.json")
        try:
            node[keys[-1]] = json.loads(val)
        except json.JSONDecodeError:
            node[keys[-1]] = val
    if cfg["entry"]["trigger"] not in ("close", "high"):
        raise SystemExit("entry.trigger must be close or high")
    fees = json.loads((ROOT / "config" / "fee_config.json").read_text(encoding="utf-8"))
    inst = json.loads((ROOT / "config" / "universe.json").read_text(encoding="utf-8"))["instruments"]
    uni = UniverseHistory(ROOT / "config" / "universe_history.json", inst)
    want = sorted(set().union(*[uni.members(d.date()) for d in pd.date_range(a.start, a.end, freq="7D")]) | uni.members(a.end))
    cache = Path(a.data_dir)
    bars, sig, rescaled, missing, raw = {}, {}, 0, [], 0
    for s in want:
        f = cache / f"{s}.csv"
        m = load_30m(cache / "_30m", s, pd.Timestamp(a.start) - pd.Timedelta(days=45), a.end) if f.exists() else None
        if m is None or m.empty:
            missing.append(s)
            continue
        daily = pd.read_csv(f, parse_dates=["date"], index_col="date").sort_index()
        m, k = align_to_daily(m, daily)
        rescaled += k > 0
        bars[s], sig[s] = m, signals(candles_4h(m), daily, cfg)
        raw += int(sig[s]["raw"].loc[pd.Timestamp(a.start):].sum())
    if not bars:
        raise SystemExit("no 30-minute data in data_cache/_30m - run scripts/standalone/fetch_30m.py first")
    print(f"\n4H CANDLE STRATEGY {a.start} -> {a.end} [{a.label}]  buy above the alert {cfg['entry']['trigger']}")
    print(f"{len(bars)} of {len(want)} stocks have data; {rescaled} rescaled to the daily split basis"
          + (f"; WITHOUT DATA: {', '.join(missing[:12])}{' ...' if len(missing) > 12 else ''}" if missing else ""))
    if len(bars) < 0.9 * len(want):
        print("WARNING: more than 10% of the stocks are missing - finish the download before trusting this")

    tr, eq, n = simulate(bars, sig, uni.is_member, cfg, fees, a.start, a.end)
    al, _, n2 = simulate(bars, sig, uni.is_member, cfg, fees, a.start, a.end, unlimited=True)
    out = ROOT / "state" / f"candle4h_{a.start}_{a.end}_{a.label}"
    out.mkdir(parents=True, exist_ok=True)
    tr.to_csv(out / "trades.csv", index=False)
    al.to_csv(out / "all_signals.csv", index=False)
    eq.round(2).to_csv(out / "daily_equity.csv")
    days = len(eq)
    print(f"candles moving {cfg['alert']['min_move_pct']:g}-{cfg['alert']['max_move_pct']:g}%: {raw / days:.0f} a day; "
          f"after the trend and volume rules: {n2['alerts'] / days:.1f} a day")
    if tr.empty or al.empty:
        raise SystemExit("no trades")

    cap = cfg["capital"]
    ret = (eq["equity"].iloc[-1] / cap - 1) * 100
    curve = pd.concat([pd.Series([cap]), eq["equity"]])
    dd = ((curve / curve.cummax()) - 1).min() * 100
    b = cache / "NIFTY500.csv"
    bret = bdd = None
    if b.exists():
        q = pd.read_csv(b, parse_dates=["date"], index_col="date")["close"].sort_index()
        q = pd.concat([q[:pd.Timestamp(a.start) - pd.Timedelta(days=1)].tail(1), q[pd.Timestamp(a.start):pd.Timestamp(a.end)]])
        bret, bdd = (q.iloc[-1] / q.iloc[0] - 1) * 100, (q / q.cummax() - 1).min() * 100
    top5 = tr["pnl"].sum() - tr["pnl"].nlargest(5).sum()
    held = (pd.to_datetime(tr["exit_time"]).dt.normalize() - pd.to_datetime(tr["entry_time"]).dt.normalize()).dt.days
    print("\nACCOUNT")
    print(f"  final capital   Rs {eq['equity'].iloc[-1]:,.0f}  ({ret:+.1f}%), max drawdown {dd:.1f}%"
          + (f"   |  NIFTY500 {bret:+.1f}%, {bdd:.1f}%" if bret is not None else ""))
    print(f"  trades          {len(tr)}, winners {(tr.pnl > 0).mean() * 100:.0f}%, profit factor {pf(tr.pnl)}, "
          f"average {tr.R.mean():+.2f}R, median hold {held.median():.0f} days")
    print(f"  costs           Rs {tr.fees.sum():,.0f} in fees, plus {cfg['slippage_bps']} bps slippage a side")
    print(f"  reached {cfg['exit']['partial_r']:g}R      {n['partials']} trades sold half; {n['adds']} adds "
          f"({n['adds_no_cash']} adds and {n['no_cash']} entries skipped: no cash)")
    print(f"  profit without the 5 best trades: Rs {top5:,.0f}")
    print("  exits           " + ", ".join(f"{k} {v}" for k, v in tr.reason.value_counts().items()))
    print("\nEVERY SIGNAL (unlimited cash)")
    print(f"  trades {len(al)}, winners {(al.pnl > 0).mean() * 100:.0f}%, profit factor {pf(al.pnl)}, average "
          f"{al.R.mean():+.2f}R / {al.pnl_pct.mean():+.2f}% of the money used, first stop {al.risk_pct.median():.1f}% away (median)")
    print(f"  bought and stopped in the same 30 minutes: {n2['same_bar_stop']}; orders expired {n2['expired']}, "
          f"cancelled at the alert low {n2['stop_first']}, replaced by a newer alert {n2['replaced']}")
    checks = {"profit factor >= 1.1": pf(tr.pnl) >= 1.1, "100+ trades": len(tr) >= 100,
              "profit without the 5 best trades": top5 > 0}
    if bret is not None:
        checks["return above NIFTY500"], checks["drawdown smaller than NIFTY500"] = ret > bret, dd > bdd
    print("\nPASS MARK")
    for k, v in checks.items():
        print(f"  {'yes' if v else 'NO ':3}  {k}")
    print(f"  -> {'PASSED' if all(checks.values()) else 'NOT PASSED'}")
    (out / "summary.json").write_text(json.dumps({"settings": cfg, "return_pct": round(ret, 2), "max_dd_pct": round(dd, 2),
        "nifty500_pct": bret, "nifty500_dd_pct": bdd, "trades": len(tr), "pf": pf(tr.pnl), "avg_R": tr.R.mean(),
        "signal_trades": len(al), "signal_pf": pf(al.pnl), "signal_avg_R": al.R.mean(), "counts": n, "signal_counts": n2,
        "checks": {k: bool(v) for k, v in checks.items()}, "missing": missing}, indent=1, default=float), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
