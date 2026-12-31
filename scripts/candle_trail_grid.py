"""Overnight test of the early trailing stop (exit.candle_trail) for gfs and agfs, several candle sizes, in a
good and a bad year. Every run is a normal backtest (scripts/regression_check.py); config/ is not changed.

    python scripts/candle_trail_grid.py                  # everything, 4 runs at a time
    python scripts/candle_trail_grid.py --jobs 2         # slower PC or little memory
    python scripts/candle_trail_grid.py --report         # table of what is finished so far

Safe to stop (Ctrl+C) and start again: finished runs are kept, only missing ones are done. Results:
state/candle_grid/summary.csv, and candle_grid.zip in the project folder.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "state" / "candle_grid"
STRATEGIES = ["gfs", "agfs"]
YEARS = [2023, 2025]                         # good, bad
# (big candle %, very big candle %); None = level not used. big -> low of the candle, very big -> middle
GRID = [None, (1.5, 3), (3, None), (3, 5), (2, None), (2, 5), (5, None), (5, 8), (3, 8), (1.5, None), (1.5, 5), (2, 8), (1.5, 8)]
OTHERS = ["breakout_trend", "new_high_momentum", "pullback_ma", "sr_reversal", "weekly_rsi_sma20", "gfs", "agfs", "gfs_cip"]


def tag(g) -> str:
    return "current" if g is None else f"big{g[0]:g}_very{'off' if g[1] is None else format(g[1], 'g')}"


def folder(strategy: str, year: int, g) -> Path:
    return ROOT / "state" / f"regression_{year}-01-01_{year}-12-31_ct_{strategy}_{tag(g)}"


def command(strategy: str, year: int, g) -> list[str]:
    known = {p.stem for p in (ROOT / "config" / "strategies").glob("*.json")}
    sets = [f"{n}.enabled={'true' if n == strategy else 'false'}" for n in OTHERS if n in known]
    sets += ["system.universe_history.enabled=true", "delta_flow.enabled=false", f"{strategy}.entry.max_ret20_pct=null",
             f"rsi_divergence.enabled={'true' if strategy == 'gfs' else 'false'}", "rsi_divergence.price=close",
             f"{strategy}.exit.candle_trail.enabled={'false' if g is None else 'true'}"]
    if g is not None:
        sets += [f"{strategy}.exit.candle_trail.{k}={v}" for k, v in
                 (("start", "entry"), ("big_pct", f"{g[0]:g}"), ("big_stop", "low"),
                  ("very_big_pct", "null" if g[1] is None else f"{g[1]:g}"), ("very_big_stop", "mid"))]
    cmd = [sys.executable, str(ROOT / "scripts" / "regression_check.py"), "--as-is", "--start", f"{year}-01-01",
           "--end", f"{year}-12-31", "--label", f"ct_{strategy}_{tag(g)}", "--no-plot"]
    for x in sets:
        cmd += ["--set", x]
    return cmd


def pf(x: pd.Series) -> float | None:
    return round(x[x > 0].sum() / -x[x < 0].sum(), 2) if (x < 0).any() else None


def row(strategy: str, year: int, g) -> dict | None:
    f = folder(strategy, year, g)
    if not (f / "done").exists():
        return None
    q = pd.read_csv(f / "daily_equity.csv")["equity"]
    try:
        t = pd.read_csv(f / "trade_log.csv")
    except pd.errors.EmptyDataError:
        t = pd.DataFrame(columns=["pnl", "pnl_pct", "holding_days"])
    base = 1_000_000.0
    q0 = pd.concat([pd.Series([base]), q], ignore_index=True)
    return {"strategy": strategy, "year": year, "setting": tag(g), "return_pct": round((q.iloc[-1] / base - 1) * 100, 1),
            "worst_fall_pct": round((q0 / q0.cummax() - 1).min() * 100, 1), "trades": len(t), "pf": pf(t["pnl"]),
            "win_pct": round((t["pnl"] > 0).mean() * 100) if len(t) else None, "avg_trade_pct": round(t["pnl_pct"].mean(), 2),
            "avg_win_pct": round(t.loc[t["pnl"] > 0, "pnl_pct"].mean(), 2),
            "avg_loss_pct": round(t.loc[t["pnl"] <= 0, "pnl_pct"].mean(), 2), "days_held": round(t["holding_days"].mean(), 1)}


def report() -> pd.DataFrame:
    r = pd.DataFrame([x for s in STRATEGIES for y in YEARS for g in GRID if (x := row(s, y, g))])
    if r.empty:
        print("nothing finished yet")
        return r
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "summary.csv", index=False)
    for s in STRATEGIES:
        x = r[r["strategy"] == s]
        if x.empty:
            continue
        p = x.pivot(index="setting", columns="year", values=["return_pct", "worst_fall_pct", "avg_trade_pct", "pf", "trades"])
        print(f"\n{s}  (big -> low of the candle, very -> middle; 'current' = today's rule)")
        print(p.reindex([tag(g) for g in GRID if tag(g) in p.index]).to_string())
    return r


def keep_awake(on: bool) -> None:
    if os.name == "nt":                      # Windows only: no sleep while the runs are going (screen may turn off)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4, help="runs at the same time (default 4)")
    ap.add_argument("--report", action="store_true", help="only show the finished runs")
    a = ap.parse_args()
    if a.report:
        report()
        return 0
    if not (ROOT / "config" / "universe_history.json").exists():
        print("config/universe_history.json is missing: the runs need the index history")
        return 1
    # one setting for both strategies and years before the next one, so a stopped night is still usable
    todo = [(s, y, g) for g in GRID for s in STRATEGIES for y in YEARS if not (folder(s, y, g) / "done").exists()]
    total, t0, n, failed, lock = len(todo), time.time(), [0], [], threading.Lock()
    print(f"{total} runs to do, {a.jobs} at a time. Started {time.strftime('%H:%M')}.", flush=True)
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def one(job) -> None:
        s, y, g = job
        name = f"{s} {y} {tag(g)}"
        with (logs / f"{s}_{y}_{tag(g)}.txt").open("w", encoding="utf-8") as fh:
            rc = subprocess.run(command(s, y, g), cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        ok = rc == 0 and (folder(s, y, g) / "daily_equity.csv").exists()
        if ok:
            (folder(s, y, g) / "done").write_text("ok")
        with lock:
            n[0] += 1
            if not ok:
                failed.append(name)
            left = (time.time() - t0) / n[0] * (total - n[0]) / 60
            print(f"{time.strftime('%H:%M')}  {n[0]}/{total}  {name}: {'done' if ok else 'FAILED, see ' + str(logs)}"
                  f"  (about {left:.0f} min left)", flush=True)

    keep_awake(True)
    pool = ThreadPoolExecutor(max(1, a.jobs))
    try:
        list(pool.map(one, todo))
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        print("stopped; run the same command again to continue")
        return 130
    finally:
        keep_awake(False)
    report()
    z = ROOT / "candle_grid.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as fh:
        for f in [OUT / "summary.csv", *sorted(logs.glob("*.txt"))]:
            if f.exists():
                fh.write(f, f.name if f.suffix == ".csv" else f"logs/{f.name}")
        for s in STRATEGIES:
            for y in YEARS:
                for g in GRID:
                    for f in ("trade_log.csv", "daily_equity.csv"):
                        p = folder(s, y, g) / f
                        if p.exists():
                            fh.write(p, f"{s}_{y}_{tag(g)}/{f}")
    print(f"\nsaved {z}")
    if failed:
        print(f"{len(failed)} FAILED: {', '.join(failed)}. Run the same command again to retry them.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
