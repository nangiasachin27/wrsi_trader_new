"""
Judge finished backtest runs against the pre-registered pass mark, per period.

    python scripts/pass_mark.py state/regression_2021-01-01_2026-11-30_pit_gfs state/...pit_agfs
    python scripts/pass_mark.py <run dirs> --min-trades 100 --min-pf 1.2

Each run dir must hold trade_log.csv (closed trades) and daily_equity.csv. Trades are assigned to a
period by ENTRY date. Default periods: 2021-01-01..2023-12-31 and 2024-01-01..2026-11-30.
PASS = in EVERY period: trades >= --min-trades and profit factor > --min-pf.
Exit reasons are grouped by their first words so you can see which exit is doing the work.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

PERIODS = [("2021-01-01", "2023-12-31"), ("2024-01-01", "2026-11-30")]


def pf(p: pd.Series) -> float:
    loss = -p[p < 0].sum()
    return float(p[p > 0].sum() / loss) if loss > 0 else float("inf") if (p > 0).any() else 0.0


def reason_group(r: str) -> str:
    r = str(r)
    for key, name in (("target 1", "target 1"), ("SMA", "SMA9 (after target 1)"),
                      ("trailing stop", "trailing stop"), ("below the stop", "initial stop"),
                      ("hard stop", "hard stop")):
        if key in r:
            return name
    return re.split(r"[:(]", r)[0][:30]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--min-trades", type=int, default=100)
    ap.add_argument("--min-pf", type=float, default=1.2)
    a = ap.parse_args()

    summary = []
    for run in a.runs:
        d = Path(run)
        tl_path = d / "trade_log.csv"
        if not tl_path.exists():
            print(f"\n{d.name}: no trade_log.csv - did the run finish?")
            continue
        tl = pd.read_csv(tl_path, parse_dates=["entry_date", "exit_date"])
        print(f"\n=== {d.name}  ({len(tl)} closed trades)")
        ok_all = True
        for s, e in PERIODS:
            t = tl[(tl["entry_date"] >= s) & (tl["entry_date"] <= e)]
            n = len(t)
            f = pf(t["pnl"]) if n else 0.0
            ok = n >= a.min_trades and f > a.min_pf
            ok_all &= ok
            win = (t["pnl"] > 0).mean() * 100 if n else 0.0
            print(f"  {s[:7]}..{e[:7]}  trades {n:4d}  PF {f:5.2f}  win {win:5.1f}%  "
                  f"net {t['pnl'].sum():>12,.0f}  avg hold {t['holding_days'].mean() if n else 0:5.1f}d  "
                  f"{'ok' if ok else 'FAIL'}"
                  + ("" if n >= a.min_trades else f" (trades < {a.min_trades})")
                  + ("" if f > a.min_pf else f" (PF <= {a.min_pf})"))
        if len(tl):
            g = tl.assign(exit=tl["exit_reason"].map(reason_group)).groupby("exit")["pnl"]
            ex = pd.DataFrame({"trades": g.size(), "net": g.sum().round(0),
                               "win%": g.apply(lambda p: round((p > 0).mean() * 100, 1)),
                               "median_hold": tl.assign(exit=tl["exit_reason"].map(reason_group))
                               .groupby("exit")["holding_days"].median()})
            print("  by exit:")
            print("    " + ex.sort_values("trades", ascending=False).to_string().replace("\n", "\n    "))
        eq_path = d / "daily_equity.csv"
        if eq_path.exists():
            eq = pd.read_csv(eq_path, parse_dates=[0], index_col=0)["equity"]
            dd = (eq / eq.cummax() - 1).min() * 100
            yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
            cagr = ((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) * 100
            print(f"  whole run: CAGR {cagr:.2f}%  maxDD {dd:.1f}%  MAR {cagr / abs(dd) if dd else 0:.2f}  "
                  f"final {eq.iloc[-1]:,.0f}")
        verdict = "PASS" if ok_all else "FAIL - retire (pre-registered, no variants)"
        print(f"  VERDICT: {verdict}")
        summary.append((d.name, verdict))
    if len(summary) > 1:
        print("\nSUMMARY")
        for name, v in summary:
            print(f"  {name:55s} {v}")


if __name__ == "__main__":
    main()