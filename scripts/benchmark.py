"""Buy-and-hold benchmark over the same windows the sweep reports (no fees, price index only -
dividends are excluded, so the real buy-and-hold return is ~1-1.5%/yr higher).

    python scripts\\benchmark.py                      # NIFTY500
    python scripts\\benchmark.py NIFTY50 GOLDBEES
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = [("full", "2021-01-01", "2026-11-13"), ("2021-01..2023-12", "2021-01-01", "2023-12-31"),
           ("2024-07..2026-11", "2024-07-01", "2026-11-13")]


def stats(c: pd.Series) -> tuple[float, float, float]:
    yrs = (c.index[-1] - c.index[0]).days / 365.25
    cagr = ((c.iloc[-1] / c.iloc[0]) ** (1 / yrs) - 1) * 100
    dd = ((c / c.cummax()) - 1).min() * 100
    return cagr, dd, cagr / abs(dd) if dd else float("nan")


for sym in sys.argv[1:] or ["NIFTY500"]:
    p = ROOT / "data_cache" / f"{sym}.csv"
    if not p.exists():
        print(f"{sym}: {p} not found")
        continue
    df = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
    print(f"\n{sym} buy-and-hold (₹10L start)")
    print(f"  {'window':<18}{'CAGR %':>8}{'maxDD %':>9}{'MAR':>7}{'final ₹L':>10}")
    for name, a, b in WINDOWS:
        c = df.loc[a:b, "close"]
        if len(c) < 20:
            continue
        cagr, dd, mar = stats(c)
        print(f"  {name:<18}{cagr:>8.2f}{dd:>9.2f}{mar:>7.2f}{10 * c.iloc[-1] / c.iloc[0]:>10.2f}")