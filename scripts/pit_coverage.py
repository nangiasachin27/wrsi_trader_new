"""How much of the point-in-time Nifty 500 can the backtest actually trade?

For every snapshot in config/universe_history.json: members, how many map to a symbol, how many
have cached bars on that date, and which are missing. Missing members are left out of
point-in-time runs, so this tells you how far to trust those results. Uses the same mapping as
the backtest (trader.core.universe_history.UniverseHistory, incl. same-company ISIN aliases).

    python scripts\\pit_coverage.py
    python scripts\\pit_coverage.py --gap-fill early      # effective dates under the upper bound
    python scripts\\pit_coverage.py --csv out.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trader.core.config import load_settings  # noqa: E402
from trader.core.universe_history import UniverseHistory  # noqa: E402
from trader.data.historical import load_csv_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap-fill", default=None, help="none | early (default: system_config value)")
    ap.add_argument("--csv", help="write the per-snapshot table here")
    a = ap.parse_args()
    s = load_settings()
    uh = s.system.get("universe_history", {})
    path = ROOT / uh.get("path", "config/universe_history.json")
    pit = UniverseHistory(path, s.universe["instruments"], a.gap_fill or uh.get("gap_fill", "none"))
    raw = json.loads(path.read_text(encoding="utf-8"))
    snaps = sorted(raw["snapshots"], key=lambda x: x["date"])
    data = load_csv_dir(ROOT / s.system["paths"]["cache_dir"])

    rows, missing_all = [], {}
    for snap, eff, members in zip(snaps, pit.dates, pit.sets):
        d = pd.Timestamp(eff)
        unmapped = len(snap["isins"]) - len(members)
        nobar = []
        for sym in sorted(members):
            df = data.get(sym)
            if df is None or df.empty or df.index[0] > d + pd.Timedelta(days=10) or df.index[-1] < d:
                nobar.append(sym)
        for x in nobar:
            missing_all.setdefault(x, []).append(snap["date"])
        n = len(snap["isins"])
        ok = n - unmapped - len(nobar)
        rows.append({"snapshot": snap["date"], "effective": eff.isoformat(), "members": n, "tradable": ok,
                     "coverage_pct": round(100 * ok / n, 1) if n else 0.0,
                     "unmapped": unmapped, "no_bars": len(nobar)})

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(f"gap_fill {pit.gap_fill}; {len(pit.aliases)} old ISINs mapped to today's symbol (same company)")
    print(t.to_string(index=False))
    gaps = pd.to_datetime(t["snapshot"]).diff().dt.days.dropna()
    print(f"\nmean coverage {t['coverage_pct'].mean():.1f}%  worst {t['coverage_pct'].min():.1f}% "
          f"({t.loc[t['coverage_pct'].idxmin(), 'snapshot']});  longest gap between lists {int(gaps.max())} days")
    if missing_all:
        print(f"\n{len(missing_all)} members without usable bars on some snapshot (name: snapshots missed):")
        for k, v in sorted(missing_all.items(), key=lambda kv: -len(kv[1])):
            print(f"  {k}: {len(v)}  ({v[0]} .. {v[-1]})")
    if a.csv:
        t.to_csv(a.csv, index=False)
        print(f"\nsaved {a.csv}")


if __name__ == "__main__":
    main()
