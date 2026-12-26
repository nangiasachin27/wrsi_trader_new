"""
List the stocks in a universe list that have JUST done an RSI range shift (PriceAction.rsi_shift),
from the cached daily CSVs. Read-only: nothing in state/ is touched.

    python scripts/rsi_shift_scan.py                                  # bullish + strong bullish, daily
    python scripts/rsi_shift_scan.py --timeframe weekly
    python scripts/rsi_shift_scan.py --date 2026-12-04 --timeframe weekly
    python scripts/rsi_shift_scan.py --kinds all --csv test/rsi_shifts.csv
    python scripts/rsi_shift_scan.py --tol-bull 2 --tol-strong 3       # zones 38-40 and 57-60
    python scripts/rsi_shift_scan.py --symbols RELIANCE,TCS --recent 0

--date     cut the data at this date (default: latest cached bar); weekly uses completed weeks only
           unless --include-partial
--recent   the turn after the retest must be within this many bars (0 = any time since the cross)
Run scripts/fetch_history.py first if the cache is stale.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trader.core.calendar import TradingCalendar
from trader.core.config import ROOT, load_settings
from trader.core.price_action import RSI_SHIFTS, PriceAction
from trader.data.historical import load_csv_dir

BULL = ["bullish_range_shift", "strong_bullish"]
BEAR = ["bearish_range_shift", "strong_bearish"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeframe", choices=["daily", "weekly"], default="daily")
    ap.add_argument("--kinds", default="bullish", help="bullish | bearish | all | comma list of kinds")
    ap.add_argument("--list", default="nifty500", help="universe list in config/universe.json")
    ap.add_argument("--symbols", help="comma list instead of --list")
    ap.add_argument("--date", help="YYYY-MM-DD (default: latest cached bar)")
    ap.add_argument("--data-dir", help="CSV dir (default: system cache_dir)")
    ap.add_argument("--tolerance", type=float, default=1.0, help="zone through the level, all kinds")
    ap.add_argument("--tol-bull", type=float, help="tolerance for bullish_range_shift / bearish_range_shift")
    ap.add_argument("--tol-strong", type=float, help="tolerance for strong_bullish / strong_bearish")
    ap.add_argument("--band", type=float, default=3.0)
    ap.add_argument("--min-beyond", type=int, default=2)
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--recent", type=int, default=5)
    ap.add_argument("--include-partial", action="store_true")
    ap.add_argument("--csv", help="also write the hits to this CSV")
    a = ap.parse_args()

    kinds = {"bullish": BULL, "bearish": BEAR, "all": list(RSI_SHIFTS)}.get(a.kinds) or \
        [k.strip() for k in a.kinds.split(",")]
    bad = [k for k in kinds if k not in RSI_SHIFTS]
    if bad:
        raise SystemExit(f"unknown kind(s) {bad}; choose from {sorted(RSI_SHIFTS)}")
    tol = {k: a.tolerance for k in RSI_SHIFTS}
    for k in ("bullish_range_shift", "bearish_range_shift"):
        if a.tol_bull is not None:
            tol[k] = a.tol_bull
    for k in ("strong_bullish", "strong_bearish"):
        if a.tol_strong is not None:
            tol[k] = a.tol_strong

    s = load_settings()
    data = load_csv_dir(a.data_dir or ROOT / s.system["paths"]["cache_dir"])
    syms = [x.strip().upper() for x in a.symbols.split(",")] if a.symbols else s.universe["lists"][a.list]
    missing = [x for x in syms if x not in data]
    syms = [x for x in syms if x in data]
    if not syms:
        raise SystemExit("no cached data for any requested symbol - run scripts/fetch_history.py")
    asof = pd.Timestamp(a.date) if a.date else max(data[x].index[-1] for x in syms)
    later = [x for x in syms if not len(data[x].loc[:asof])]        # listed after --date
    syms = [x for x in syms if x not in later]
    if not syms:
        raise SystemExit(f"no cached bars on or before {asof.date()}")
    stale = [x for x in syms if data[x].loc[:asof].index[-1] < asof]
    cal = TradingCalendar({date.fromisoformat(h) for h in s.holidays})

    rows = []
    for sym in syms:
        df = data[sym].loc[:asof]
        if len(df) < 120:
            continue
        for k in kinds:
            ev = PriceAction.rsi_shift(df, k, a.timeframe, min_beyond=a.min_beyond, band=a.band,
                                       tolerance=tol[k], max_age=a.max_age, recent=a.recent,
                                       include_partial=a.include_partial, calendar=cal)
            if ev:
                rows.append({"symbol": sym, "kind": k, "level": int(ev.level), "rsi_now": ev.rsi,
                             "cross": ev.cross_date, "retest": ev.retest_date, "retest_rsi": ev.retest_rsi,
                             "turned": ev.turned_date, "close": round(float(df["close"].loc[:ev.bar_date].iloc[-1]), 2),
                             "bar": ev.bar_date})

    print(f"RSI shift scan  as of {asof.date()}  timeframe={a.timeframe}  kinds={','.join(kinds)}")
    print(f"  {len(syms)} symbols scanned ({len(missing)} without cached data, {len(stale)} with no bar on "
          f"{asof.date()}, {len(later)} not listed yet)  tolerance={ {k: tol[k] for k in kinds} }  band={a.band}  recent={a.recent}")
    if stale and len(stale) > len(syms) / 2:
        print(f"  WARNING: most symbols have no {asof.date()} bar - cache looks stale "
              f"(run scripts/fetch_history.py)")
    if not rows:
        print("\nno stock has just done these shifts")
        return
    out = pd.DataFrame(rows).sort_values(["kind", "turned", "rsi_now"], ascending=[True, False, False])
    for k in kinds:
        part = out[out["kind"] == k].drop(columns="kind")
        print(f"\n{k}  ({len(part)})")
        if len(part):
            print(part.to_string(index=False))
    both = out.groupby("symbol")["kind"].nunique()
    both = sorted(both[both > 1].index)
    if both:
        print(f"\nin more than one list: {', '.join(both)}")
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.csv, index=False)
        print(f"\nwrote {len(out)} rows -> {a.csv}")


if __name__ == "__main__":
    main()