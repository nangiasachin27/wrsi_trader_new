"""Download 30-minute candles from Upstox for the 4h candle backtest.

    $env:UPSTOX_ACCESS_TOKEN = "..."
    python scripts/standalone/fetch_30m.py --start 2023-01-01 --end 2023-12-31

Stocks: every Nifty 500 member during the period (config/universe_history.json). 45 extra days are
fetched before --start for the volume average. Saved per stock and quarter in data_cache/_30m; pieces
already there are skipped, so an interrupted download can simply be started again.
Upstox allows 2,000 requests per 30 minutes: --rate 1.05 requests a second stays under that.
Minute data exists only from January 2022.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trader.core.universe_history import UniverseHistory   # noqa: E402

FIRST = date(2022, 1, 3)
SPAN = 85                                                  # days per request (Upstox: up to a quarter)


def members(start: date, end: date, instruments: dict) -> list[str]:
    u = UniverseHistory(ROOT / "config" / "universe_history.json", instruments)
    out, d = set(), start
    while d <= end:
        out |= u.members(d)
        d += timedelta(days=7)
    return sorted(out | u.members(end))


def pieces(start: date, end: date) -> list[tuple[date, date]]:
    """Fixed grid from FIRST, so overlapping periods reuse the same files."""
    a, out = FIRST, []
    while a <= end:
        b = a + timedelta(days=SPAN - 1)
        if b >= start:
            out.append((a, b))
        a = b + timedelta(days=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=date.fromisoformat, required=True)
    ap.add_argument("--end", type=date.fromisoformat, required=True)
    ap.add_argument("--rate", type=float, default=1.05)
    ap.add_argument("--symbols", help="comma list instead of the index members")
    a = ap.parse_args()
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise SystemExit("UPSTOX_ACCESS_TOKEN is not set in this window")
    inst = json.loads((ROOT / "config" / "universe.json").read_text(encoding="utf-8"))["instruments"]
    syms = a.symbols.upper().split(",") if a.symbols else members(a.start, a.end, inst)
    out = ROOT / "data_cache" / "_30m"
    out.mkdir(parents=True, exist_ok=True)
    today = date.today()
    todo = [(s, x, y) for s in syms if s in inst for x, y in pieces(a.start - timedelta(days=45), a.end)
            if y >= today or not (out / f"{s}_{x}.csv.gz").exists()]
    print(f"{len(syms)} stocks, {len(todo)} requests to make, about {len(todo) / a.rate / 60:.0f} minutes")
    ses = requests.Session()
    ses.headers.update({"Accept": "application/json", "Authorization": f"Bearer {token}"})
    failed, empty, t0 = [], 0, time.time()
    for n, (s, x, y) in enumerate(todo, 1):
        y2 = min(y, today)
        url = f"https://api.upstox.com/v3/historical-candle/{quote(inst[s], safe='')}/minutes/30/{y2}/{x}"
        rows = None
        for attempt in range(5):
            t = time.time()
            try:
                r = ses.get(url, timeout=30)
                if r.status_code in (401, 403):
                    raise SystemExit(f"Upstox rejected the token ({r.status_code}): {r.text[:200]}")
                if r.status_code == 429:
                    print("  request limit reached - waiting 2 minutes")
                    time.sleep(120)
                    continue
                if r.status_code < 400:
                    rows = r.json()["data"]["candles"]
                    break
                if r.status_code < 500:
                    print(f"  {s} {x}: {r.status_code} {r.text[:120]}")
                    break
            except requests.RequestException as e:
                print(f"  {s} {x}: {type(e).__name__}, retrying")
            time.sleep(3 * (attempt + 1))
        if rows is None:
            failed.append(f"{s} {x}")
        else:
            df = pd.DataFrame([q[:6] for q in rows], columns=["ts", "open", "high", "low", "close", "volume"])
            if len(df):
                df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
                df = df.drop_duplicates("ts").sort_values("ts")
            else:
                empty += 1
            tmp = out / f"{s}_{x}.tmp"                     # complete files only; the running piece is refetched
            df.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(out / f"{s}_{x}.csv.gz")
        if n % 100 == 0:
            left = (time.time() - t0) / n * (len(todo) - n) / 60
            print(f"  {n}/{len(todo)}  about {left:.0f} minutes left", flush=True)
        time.sleep(max(0.0, 1 / a.rate - (time.time() - t)))
    print(f"done: {len(todo) - len(failed)} saved, {empty} without data, {len(failed)} failed")
    if failed:
        print("failed (run the same command again to retry): " + ", ".join(failed[:20]))
        sys.exit(2 if len(failed) > len(todo) * 0.02 else 0)


if __name__ == "__main__":
    main()
