"""Download NSE's past Nifty 100 / Midcap 150 / Smallcap 250 lists from the Internet Archive, so a
strategy can be tested on stocks that were mid cap AT THAT TIME. Writes only state/size_lists.json;
no config file, price or strategy is touched.

    python scripts/standalone/fetch_size_lists.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from build_universe_history import RAW, UA, list_captures  # noqa: E402

HOSTS = ["archives.nseindia.com/content/indices/", "nsearchives.nseindia.com/content/indices/",
         "www1.nseindia.com/content/indices/", "www.nseindia.com/content/indices/",
         "www.niftyindices.com/IndexConstituent/", "niftyindices.com/IndexConstituent/"]
LISTS = {"midcap150": ("ind_niftymidcap150list.csv", 140, 160), "nifty100": ("ind_nifty100list.csv", 95, 106),
         "smallcap250": ("ind_niftysmallcap250list.csv", 235, 265)}


def parse(text: str, lo: int, hi: int) -> dict[str, str] | None:
    """{isin: symbol}, or None if the archived page is not a complete list."""
    try:
        df = pd.read_csv(StringIO(text))
    except Exception:  # noqa: BLE001 - an archived error page is not a CSV
        return None
    df.columns = [str(c).strip() for c in df.columns]
    if not {"Symbol", "ISIN Code"} <= set(df.columns):
        return None
    out = {str(i).strip(): str(s).strip() for i, s in zip(df["ISIN Code"], df["Symbol"])
           if str(i).strip().startswith("IN") and len(str(i).strip()) == 12}
    return out if lo <= len(out) <= hi else None


def get(session, url: str, tries: int = 3):
    for n in range(tries):
        try:
            r = session.get(url, timeout=60)
            if r.ok:
                return r.text
            if r.status_code not in (429, 500, 502, 503, 504):
                return None
        except requests.RequestException:
            pass
        time.sleep(5 * (n + 1))
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2019-06-01")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between downloads")
    a = ap.parse_args()
    s = requests.Session()
    s.headers.update(UA)
    out = {"built": date.today().isoformat(), "lists": {}}
    for name, (file, lo, hi) in LISTS.items():
        days, failed = {}, 0
        for host in HOSTS:
            url = host + file
            for n in range(3):
                try:
                    stamps = list_captures(s, url, a.start)
                    break
                except (requests.RequestException, ValueError) as e:
                    stamps = []
                    if n == 2:
                        print(f"  {url}: query failed ({e})")
                    time.sleep(5 * (n + 1))
            for ts in stamps:
                day = datetime.strptime(ts[:8], "%Y%m%d").date().isoformat()
                if day in days:
                    continue
                text = get(s, RAW.format(ts=ts, url=url))
                got = parse(text, lo, hi) if text else None
                if got:
                    days[day] = got
                else:
                    failed += 1
                time.sleep(a.sleep)
        out["lists"][name] = [{"date": d, "stocks": days[d]} for d in sorted(days)]
        ds = sorted(days)
        gap = max(((date.fromisoformat(y) - date.fromisoformat(x)).days for x, y in zip(ds, ds[1:])), default=0)
        print(f"{name:12s} {len(ds):3d} lists  {ds[0] + ' -> ' + ds[-1] if ds else 'NONE FOUND'}  "
              f"longest gap {gap} days, {failed} unusable pages")
    p = ROOT / "state" / "size_lists.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out), encoding="utf-8")
    print(f"\nsaved {p}")
    return 0 if out["lists"]["midcap150"] else 1


if __name__ == "__main__":
    sys.exit(main())