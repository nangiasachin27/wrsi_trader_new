"""
List the stocks that have F&O (stock futures/options) on NSE - standalone (requests + pandas).

    python standalone/scripts/fno_stocks.py                      # Upstox instrument file (no token needed)
    python standalone/scripts/fno_stocks.py --source nse         # NSE's fo_mktlots.csv instead
    python standalone/scripts/fno_stocks.py --csv test/fno.csv
    python standalone/scripts/fno_stocks.py --compare            # also show F&O stocks missing from nifty500

Sources:
  upstox (default): https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz - the public
      instrument file; every NSE_FO stock future gives underlying_symbol, lot_size and expiry.
  nse: https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv - NSE's lot-size file (same headers
      and cookie step as scripts/build_universe.py). Use it if the Upstox file fails, or to cross-check.

Output columns: symbol, lot_size (nearest expiry), expiries (count of live futures expiries), next_expiry,
in_<list> (yes/no vs your universe list), industry (from config/sector_map.json, blank if unknown).
Indices (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50) are excluded - stocks only.
"""
from __future__ import annotations

import argparse
import json
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

UPSTOX_JSON = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
NSE_LOTS = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/market-data/live-equity-market",
}
INDEX_UNDERLYINGS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}


def find_root(start: Path) -> Path | None:
    for p in [start, *start.parents]:
        if (p / "config" / "universe.json").exists():
            return p
    return None


def from_upstox() -> pd.DataFrame:
    raw = pd.read_json(UPSTOX_JSON, compression="gzip")
    fo = raw[(raw.get("segment") == "NSE_FO") & (raw.get("instrument_type") == "FUT")].copy()
    if "underlying_type" in fo.columns:
        fo = fo[fo["underlying_type"] == "EQUITY"]
    fo = fo[~fo["underlying_symbol"].isin(INDEX_UNDERLYINGS)]
    fo["expiry"] = pd.to_datetime(fo["expiry"], unit="ms", errors="coerce")
    fo = fo.sort_values("expiry")
    g = fo.groupby("underlying_symbol")
    return pd.DataFrame({
        "symbol": list(g.groups),
        "lot_size": g["lot_size"].first().astype(int).values,
        "expiries": g["expiry"].nunique().values,
        "next_expiry": g["expiry"].first().dt.date.values,
    })


def from_nse() -> pd.DataFrame:
    s = requests.Session()
    s.headers.update(NSE_HEADERS)
    try:
        s.get("https://www.nseindia.com", timeout=10)                # NSE wants its cookies first
    except requests.RequestException:
        pass
    r = s.get(NSE_LOTS, timeout=20)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda c: c.str.strip())
    sym_col = next(c for c in df.columns if c.upper() == "SYMBOL")
    months = [c for c in df.columns if c.upper() not in ("UNDERLYING", "SYMBOL")]
    df = df[df[sym_col].notna() & (df[sym_col] != "") & (df[sym_col].str.upper() != "SYMBOL")]
    df = df[~df[sym_col].isin(INDEX_UNDERLYINGS)]

    def first_lot(row):
        for m in months:
            v = str(row[m]).strip()
            if v.isdigit():
                return int(v)
        return None

    return pd.DataFrame({
        "symbol": df[sym_col].values,
        "lot_size": df.apply(first_lot, axis=1).values,
        "expiries": df[months].apply(lambda r: sum(str(v).strip().isdigit() for v in r), axis=1).values,
        "next_expiry": df[months].apply(
            lambda r: next((m for m in months if str(r[m]).strip().isdigit()), None), axis=1).values,
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["upstox", "nse"], default="upstox")
    ap.add_argument("--list", default="nifty500", help="your universe list to compare with")
    ap.add_argument("--compare", action="store_true", help="also print F&O stocks not in --list and vice versa")
    ap.add_argument("--root"), ap.add_argument("--csv")
    a = ap.parse_args()

    try:
        fno = from_upstox() if a.source == "upstox" else from_nse()
    except Exception as e:                                           # noqa: BLE001
        other = "nse" if a.source == "upstox" else "upstox"
        raise SystemExit(f"{a.source} source failed: {e}\ntry --source {other}")
    fno = fno.sort_values("symbol").reset_index(drop=True)

    root = Path(a.root) if a.root else find_root(Path(__file__).resolve().parent)
    universe, industry = set(), {}
    if root:
        uni = json.loads((root / "config/universe.json").read_text())
        universe = set(uni.get("lists", {}).get(a.list, []))
        sm = root / "config/sector_map.json"
        if sm.exists():
            industry = json.loads(sm.read_text()).get("symbol_to_industry", {})
    fno[f"in_{a.list}"] = ["yes" if s in universe else "no" for s in fno["symbol"]] if universe else "-"
    fno["industry"] = fno["symbol"].map(industry).fillna("")

    print(f"{len(fno)} stocks with F&O (source: {a.source})\n")
    print(fno.to_string(index=False))
    if universe:
        out = fno.loc[fno[f"in_{a.list}"] == "no", "symbol"].tolist()
        print(f"\nin your {a.list} list: {len(fno) - len(out)}; not in it: {len(out)}")
        if a.compare:
            print(f"\nF&O but not in {a.list}: " + (", ".join(out) or "none"))
            no_fno = sorted(universe - set(fno["symbol"]))
            print(f"\n{a.list} stocks without F&O: {len(no_fno)}")
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        fno.to_csv(a.csv, index=False)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    sys.exit(main())