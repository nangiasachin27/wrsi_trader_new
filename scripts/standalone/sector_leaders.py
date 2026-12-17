"""
Top performers of each NSE sector index - standalone (needs requests + pandas; no trader import).

For every sector index your system uses (config/filters/sector_regime.json's industry_to_benchmark,
except the NIFTY500 fallback) it downloads the index's current members from NSE, ranks them by
3-month return (63 trading days, the same window as your rs_rank filter's 13 weeks) and prints the
top 3. A stock that is not in your nifty500 universe list is flagged "NOT IN nifty500".

    $env:UPSTOX_ACCESS_TOKEN = "..."          # only needed for members that are not in your cache
    python standalone/scripts/sector_leaders.py
    python standalone/scripts/sector_leaders.py --top 5 --date 2026-12-11
    python standalone/scripts/sector_leaders.py --indices "NIFTY IT,NIFTY AUTO,NIFTY BANK" --csv test/leaders.csv

Prices: from your data_cache CSVs when the stock is there (run fetch_history first); members not in
the cache are fetched from Upstox (V3 daily candles, ~5 months) with UPSTOX_ACCESS_TOKEN; without a
token they are listed as skipped. Instrument keys for those come from Upstox's public instrument file.
Constituent lists: https://nsearchives.nseindia.com/content/indices/<file> (same source and headers
as scripts/build_universe.py). If NSE renames a file the index is reported as failed - fix the file
name in INDEX_FILES below, or pass --member-csv "NIFTY IT=path/to/list.csv" with a CSV you downloaded.

Columns: sector index (its own 3M return), rank, symbol, company, 3M %, vs index (3M % minus the
index's 3M %), close, as-of date of that stock's last bar, ATH flag, from_ath% (close vs the
all-time high), ath_date, data_from (first bar the ATH was searched from), note.

All-time high (leaders only): "NEW ATH" = the last bar's high is the highest high in the stock's history;
"near ATH" = close within --ath-pct (default 2%) of that high. With UPSTOX_ACCESS_TOKEN the leaders'
full daily history (from 2000 or listing) is fetched, so ATH means all-time. Without a token only your
cache is used, so it is the high since data_from - the note says "high since <date>" in that case.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

NSE_BASE = "https://nsearchives.nseindia.com/content/indices/"
INDEX_FILES = {                                 # sector index (as in sector_regime.json) -> NSE file
    "NIFTY AUTO": "ind_niftyautolist.csv",
    "NIFTY BANK": "ind_niftybanklist.csv",
    "NIFTY CONSR DURBL": "ind_niftyconsumerdurableslist.csv",
    "NIFTY ENERGY": "ind_niftyenergylist.csv",
    "NIFTY FIN SERVICE": "ind_niftyfinancelist.csv",
    "NIFTY FMCG": "ind_niftyfmcglist.csv",
    "NIFTY HEALTHCARE": "ind_niftyhealthcarelist.csv",
    "NIFTY INFRA": "ind_niftyinfralist.csv",
    "NIFTY IT": "ind_niftyitlist.csv",
    "NIFTY MEDIA": "ind_niftymedialist.csv",
    "NIFTY METAL": "ind_niftymetallist.csv",
    "NIFTY OIL AND GAS": "ind_niftyoilgaslist.csv",
    "NIFTY PHARMA": "ind_niftypharmalist.csv",
    "NIFTY PSU BANK": "ind_niftypsubanklist.csv",
    "NIFTY REALTY": "ind_niftyrealtylist.csv",
    "NIFTY SERV SECTOR": "ind_niftyservicelist.csv",
}
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/market-data/live-equity-market",
}
UPSTOX_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"
UPSTOX_BASE = "https://api.upstox.com"
LOOKBACK = 63                                   # trading days = 13 weeks


def find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "config" / "filters" / "sector_regime.json").exists():
            return p
    raise SystemExit("can't find the repo (config/filters/sector_regime.json) - pass --root")


def nse_members(sess: requests.Session, index: str, override: dict[str, str]) -> pd.DataFrame:
    if index in override:
        txt = Path(override[index]).read_text()
    else:
        r = sess.get(NSE_BASE + INDEX_FILES[index], timeout=20)
        r.raise_for_status()
        txt = r.text
    df = pd.read_csv(StringIO(txt))
    df.columns = [c.strip() for c in df.columns]
    if "Symbol" not in df.columns:
        raise ValueError(f"unexpected columns {list(df.columns)}")
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    name = "Company Name" if "Company Name" in df.columns else df.columns[0]
    return df[["Symbol", name]].rename(columns={name: "company"})


def load_cache(cache: Path, sym: str) -> pd.DataFrame | None:
    p = cache / f"{sym}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=["date"], index_col="date").sort_index()[["high", "close"]]


class Upstox:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/json", "Authorization": f"Bearer {token}"})
        self.keys: dict[str, str] | None = None

    def key(self, sym: str) -> str | None:
        if self.keys is None:
            m = pd.read_csv(UPSTOX_INSTRUMENTS_URL, compression="gzip")
            eq = m[(m["exchange"] == "NSE_EQ") & (m["instrument_type"] == "EQUITY")]
            self.keys = dict(zip(eq["tradingsymbol"].astype(str), eq["instrument_key"].astype(str)))
        return self.keys.get(sym)

    def full(self, key: str, end: date) -> pd.DataFrame:
        """Whole daily history back to 2000 (or listing), in ~10-year requests."""
        parts, to = [], end
        while to.year >= 2000:
            frm = max(to - timedelta(days=3650), date(2000, 1, 1))
            d = self.daily(key, to, start=frm)
            if d.empty:
                break
            parts.append(d)
            to = frm - timedelta(days=1)
        if not parts:
            return pd.DataFrame(columns=["high", "close"])
        df = pd.concat(parts).sort_index()
        return df[~df.index.duplicated()]

    def daily(self, key: str, end: date, days: int = 150, start: date | None = None) -> pd.DataFrame:
        start = start or end - timedelta(days=days)
        url = f"{UPSTOX_BASE}/v3/historical-candle/{quote(key, safe='')}/days/1/{end:%Y-%m-%d}/{start:%Y-%m-%d}"
        for attempt in range(3):
            r = self.s.get(url, timeout=20)
            if r.status_code in (401, 403):
                raise SystemExit(f"Upstox rejected the token ({r.status_code}): {r.text[:150]}")
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            rows = r.json().get("data", {}).get("candles", [])
            if not rows:
                return pd.DataFrame(columns=["high", "close"])
            df = pd.DataFrame([x[:5] for x in rows], columns=["date", "open", "high", "low", "close"])
            df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
            time.sleep(0.15)                                  # stay well inside Upstox's rate limits
            return df.drop_duplicates("date").set_index("date").sort_index()[["high", "close"]].astype(float)
        return pd.DataFrame(columns=["high", "close"])


def ret_3m(df: pd.DataFrame | None, asof: pd.Timestamp) -> tuple[float | None, float | None, str | None]:
    if df is None or df.empty:
        return None, None, None
    d = df.loc[:asof]
    if len(d) <= LOOKBACK:
        return None, None, None
    c, c0 = float(d["close"].iloc[-1]), float(d["close"].iloc[-1 - LOOKBACK])
    return round((c / c0 - 1) * 100, 2), round(c, 2), str(d.index[-1].date())


def ath_info(df: pd.DataFrame | None, asof: pd.Timestamp, near_pct: float) -> dict:
    """ATH flag for the last bar on/before asof: NEW ATH / near ATH / ''."""
    if df is None or df.empty:
        return {"ath": "", "from_ath%": None, "ath_date": None, "data_from": None}
    d = df.loc[:asof].dropna(subset=["high", "close"])
    hi = d["high"].astype(float)
    ath, ath_day = float(hi.max()), hi.idxmax()
    close = float(d["close"].iloc[-1])
    prior = float(hi.iloc[:-1].max()) if len(hi) > 1 else float("-inf")
    frm = round((close / ath - 1) * 100, 2)
    flag = "NEW ATH" if float(hi.iloc[-1]) >= prior else ("near ATH" if -frm <= near_pct else "")
    return {"ath": flag, "from_ath%": frm, "ath_date": str(ath_day.date()), "data_from": str(d.index[0].date())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--date", help="as of YYYY-MM-DD (default: today / latest bar)")
    ap.add_argument("--indices", help="comma list of sector indices (default: those in sector_regime.json)")
    ap.add_argument("--ath-pct", type=float, default=2.0,
                    help="'near ATH' if the close is within this %% of the all-time high (default 2)")
    ap.add_argument("--list", default="nifty500", help="your universe list to check membership against")
    ap.add_argument("--member-csv", action="append", default=[],
                    help='"INDEX=path.csv": use a downloaded constituent CSV instead of NSE (repeatable)')
    ap.add_argument("--root"), ap.add_argument("--cache-dir"), ap.add_argument("--csv")
    a = ap.parse_args()

    root = Path(a.root) if a.root else find_root(Path(__file__).resolve().parent)
    sec = json.loads((root / "config/filters/sector_regime.json").read_text())
    sysc = json.loads((root / "config/system_config.json").read_text())
    uni = json.loads((root / "config/universe.json").read_text())
    universe = set(uni["lists"][a.list])
    cache = Path(a.cache_dir) if a.cache_dir else root / sysc["paths"]["cache_dir"]
    asof = pd.Timestamp(a.date) if a.date else pd.Timestamp(date.today())
    override = dict(x.split("=", 1) for x in a.member_csv)

    if a.indices:
        indices = [x.strip().upper() for x in a.indices.split(",")]
    else:
        indices = sorted({b for b in sec["industry_to_benchmark"].values() if b != "NIFTY500"})
    unknown = [i for i in indices if i not in INDEX_FILES and i not in override]
    if unknown:
        raise SystemExit(f"no NSE file known for {unknown}; known: {sorted(INDEX_FILES)} "
                         f"(or pass --member-csv \"INDEX=file.csv\")")

    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    api = Upstox(token) if token else None
    sess = requests.Session()
    sess.headers.update(NSE_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=10)      # NSE wants its cookies first
    except requests.RequestException:
        pass

    rows, failed, skipped, fetched, full_hist = [], [], [], {}, {}
    for idx in indices:
        try:
            mem = nse_members(sess, idx, override)
        except Exception as e:                                # noqa: BLE001 - report and carry on
            failed.append(f"{idx}: {e}")
            continue
        idx_ret, _, _ = ret_3m(load_cache(cache, idx), asof)
        cand = []
        for sym, comp in mem.itertuples(index=False):
            df = load_cache(cache, sym)
            src = "cache"
            if df is None or df.loc[:asof].empty or (asof - df.loc[:asof].index[-1]).days > 5:
                if api is None:
                    skipped.append(f"{sym} ({idx})")
                    continue
                if sym not in fetched:
                    k = api.key(sym)
                    fetched[sym] = api.daily(k, asof.date()) if k else None
                df, src = fetched[sym], "upstox"
            r, c, last = ret_3m(df, asof)
            if r is None:
                skipped.append(f"{sym} ({idx}: not enough history)")
                continue
            note = [] if sym in universe else [f"NOT IN {a.list}"]
            if last and (asof - pd.Timestamp(last)).days > 5:
                note.append(f"stale: last bar {last}")
            cand.append({"sector": idx, "index_3m%": idx_ret, "symbol": sym, "company": comp, "3m%": r,
                         "vs_index": round(r - idx_ret, 2) if idx_ret is not None else None,
                         "close": c, "last_bar": last, "source": src, "note": "; ".join(note),
                         "members": len(mem)})
        cand.sort(key=lambda x: x["3m%"], reverse=True)
        for i, x in enumerate(cand[:a.top], 1):
            sym, hist = x["symbol"], None
            if api is not None:                               # full history for the ATH check
                if sym not in full_hist:
                    k = api.key(sym)
                    full_hist[sym] = api.full(k, asof.date()) if k else None
                hist = full_hist[sym]
            cached = load_cache(cache, sym)
            if hist is None or hist.empty or (cached is not None and not cached.empty
                                              and cached.index[0] < hist.index[0]):
                hist = cached if cached is not None and not cached.empty else fetched.get(sym)
            info = ath_info(hist, asof, a.ath_pct)
            if api is None and info["data_from"]:
                x["note"] = "; ".join(n for n in [x["note"], f"high since {info['data_from']}"] if n)
            rows.append({"rank": i, **x, **info})

    if not rows:
        raise SystemExit("nothing to show - " + ("; ".join(failed) if failed else "no price data"))
    out = pd.DataFrame(rows)
    print(f"Top {a.top} by 3-month return ({LOOKBACK} trading days) in each sector index, as of {asof.date()}")
    for idx, g in out.groupby("sector", sort=False):
        ir = g["index_3m%"].iloc[0]
        print(f"\n{idx}  ({g['members'].iloc[0]} members; index 3M {ir:+.2f}%)" if ir is not None
              else f"\n{idx}  ({g['members'].iloc[0]} members)")
        show = g[["rank", "symbol", "company", "3m%", "vs_index", "close", "last_bar", "ath", "from_ath%",
                  "ath_date", "note"]].astype(object)
        print(show.where(show.notna(), "-").to_string(index=False))
    n_out = int(out["note"].str.contains("NOT IN").sum())
    n_new, n_near = int((out["ath"] == "NEW ATH").sum()), int((out["ath"] == "near ATH").sum())
    print(f"\n{len(out)} leaders, {n_out} of them not in your {a.list} universe; "
          f"{n_new} at a NEW ATH, {n_near} within {a.ath_pct:g}% of their ATH")
    if api is None:
        print("no UPSTOX_ACCESS_TOKEN: ATH is the high since the first bar in your cache (see note)")
    if failed:
        print("\nindex lists that failed: " + "; ".join(failed))
    if skipped:
        print(f"\nskipped {len(skipped)} member(s)"
              + (" - set UPSTOX_ACCESS_TOKEN to fetch stocks that are not in your cache" if api is None else "")
              + ": " + ", ".join(skipped[:20]) + (" ..." if len(skipped) > 20 else ""))
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        out.drop(columns=["members"]).to_csv(a.csv, index=False)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    sys.exit(main())