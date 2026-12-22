"""
Bullish sectors - your system's weekly sector test + relative strength + a volume-based
accumulation proxy (from the "sectors with flows" script, 2026-12-22).

Per industry (config/filters/sector_regime.json's industry_to_benchmark):

1) WEEKLY TREND (what the sector_regime filter uses, unchanged)
   bullish = sector index weekly close > weekly SMA20 (x (1 + buffer_pct/100)), W-FRI candles; mid-week
             the current, unfinished week counts (as in the system) unless --completed-week
   dist%   = (weekly close / weekly SMA20 - 1) x 100;  score = percentile of dist% across industries
             (exactly what the filter adds to a candidate's ranking score in "rank" mode)

2) MOMENTUM (sector index, daily)
   ret_3m  = % change over 63 trading days;  rs_3m = ret_3m minus the benchmark's (--benchmark,
             default NIFTY500 = the rs_rank filter's benchmark);  >50dma = close above its 50-day SMA

3) ACCUMULATION PROXY (the industry's own stocks from config/sector_map.json, daily, last 63 days)
   acc_ratio = turnover (close x volume) on the stocks' up days / turnover on their down days, summed
               over the industry's stocks. > 1 = more money traded on up days (accumulation).
   vol_surge = the industry's average daily turnover over the last 10 days / over 63 days (1.3 = 30% more
               trading than usual lately)
   NOTE: this is a price/volume proxy, not actual institutional (FII/DII) buying - NSE publishes FII/DII
   flows only for the whole market, not per sector. Computed from the stocks, not the index, because
   NSE index volume is not a traded quantity (it is often 0), and from turnover, not share counts,
   because share counts of different stocks can't be added up meaningfully.

COMPOSITE (0-1) = 0.5 x pct(rs_3m) + 0.3 x pct(acc_ratio) + 0.2 x pct(vol_surge), where pct = percentile
   across industries. Same 50/30/20 weights as the source script, but on percentiles - the source added
   raw numbers of different scales, so rs_3m (in % points) swamped the other two.

VERDICT
   LEADING     weekly bullish + above 50-DMA + rs_3m > 0 + acc_ratio > 1
   BULLISH     weekly bullish + above 50-DMA
   MIXED       only one of the two trend tests (weekly SMA20, daily 50-DMA) is bullish
   BEARISH     neither
   Sorted by verdict, then composite. Industries with no index of their own (mapped to NIFTY500, "broad
   market") are listed last: their trend reading is just the market's (rs_3m = 0); their accumulation
   columns are still their own stocks'.

MARKET CONTEXT: the latest FII / DII net cash-market buying (Rs crore) from NSE's public API is printed
   on top (whole market, informational; --no-fii to skip; if NSE blocks the request it says so).

Pandas only for the core (requests for the NSE / Upstox calls). Reads the cached daily CSVs - run
fetch_history first.

    python scripts/standalone/bullish_sectors.py                     # latest cached day
    python scripts/standalone/bullish_sectors.py --date 2026-12-11
    python scripts/standalone/bullish_sectors.py --completed-week    # last finished Friday bar
    python scripts/standalone/bullish_sectors.py --stocks --list nifty500   # stocks in LEADING/BULLISH sectors
    python scripts/standalone/bullish_sectors.py --extra             # + Bank, PSU Bank, Pvt Bank, Pharma, ...
    python scripts/standalone/bullish_sectors.py --benchmark NIFTY50 --csv test/sectors.csv

Other columns: stocks (symbols mapped to the industry; n_flow = how many had data for the accumulation
columns), index ("(proxy)" = a stand-in index), streak (weekly closes in a row on the current side of the
SMA20: +5 = 5 weeks above, -3 = 3 below), dist_1w / dist_4w (dist% 1 and 4 weeks ago).

Note: the system's sector_regime filter still uses only test 1. This report is for reading the market;
changing the filter is a separate decision.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd

PROXY = {"NIFTY INFRA": {"Capital Goods", "Construction", "Construction Materials"},
         "NIFTY ENERGY": {"Power"},
         "NIFTY SERV SECTOR": {"Services", "Telecommunication", "Consumer Services"}}
# --extra: sector indices no stock maps to (trend/momentum only). Cache file name -> Upstox key
# (edit if Upstox reports a key as unknown).
EXTRA = {"NIFTY50": "NSE_INDEX|Nifty 50",
         "NIFTY BANK": "NSE_INDEX|Nifty Bank",
         "NIFTY PVT BANK": "NSE_INDEX|Nifty Pvt Bank",
         "NIFTY PSU BANK": "NSE_INDEX|Nifty PSU Bank",
         "NIFTY PHARMA": "NSE_INDEX|Nifty Pharma",
         "NIFTY COMMODITIES": "NSE_INDEX|Nifty Commodities",
         "NIFTY CONSUMPTION": "NSE_INDEX|Nifty India Consumption"}
NSE_FII_DII = "https://www.nseindia.com/api/fiidiiTradeReact"
NSE_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
               "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
               "Referer": "https://www.nseindia.com/reports/fii-dii"}
LB_3M, SURGE = 63, 10
WEIGHTS = {"rs_3m": 0.5, "acc_ratio": 0.3, "vol_surge": 0.2}
MIN_FLOW_STOCKS = 3
TIER = {"LEADING": 0, "BULLISH": 1, "MIXED": 2, "BEARISH": 3}


def find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "config" / "filters" / "sector_regime.json").exists():
            return p
    raise SystemExit("can't find the repo (config/filters/sector_regime.json) above this script - "
                     "pass --root C:\\Project\\wrsi_trader")


def load_daily(cache: Path, symbol: str) -> pd.DataFrame | None:
    p = cache / f"{symbol}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["date"], index_col="date").sort_index()
    return df[["open", "high", "low", "close", "volume"]]


def fetch_upstox(key: str, end: date, days: int = 800) -> pd.DataFrame | None:
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        return None
    import requests
    url = (f"https://api.upstox.com/v3/historical-candle/{quote(key, safe='')}/days/1/"
           f"{end:%Y-%m-%d}/{end - timedelta(days=days):%Y-%m-%d}")
    r = requests.get(url, headers={"Accept": "application/json", "Authorization": f"Bearer {token}"}, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"Upstox {r.status_code}: {r.text[:120]}")
    rows = r.json().get("data", {}).get("candles", [])
    if not rows:
        return None
    df = pd.DataFrame([x[:6] for x in rows], columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return df.drop_duplicates("date").set_index("date").sort_index().astype(float)


def fii_dii() -> tuple[pd.DataFrame | None, str]:
    """Latest FII/DII cash-market activity (whole market) from NSE. (table, note)."""
    try:
        import requests
        s = requests.Session()
        s.headers.update(NSE_HEADERS)
        s.get("https://www.nseindia.com/reports/fii-dii", timeout=10)     # cookies first
        r = s.get(NSE_FII_DII, timeout=10)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        keep = [c for c in ["category", "date", "buyValue", "sellValue", "netValue"] if c in df.columns]
        return (df[keep] if keep else df), ""
    except Exception as e:                                # noqa: BLE001 - informational only
        return None, f"could not fetch FII/DII from NSE ({e}); NSE often blocks scripts - try again or skip with --no-fii"


def weekly(daily: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return daily.resample(rule).agg(agg).dropna(subset=["close"])


def weekly_test(d: pd.DataFrame, rule: str, per: int, buf: float, min_bars: int, completed: bool) -> dict | str:
    w = weekly(d, rule)
    if completed and len(w) and w.index[-1] > d.index[-1].normalize():
        w = w.iloc[:-1]                                   # drop the unfinished week
    if len(w) < min_bars:
        return f"only {len(w)} weekly bars, need {min_bars}"
    sma = w["close"].rolling(per).mean()
    dist = (w["close"] / sma - 1) * 100
    above = w["close"] > sma * (1 + buf / 100)
    side, streak = bool(above.iloc[-1]), 0
    for v in above.iloc[::-1]:
        if bool(v) != side or pd.isna(v):
            break
        streak += 1
    return {"close": round(float(w["close"].iloc[-1]), 2), "sma20": round(float(sma.iloc[-1]), 2),
            "dist%": round(float(dist.iloc[-1]), 2), "bullish": "YES" if side else "no",
            "streak": streak if side else -streak,
            "dist_1w": round(float(dist.iloc[-2]), 2) if len(dist) > 1 else None,
            "dist_4w": round(float(dist.iloc[-5]), 2) if len(dist) > 4 else None}


def ret(c: pd.Series, n: int) -> float | None:
    return round((float(c.iloc[-1]) / float(c.iloc[-1 - n]) - 1) * 100, 2) if len(c) > n else None


def momentum(d: pd.DataFrame, bench_3m: float | None) -> dict:
    c = d["close"].astype(float)
    r3 = ret(c, LB_3M)
    m50 = float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else float("nan")
    return {"ret_3m": r3, "rs_3m": round(r3 - bench_3m, 2) if r3 is not None and bench_3m is not None else None,
            ">50dma": "Yes" if float(c.iloc[-1]) > m50 else "No"}


def flows(members: list[pd.DataFrame], asof: pd.Timestamp) -> dict:
    """Accumulation proxy over the industry's stocks: up-day vs down-day turnover, 10d vs 63d turnover."""
    up = down = 0.0
    daily_turn, n = [], 0
    for df in members:
        d = df.loc[:asof] if asof is not None else df
        if len(d) <= LB_3M or (asof is not None and (asof - d.index[-1]).days > 7):
            continue                                      # too short or stale (delisted etc.)
        d = d.iloc[-(LB_3M + 1):]
        r = d["close"].pct_change().iloc[1:]
        t = (d["close"] * d["volume"]).iloc[1:]
        up += float(t[r > 0].sum())
        down += float(t[r < 0].sum())
        daily_turn.append(t)
        n += 1
    if n < MIN_FLOW_STOCKS:
        return {"acc_ratio": None, "vol_surge": None, "n_flow": n}
    tot = pd.concat(daily_turn, axis=1).sum(axis=1).iloc[-LB_3M:]
    avg63, avg10 = float(tot.mean()), float(tot.iloc[-SURGE:].mean())
    return {"acc_ratio": round(up / down, 2) if down > 0 else None,
            "vol_surge": round(avg10 / avg63, 2) if avg63 > 0 else None, "n_flow": n}


def pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def verdict(row: dict) -> str:
    wk, d50 = row["bullish"] == "YES", row[">50dma"] == "Yes"
    if wk and d50 and (row.get("rs_3m") or 0) > 0 and (row.get("acc_ratio") or 0) > 1:
        return "LEADING"
    if wk and d50:
        return "BULLISH"
    if wk or d50:
        return "MIXED"
    return "BEARISH"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="as of YYYY-MM-DD (default: latest cached bar of the sector indices)")
    ap.add_argument("--completed-week", action="store_true", help="weekly test on the last finished W-FRI week only")
    ap.add_argument("--benchmark", default="NIFTY500", help="index for rs_3m (default NIFTY500)")
    ap.add_argument("--stocks", action="store_true", help="also list the stocks in LEADING/BULLISH sectors")
    ap.add_argument("--list", default=None,
                    help="only symbols in this universe list (stock counts, accumulation columns, --stocks), e.g. nifty500")
    ap.add_argument("--extra", action="store_true", help="also show indices with no mapped stocks (Bank, Pharma, ...)")
    ap.add_argument("--no-fii", action="store_true", help="skip the NSE FII/DII market-context line")
    ap.add_argument("--root", help="repo folder (default: found from this script's location)")
    ap.add_argument("--cache-dir", help="daily CSV folder (default: system_config paths.cache_dir)")
    ap.add_argument("--csv", help="also write the table here")
    a = ap.parse_args()

    root = Path(a.root) if a.root else find_root(Path(__file__).resolve().parent)
    cfg = json.loads((root / "config/filters/sector_regime.json").read_text())
    sysc = json.loads((root / "config/system_config.json").read_text())
    cache = Path(a.cache_dir) if a.cache_dir else root / sysc["paths"]["cache_dir"]
    smap_raw = json.loads((root / cfg.get("sector_map_path", "config/sector_map.json")).read_text())
    smap = smap_raw.get("symbol_to_industry", {})
    if a.list:
        uni = json.loads((root / "config/universe.json").read_text())["lists"][a.list]
        smap = {s: i for s, i in smap.items() if s in set(uni)}
    by_ind: dict[str, list[str]] = {}
    for s, ind in smap.items():
        by_ind.setdefault(ind, []).append(s)

    rule, per = cfg.get("timeframe_rule", "W-FRI"), int(cfg.get("sma_period", 20))
    buf, min_bars = float(cfg.get("buffer_pct", 0.0)), int(cfg.get("min_bars", 30))
    asof = pd.Timestamp(a.date) if a.date else None

    def cut(d):
        return d if d is None or asof is None else d.loc[:asof]

    if not a.no_fii:
        fd, note = fii_dii()
        print("=== FII / DII cash market, latest day (Rs crore, whole market - from NSE) ===")
        print(fd.to_string(index=False) if fd is not None and not fd.empty else f"  {note or 'no data'}")
        if a.date:
            print("  (this is NSE's latest day, not --date)")
        print()

    bench = cut(load_daily(cache, a.benchmark))
    if (bench is None or bench.empty) and a.benchmark in EXTRA:
        try:
            bench = cut(fetch_upstox(EXTRA[a.benchmark], (asof or pd.Timestamp.today()).date()))
        except Exception as e:                            # noqa: BLE001
            print(f"benchmark {a.benchmark}: Upstox fetch failed ({e})")
    bench_3m = ret(bench["close"], LB_3M) if bench is not None and not bench.empty else None
    if bench_3m is None:
        print(f"WARNING: no data for benchmark {a.benchmark} - rs_3m left blank (LEADING needs it)")

    rows, missing, last_days, ix = [], [], [], {}
    for ind, bx in cfg["industry_to_benchmark"].items():
        if bx not in ix:
            d = cut(load_daily(cache, bx))
            if d is None or d.empty:
                ix[bx] = "no cached data" + (f" on/before {asof.date()}" if asof is not None else "")
            else:
                wt = weekly_test(d, rule, per, buf, min_bars, a.completed_week)
                ix[bx] = wt if isinstance(wt, str) else {**wt, **momentum(d, bench_3m), "_last": d.index[-1]}
        res = ix[bx]
        if isinstance(res, str):
            missing.append(f"{ind} ({bx}: {res})")
            continue
        last_days.append(res["_last"])
        members = [m for m in (load_daily(cache, s) for s in by_ind.get(ind, [])) if m is not None and not m.empty]
        row = {"industry": ind, "stocks": len(by_ind.get(ind, [])),
               "index": bx + (" (proxy)" if ind in PROXY.get(bx, set()) else "")
               + (" (broad market)" if bx == "NIFTY500" else ""),
               **{k: v for k, v in res.items() if k != "_last"},
               **flows(members, asof if asof is not None else res["_last"])}
        row["verdict"] = verdict(row)
        rows.append(row)

    if not rows:
        raise SystemExit("no sector index data found in " + str(cache) + " - run scripts/fetch_history.py")
    df = pd.DataFrame(rows)
    order = sorted(range(len(df)), key=lambda i: df["dist%"].iloc[i])   # the filter's score (same rule)
    score = [0.0] * len(df)
    for pos, i in enumerate(order):
        score[i] = round((pos + 1) / len(df), 2)
    df["score"] = score
    comp = sum(w * pct_rank(pd.to_numeric(df[c], errors="coerce")).fillna(0.5) for c, w in WEIGHTS.items())
    df["composite"] = comp.round(2)
    df["_t"] = df["verdict"].map(TIER)
    df["_b"] = df["index"].str.startswith("NIFTY500")      # no own index: listed last
    df = df.sort_values(["_b", "_t", "composite"], ascending=[True, True, False]).drop(columns=["_t", "_b"])
    df = df.reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    day = max(last_days).date()
    vc = df["verdict"].value_counts()
    print(f"Sectors as of {day}  (weekly: {'last completed week' if a.completed_week else 'current week as it stands'}, "
          f"close vs SMA{per}{f' +{buf:g}%' if buf else ''}; rs vs {a.benchmark}"
          + (f" ({bench_3m:+.2f}% over 3M)" if bench_3m is not None else "")
          + f"; accumulation from the industries' own stocks, last {LB_3M} days)")
    print("  ".join(f"{k} {int(vc.get(k, 0))}" for k in TIER) + f"   (weekly-only bullish: "
          f"{int((df['bullish'] == 'YES').sum())} of {len(df)})")
    cols = ["rank", "industry", "stocks", "index", "verdict", "composite", "bullish", "dist%", "streak", "score",
            ">50dma", "ret_3m", "rs_3m", "acc_ratio", "vol_surge", "n_flow", "dist_1w", "dist_4w"]
    with pd.option_context("display.width", 280, "display.max_rows", 100):
        show = df[cols].astype(object)
        print(show.where(show.notna(), "-").to_string(index=False))
    thin = df[df["acc_ratio"].isna()]
    if not thin.empty:
        print(f"\nno accumulation reading (fewer than {MIN_FLOW_STOCKS} stocks with data): "
              + ", ".join(thin["industry"]) + " - composite treats them as middling (0.5)")

    if a.extra:
        ex = []
        for name, key in EXTRA.items():
            d, src = cut(load_daily(cache, name)), "cache"
            if d is None or d.empty:
                try:
                    d, src = cut(fetch_upstox(key, (asof or pd.Timestamp.today()).date())), "upstox"
                except Exception as e:                    # noqa: BLE001
                    ex.append({"index": name, "verdict": f"fetch failed: {e}"})
                    continue
            if d is None or d.empty:
                ex.append({"index": name, "verdict": "no data (cache empty; set UPSTOX_ACCESS_TOKEN to fetch)"})
                continue
            wt = weekly_test(d, rule, per, buf, min_bars, a.completed_week)
            if isinstance(wt, str):
                ex.append({"index": name, "verdict": wt})
                continue
            r = {"index": name, **wt, **momentum(d, bench_3m), "src": src}
            r["verdict"] = verdict(r)                     # no stocks -> no acc_ratio -> never LEADING
            ex.append(r)
        exd = pd.DataFrame(ex)
        print("\nextra indices (no stocks mapped to them - trend and momentum only):")
        ecols = [c for c in ["index", "verdict", "bullish", "dist%", "streak", ">50dma", "ret_3m", "rs_3m", "src"]
                 if c in exd]
        show = exd[ecols].astype(object)
        print(show.where(show.notna(), "-").to_string(index=False))

    stale = [str(t.date()) for t in last_days if t < max(last_days)]
    if stale:
        print(f"\nnote: some indices end before {day} ({', '.join(sorted(set(stale)))}) - re-run fetch_history")
    if missing:
        print("\nskipped: " + "; ".join(missing))
    if mode := cfg.get("mode"):
        print(f"\nsector_regime filter in your config: mode '{mode}', weekly test only"
              + (" - ranking only: 'score' is added to candidates' scores, nothing is blocked" if mode == "rank"
                 else " - entries in sectors with bullish 'no' are BLOCKED"))

    if a.stocks:
        print("\nstocks in LEADING / BULLISH sectors:")
        for _, r in df[df["verdict"].isin(["LEADING", "BULLISH"])].iterrows():
            syms = sorted(by_ind.get(r["industry"], []))
            print(f"  [{r['verdict']}] {r['industry']} ({len(syms)}): {', '.join(syms)}")

    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.csv, index=False)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()