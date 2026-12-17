"""
Bullish sectors - the same test your system's sector_regime filter uses, as a standalone report.

For every industry in config/filters/sector_regime.json's industry_to_benchmark:
  bullish  = the sector index's weekly close > its weekly SMA20 (x (1 + buffer_pct/100))
  distance = (weekly close / weekly SMA20 - 1) x 100
  score    = cross-sectional percentile of that distance among all industries that day
             (exactly what the filter adds to a candidate's ranking score in "rank" mode)
Weekly = W-FRI candles; mid-week the current, unfinished week counts (as in the system) unless
--completed-week. Reads only the cached daily CSVs and the config files - needs pandas, nothing
from the trader package. Run fetch_history first so the sector indices are up to date.

    python standalone/scripts/bullish_sectors.py                     # latest cached day
    python standalone/scripts/bullish_sectors.py --date 2026-12-11
    python standalone/scripts/bullish_sectors.py --completed-week    # last finished Friday bar
    python standalone/scripts/bullish_sectors.py --stocks            # + the stocks in each bullish sector
    python standalone/scripts/bullish_sectors.py --csv test/sectors.csv

Columns:
  rank      1 = strongest sector today (highest distance above its SMA20)
  industry  NSE industry label (config/sector_map.json)       stocks  how many symbols map to it
  index     the sector index used (proxy) = a stand-in index, not the industry's own
  close / sma20 / dist%   weekly close, weekly SMA20, % above (+) or below (-) it
  score     the percentile the sector_regime filter uses for ranking (1.00 = best)
  bullish   YES = weekly close above the SMA20
  streak    consecutive weekly closes on the current side of the SMA (+5 = 5 weeks above,
            -3 = 3 weeks below) - a small + number means it only just turned bullish
  dist_1w / dist_4w   the distance one and four weeks ago, to see which way it is moving
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROXY = {"NIFTY INFRA": {"Capital Goods", "Construction", "Construction Materials"},
         "NIFTY ENERGY": {"Power"},
         "NIFTY SERV SECTOR": {"Services", "Telecommunication", "Consumer Services"}}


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


def weekly(daily: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return daily.resample(rule).agg(agg).dropna(subset=["close"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="as of YYYY-MM-DD (default: latest cached bar of the sector indices)")
    ap.add_argument("--completed-week", action="store_true", help="use the last finished W-FRI week only")
    ap.add_argument("--stocks", action="store_true", help="also list the stocks in each bullish sector")
    ap.add_argument("--list", default=None, help="with --stocks: only symbols in this universe list, e.g. nifty500")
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
    n_per_ind = pd.Series(smap).value_counts() if smap else pd.Series(dtype=int)

    rule, per = cfg.get("timeframe_rule", "W-FRI"), int(cfg.get("sma_period", 20))
    buf, min_bars = float(cfg.get("buffer_pct", 0.0)), int(cfg.get("min_bars", 30))
    asof = pd.Timestamp(a.date) if a.date else None

    rows, missing, last_days = [], [], []
    for ind, bench in cfg["industry_to_benchmark"].items():
        d = load_daily(cache, bench)
        if d is None or d.empty:
            missing.append(f"{ind} ({bench})")
            continue
        if asof is not None:
            d = d.loc[:asof]
        if d.empty:
            missing.append(f"{ind} ({bench}: nothing on/before {asof.date()})")
            continue
        last_days.append(d.index[-1])
        w = weekly(d, rule)
        if a.completed_week and len(w) and w.index[-1] > d.index[-1].normalize():
            w = w.iloc[:-1]                                   # drop the unfinished week
        if len(w) < min_bars:
            missing.append(f"{ind} ({bench}: only {len(w)} weekly bars, need {min_bars})")
            continue
        sma = w["close"].rolling(per).mean()
        dist = (w["close"] / sma - 1) * 100
        above = w["close"] > sma * (1 + buf / 100)
        side, streak = bool(above.iloc[-1]), 0
        for v in above.iloc[::-1]:
            if bool(v) != side or pd.isna(v):
                break
            streak += 1
        rows.append({"industry": ind, "stocks": int(n_per_ind.get(ind, 0)),
                     "index": bench + (" (proxy)" if ind in PROXY.get(bench, set()) else "")
                     + (" (broad market)" if bench == "NIFTY500" else ""),
                     "close": round(float(w["close"].iloc[-1]), 2), "sma20": round(float(sma.iloc[-1]), 2),
                     "dist%": round(float(dist.iloc[-1]), 2),
                     "bullish": "YES" if side else "no", "streak": streak if side else -streak,
                     "dist_1w": round(float(dist.iloc[-2]), 2) if len(dist) > 1 else None,
                     "dist_4w": round(float(dist.iloc[-5]), 2) if len(dist) > 4 else None,
                     "week": w.index[-1].date()})

    if not rows:
        raise SystemExit("no sector index data found in " + str(cache) + " - run scripts/fetch_history.py")
    df = pd.DataFrame(rows)
    # the filter's ranking score: percentile of the distance across industries (same order rule)
    order = sorted(range(len(df)), key=lambda i: df["dist%"].iloc[i])
    score = [0.0] * len(df)
    for pos, i in enumerate(order):
        score[i] = round((pos + 1) / len(df), 2)
    df["score"] = score
    df = df.sort_values("dist%", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    day = max(last_days).date()
    nb = int((df["bullish"] == "YES").sum())
    print(f"Sectors as of {day}  ({'last completed week' if a.completed_week else 'current week as it stands'}; "
          f"weekly close vs weekly SMA{per}{f', buffer {buf:g}%' if buf else ''})")
    print(f"{nb} of {len(df)} sectors bullish")
    cols = ["rank", "industry", "stocks", "index", "close", "sma20", "dist%", "score", "bullish", "streak",
            "dist_1w", "dist_4w"]
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(df[cols].to_string(index=False))
    stale = [str(t.date()) for t in last_days if t < max(last_days)]
    if stale:
        print(f"\nnote: some indices end before {day} ({', '.join(sorted(set(stale)))}) - re-run fetch_history")
    if missing:
        print("\nskipped: " + "; ".join(missing))
    if mode := cfg.get("mode"):
        print(f"\nsector_regime mode in your config: '{mode}'"
              + (" - ranking only: 'score' is added to candidates' scores, nothing is blocked" if mode == "rank"
                 else " - entries in sectors marked 'no' are BLOCKED"))

    if a.stocks:
        by_ind: dict[str, list[str]] = {}
        for s, ind in smap.items():
            by_ind.setdefault(ind, []).append(s)
        print("\nstocks in bullish sectors:")
        for _, r in df[df["bullish"] == "YES"].iterrows():
            syms = sorted(by_ind.get(r["industry"], []))
            print(f"  {r['industry']} ({len(syms)}): {', '.join(syms)}")

    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.csv, index=False)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()