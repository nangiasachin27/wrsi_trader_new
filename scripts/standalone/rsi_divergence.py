"""
RSI divergence scanner (D / W / M) - reads your data_cache; run fetch_history first.

    python scripts/standalone/rsi_divergence.py --symbols TATASTEEL,CHENNPETRO --timeframe D,W,M
    python scripts/standalone/rsi_divergence.py --list nifty500 --timeframe D --show bullish
    python scripts/standalone/rsi_divergence.py --list nifty500 --timeframe D,W --show buy --csv test/div.csv
    python scripts/standalone/rsi_divergence.py --list nifty500 --show bullish --min-delta-pct 15

bearish = price higher high + RSI lower high; bullish = price lower low + RSI higher low
(--bullish-rule highs = price lower high + RSI higher high). Details: trader/core/divergence.py.

--show  all | bullish (a bullish divergence on at least one timeframe, no bearish on any)
            | bearish (on at least one) | none (no divergence at all)
            | buy (no bearish divergence on any timeframe = bullish or none)
--min-delta-pct N  also require the day's delta_pct >= N (same estimate as the screener; needs
            UPSTOX_ACCESS_TOKEN unless cached; one request per stock left after --show).
Settings come from config/filters/rsi_divergence.json. p1/p2 and rsi1/rsi2 are the two swings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = next(p for p in Path(__file__).resolve().parents if (p / "trader").is_dir())
sys.path.insert(0, str(ROOT_DIR))
from trader.core.config import ROOT, load_settings                     # noqa: E402
from trader.core.divergence import detect_all                          # noqa: E402
from trader.core.indicators import rsi                                 # noqa: E402


def wanted(kinds: list[str], show: str) -> bool:
    return {"all": True, "buy": "bearish" not in kinds, "bearish": "bearish" in kinds,
            "bullish": "bullish" in kinds and "bearish" not in kinds,
            "none": set(kinds) == {"none"}}[show]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", help="comma-separated; overrides --list")
    ap.add_argument("--list", default="nifty500", help="universe list")
    ap.add_argument("--timeframe", help="D, W, M or a comma list (default: the config's timeframes)")
    ap.add_argument("--show", default="all", choices=["all", "bullish", "bearish", "none", "buy"])
    ap.add_argument("--date", help="as of YYYY-MM-DD (default: today)")
    ap.add_argument("--bullish-rule", choices=["lows", "highs", "both"])
    ap.add_argument("--min-delta-pct", type=float)
    ap.add_argument("--cache-dir"), ap.add_argument("--csv")
    a = ap.parse_args()

    s = load_settings()
    cfg = dict(s.filters.get("rsi_divergence") or {})
    if a.bullish_rule:
        cfg["bullish_rule"] = a.bullish_rule
    tfs = [t.strip().upper() for t in a.timeframe.split(",")] if a.timeframe else cfg.get("timeframes", ["D"])
    if set(tfs) - {"D", "W", "M"}:
        raise SystemExit(f"--timeframe {a.timeframe}: use D, W, M")
    syms = [x.strip().upper() for x in a.symbols.split(",")] if a.symbols else s.universe["lists"][a.list]
    asof = pd.Timestamp(a.date) if a.date else pd.Timestamp.today().normalize()
    cache = Path(a.cache_dir) if a.cache_dir else ROOT / s.system["paths"]["cache_dir"]

    rows, missing = [], []
    for sym in syms:
        f = cache / f"{sym}.csv"
        d = pd.read_csv(f, parse_dates=["date"], index_col="date").sort_index().loc[:asof] if f.exists() else None
        if d is None or d.empty:
            missing.append(sym)
            continue
        res = detect_all(d, tfs, cfg)
        if not wanted([x.kind for x in res.values()], a.show):
            continue
        row = {"symbol": sym, "last_bar": d.index[-1].date(), "close": round(float(d["close"].iloc[-1]), 2),
               "rsi_D": round(float(rsi(d["close"], 14).iloc[-1]), 1)}
        for t, x in res.items():
            row[t] = x.kind if x.enough_data else "no data"
            row[f"{t}_swings"] = "-" if x.kind == "none" else f"{x.date1} -> {x.date2}"
            row[f"{t}_price"] = "-" if x.kind == "none" else f"{x.price1:g} -> {x.price2:g}"
            row[f"{t}_rsi"] = "-" if x.kind == "none" else f"{x.rsi1:g} -> {x.rsi2:g}"
        rows.append(row)
    n = len(rows)
    if a.min_delta_pct is not None and rows:
        from trader.screener import make_delta_source
        src = make_delta_source(s)
        if src is None:
            raise SystemExit("--min-delta-pct needs UPSTOX_ACCESS_TOKEN")
        for r in rows:
            v = src.get(r["symbol"], r["last_bar"])
            r["delta_pct"] = v["delta_pct"] if v else None
        nod = [r["symbol"] for r in rows if r["delta_pct"] is None]
        rows = [r for r in rows if r["delta_pct"] is not None and r["delta_pct"] >= a.min_delta_pct]
        print(f"delta_pct >= {a.min_delta_pct:g}: kept {len(rows)} of {n}"
              + (f"; no delta value for {len(nod)}: {', '.join(nod[:15])}" if nod else ""))

    print(f"RSI divergence as of {asof.date()}, timeframes {','.join(tfs)}, show={a.show}: "
          f"{len(rows)} of {len(syms)} stocks")
    out = pd.DataFrame(rows)
    if not out.empty:
        old = out[out["last_bar"] < out["last_bar"].max()]
        with pd.option_context("display.width", 260, "display.max_columns", 40):
            print(out.to_string(index=False))
        if len(old):
            print(f"\nnote: {len(old)} stock(s) have older data than {out['last_bar'].max()}: "
                  f"{', '.join(old['symbol'][:15])}")
    if missing:
        print(f"\nno cached data for {len(missing)}: {', '.join(missing[:15])}")
    if a.csv and not out.empty:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.csv, index=False)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
