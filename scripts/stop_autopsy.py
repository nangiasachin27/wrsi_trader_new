"""
Stop-loss autopsy for gfs / gfs_cip / agfs backtest runs: every trade that ended on the INITIAL
stop, with the setup re-created from the cached data, so you can open each one on a chart.

    python scripts/stop_autopsy.py state/regression_2021-01-01_2026-11-30_pit_gfs
    python scripts/stop_autopsy.py <run dir> --min-stop-pct 5 --top 40
    python scripts/stop_autopsy.py <run dir> --sort mfe          # the ones that nearly made it
    python scripts/stop_autopsy.py <run dir> --csv test/gfs_stops.csv   # all rows, all columns

For each stopped trade the alert day (the session before entry) is re-run through the strategy
with today's config, which gives back the stop, where it came from (alert candle low or an earlier
swing low), target 1, the pattern and the three RSIs. Then from the price data:
  stop_pct     how far the stop was below the entry fill (the "too deep" measure)
  src          alert = the alert candle's low was the stop; swing = an earlier swing low was lower
  swing_gap%   how much deeper the swing low made the stop than the alert low (0 when src=alert)
  tgt_pct      how far target 1 (swing high) was above the entry; '-' = RSI-60 target only
  mfe_pct      best high reached between entry and exit, % above entry
  to_tgt%      how much of the way to the swing-high target that best high got
  rsi_hi       highest daily RSI between entry and exit (target 1 also fires at 60)
  exit_gap%    exit fill vs the stop: negative = the next open gapped below the stop
  R            loss in units of the planned risk (qty x (entry - stop)); below -1 = gap/slippage
"not reproduced" means the cached data or config changed since the run.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trader.core.calendar import TradingCalendar
from trader.core.config import ROOT, load_settings
from trader.core.indicators import rsi
from trader.data.historical import load_csv_dir
from trader.strategies.base import SymbolContext, build_strategy

SRC = re.compile(r"stop ([\d.]+) \((swing low|alert low)\)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="backtest output folder with trade_log.csv")
    ap.add_argument("--min-stop-pct", type=float, default=0.0, help="only stops at least this deep")
    ap.add_argument("--sort", choices=["stop", "loss", "mfe", "date"], default="stop")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--csv", help="write every stopped trade with all columns here")
    ap.add_argument("--data-dir")
    a = ap.parse_args()

    tl = pd.read_csv(Path(a.run) / "trade_log.csv", parse_dates=["entry_date", "exit_date"])
    stops = tl[tl["exit_reason"].astype(str).str.contains("below the stop")
               & ~tl["exit_reason"].astype(str).str.contains("trailing")].copy()
    if stops.empty:
        raise SystemExit("no initial-stop exits in this run")
    s = load_settings()
    strategies = {n: build_strategy(n, s.strategies[n]) for n in stops["strategy"].dropna().unique()}
    data = load_csv_dir(a.data_dir or ROOT / s.system["paths"]["cache_dir"])

    rows = []
    for t in stops.itertuples():
        d = data.get(t.symbol)
        base = {"symbol": t.symbol, "strategy": t.strategy, "entry": t.entry_date.date(),
                "exit": t.exit_date.date(), "days": t.holding_days, "entry_px": round(t.avg_cost, 2),
                "exit_px": round(t.exit_price, 2), "loss": round(t.pnl)}
        if d is None or t.entry_date not in d.index:
            rows.append({**base, "note": "no cached data"})
            continue
        i = d.index.get_loc(t.entry_date)
        alert_day = d.index[i - 1]
        hist = d.loc[:alert_day]
        cal = TradingCalendar(set(), trading_days=[x.date() for x in d.index])
        sig = strategies[t.strategy].entry_signal(SymbolContext(t.symbol, hist, alert_day.date(), cal))
        if sig is None:
            rows.append({**base, "alert": alert_day.date(), "note": "not reproduced"})
            continue
        m = SRC.search(sig.reason)
        src = "swing" if m and m.group(2) == "swing low" else "alert"
        alert_low = float(hist["low"].iloc[-1])
        stop, entry = float(sig.stop), float(t.avg_cost)
        target = sig.meta.get("target")
        held = d.loc[t.entry_date:t.exit_date]
        mfe = float(held["high"].max())
        r = rsi(d["close"].loc[:t.exit_date].iloc[-760:], 14).loc[t.entry_date:t.exit_date]
        qty = t.qty + getattr(t, "partial_qty", 0)
        risk = qty * (entry - stop)
        rows.append({
            **base, "alert": alert_day.date(), "pattern": "+".join(sig.meta.get("patterns", [])),
            "m_rsi": sig.meta.get("monthly_rsi"), "w_rsi": sig.meta.get("weekly_rsi"),
            "d_rsi": sig.meta.get("daily_rsi"), "alert_low": round(alert_low, 2), "stop": round(stop, 2),
            "src": src, "stop_pct": round((entry - stop) / entry * 100, 2),
            "swing_gap%": round((alert_low - stop) / alert_low * 100, 2) if src == "swing" else 0.0,
            "target": round(target, 2) if target else None,
            "tgt_pct": round((target - entry) / entry * 100, 2) if target else None,
            "mfe_pct": round((mfe - entry) / entry * 100, 2),
            "to_tgt%": round((mfe - entry) / (target - entry) * 100) if target and target > entry else None,
            "rsi_hi": round(float(r.max()), 1) if len(r) else None,
            "exit_gap%": round((t.exit_price - stop) / stop * 100, 2),
            "R": round(t.pnl / risk, 2) if risk > 0 else None,
            "gap_open%": round((float(d["open"].iloc[i]) / float(hist["high"].iloc[-1]) - 1) * 100, 2),
            "note": "",
        })

    df = pd.DataFrame(rows)
    ok = df[df["note"] == ""].copy() if "note" in df else df
    bad = len(df) - len(ok)
    ok = ok[ok["stop_pct"] >= a.min_stop_pct]
    key = {"stop": ("stop_pct", False), "loss": ("loss", True), "mfe": ("mfe_pct", False),
           "date": ("entry", False)}[a.sort]
    ok = ok.sort_values(key[0], ascending=key[1])

    n = len(df)
    print(f"{Path(a.run).name}: {n} initial-stop exits ({bad} could not be re-created)")
    if len(ok):
        print(f"  stop depth: median {ok['stop_pct'].median():.1f}%, "
              f"{(ok['stop_pct'] >= 5).mean() * 100:.0f}% of them >= 5%, "
              f"{(ok['stop_pct'] >= 8).mean() * 100:.0f}% >= 8%")
        print(f"  stop came from: alert low {(ok['src'] == 'alert').sum()}, earlier swing low "
              f"{(ok['src'] == 'swing').sum()} (median extra depth {ok.loc[ok['src'] == 'swing', 'swing_gap%'].median():.1f}%)")
        print(f"  before stopping: median best gain {ok['mfe_pct'].median():.1f}%; "
              f"{(ok['mfe_pct'] <= 0.5).mean() * 100:.0f}% never got 0.5% above entry; "
              f"{(ok['to_tgt%'] >= 50).sum()} got at least halfway to the swing-high target")
        print(f"  exit fills: median {ok['exit_gap%'].median():.1f}% vs the stop; median R {ok['R'].median():.2f}; "
              f"{(ok['R'] < -1.2).sum()} lost more than 1.2R")
        cols = ["symbol", "alert", "entry", "exit", "days", "pattern", "entry_px", "stop", "src", "stop_pct",
                "swing_gap%", "tgt_pct", "mfe_pct", "to_tgt%", "rsi_hi", "exit_gap%", "R", "loss"]
        print(f"\nsorted by {a.sort}, showing {min(a.top, len(ok))} of {len(ok)}"
              f"{f' with stop >= {a.min_stop_pct:g}%' if a.min_stop_pct else ''}:")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(ok[cols].head(a.top).to_string(index=False, na_rep="-"))
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.csv, index=False)
        print(f"\nall {n} rows -> {a.csv}")


if __name__ == "__main__":
    main()
