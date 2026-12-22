"""
Why does gfs / gfs_cip / agfs find nothing? Counts how many stocks survive each entry rule, in
order, for each day in a window, using the strategy's own config (or overrides), from the cache.

    python scripts/gfs_funnel.py                                  # gfs, last 10 sessions
    python scripts/gfs_funnel.py --strategy agfs --days 20
    python scripts/gfs_funnel.py --below 5 --above 5              # try a 35-45 band
    python scripts/gfs_funnel.py --weekly-min 55 --monthly-min 60 --show 15
    python scripts/gfs_funnel.py --end 2026-12-04 --days 60
    python scripts/gfs_funnel.py --symbols DIVISLAB --end 2026-10-28 --days 6 --show 10
    python scripts/gfs_funnel.py --htf-completed                  # weekly/monthly RSI of the last
                                                                  # COMPLETED week/month (analysis only)

Stages (cumulative, the same order and rules as trader/strategies/gfs.py):
    data       enough daily/weekly/monthly history
    monthly    monthly RSI14 >= monthly_rsi_min (current month included)
    weekly     weekly RSI14 >= weekly_rsi_min (current week included)
    rsi_band   lowest daily RSI of the last touch_bars sessions in [level - below, level + above]
    turn_up    today's daily RSI > yesterday's
    alert      alert_mode "up_close": today's close > yesterday's (green or red; shown in the
               pattern column); "patterns": today is one of entry.patterns
    cip        gfs_cip only: change-of-polarity retest
    stop_cap   stop within max_stop_pct of the close
    min_rr     reward to the swing high >= min_rr x risk, from the alert high (no swing high above =
               passes, target becomes min_rr x risk); the strategy re-checks at the actual open.
               With rr_mode "target" nothing is removed here: a short R:R shows as "1.11 -> 2R"
--show N lists up to N stocks that passed everything up to rsi_band (the near misses), with
the rule that stopped them.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trader.core.config import ROOT, load_settings
from trader.core.indicators import resample_ohlc, rsi
from trader.core.price_action import PriceAction
from trader.data.historical import load_csv_dir
from trader.strategies.gfs import _last_swing

STAGES = ["data", "monthly", "weekly", "rsi_band", "turn_up", "alert", "cip", "stop_cap", "min_rr"]


def evaluate(d: pd.DataFrame, e: dict, level: float, need_cip: bool, asof,
             htf_completed: bool = False, full: pd.DataFrame | None = None,
             x: dict | None = None) -> tuple[str, dict]:
    """Returns (first failed stage or 'PASS', values)."""
    p = e.get("rsi_period", 14)
    v: dict = {}
    if len(d) < e["min_bars"]:
        return "data", v
    w, m = resample_ohlc(d, "W-FRI"), resample_ohlc(d, "ME")
    if htf_completed:
        t = d.index[-1]
        later = full.index[full.index > t] if full is not None else pd.DatetimeIndex([])
        nxt = later[0] if len(later) else None
        # the current week/month is finished only if the next bar is in a new week/month
        # (the latest cached day is treated as unfinished)
        if nxt is None or nxt.to_period("W-FRI") == t.to_period("W-FRI"):
            w = w.iloc[:-1]
        if nxt is None or nxt.to_period("M") == t.to_period("M"):
            m = m.iloc[:-1]
    if len(w) < e["min_weekly_bars"] or len(m) < e["min_monthly_bars"]:
        return "data", v
    v["m_rsi"] = round(float(rsi(m["close"], p).iloc[-1]), 1)
    if not v["m_rsi"] >= e["monthly_rsi_min"]:
        return "monthly", v
    v["w_rsi"] = round(float(rsi(w["close"], p).iloc[-1]), 1)
    if not v["w_rsi"] >= e["weekly_rsi_min"]:
        return "weekly", v
    r = rsi(d["close"].iloc[-e.get("rsi_window", 750):], p).to_numpy(dtype=float)
    v["d_rsi"] = round(float(r[-1]), 1)
    v["d_rsi_low3"] = round(float(np.nanmin(r[-e["touch_bars"]:])), 1)
    v["_low"] = v["d_rsi_low3"]
    if not (level - e["below"] <= v["d_rsi_low3"] <= level + e["above"]):
        return "rsi_band", v
    if not r[-1] > r[-2]:
        return "turn_up", v
    if e.get("alert_mode", "patterns") == "up_close":
        if not d["close"].iloc[-1] > d["close"].iloc[-2]:
            return "alert", v
        pats = ["up_close", "green" if d["close"].iloc[-1] > d["open"].iloc[-1] else "red"]
    else:
        pats = PriceAction.bullish_alert(d, names=tuple(e["patterns"]))
        if not pats:
            return "alert", v
    v["pattern"] = "+".join(pats)
    if need_cip:
        from trader.core.fractal_levels import zones_build
        zb = zones_build(d, "daily", asof)
        ev = None if isinstance(zb, str) else PriceAction.change_of_polarity(
            d, [z for z in zb.zones if z.valid], direction="up", max_age=e["cip_max_age"],
            min_move_atr=e["cip_min_move_atr"], retest_tol_atr=e["cip_retest_tol_atr"], atr_period=14)
        if ev is None:
            return "cip", v
    lo, px = float(d["low"].iloc[-1]), float(d["close"].iloc[-1])
    sw = _last_swing(d["low"].to_numpy(dtype=float), e["swing_k"], "low", len(d) - 1, e["swing_lookback"])
    stop = min(lo, sw[1]) if sw else lo
    v["stop_pct"] = round((px - stop) / px * 100, 1)
    if v["stop_pct"] > e["max_stop_pct"]:
        return "stop_cap", v
    min_rr = float(e.get("min_rr") or 0)
    if min_rr:
        hi = float(d["high"].iloc[-1])
        sh = _last_swing(d["high"].to_numpy(dtype=float), e["swing_k"], "high", len(d) - 1,
                         (x or {}).get("target_lookback", 60), above=hi)
        if sh and hi > stop:
            v["rr"] = round((sh[1] - hi) / (hi - stop), 2)
            if v["rr"] < min_rr:
                if e.get("rr_mode", "filter") == "target":
                    v["rr"] = f"{v['rr']} -> {min_rr:g}R"
                else:
                    return "min_rr", v
        else:
            v["rr"] = "new high"
    return "PASS", v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=["gfs", "gfs_cip", "agfs"], default="gfs")
    ap.add_argument("--end", help="last date (default: latest cached bar)")
    ap.add_argument("--days", type=int, default=10, help="sessions to test, ending at --end")
    ap.add_argument("--list", default="nifty500")
    ap.add_argument("--symbols", help="comma list instead of --list (with --show, every stock-day is listed)")
    ap.add_argument("--data-dir")
    ap.add_argument("--below", type=float), ap.add_argument("--above", type=float)
    ap.add_argument("--level", type=float), ap.add_argument("--touch-bars", type=int)
    ap.add_argument("--weekly-min", type=float), ap.add_argument("--monthly-min", type=float)
    ap.add_argument("--min-rr", type=float, help="override entry.min_rr (0 = off)")
    ap.add_argument("--alert-mode", choices=["up_close", "patterns"], help="override entry.alert_mode")
    ap.add_argument("--rr-mode", choices=["filter", "target"], help="override entry.rr_mode")
    ap.add_argument("--show", type=int, default=10, help="near misses to list (passed rsi_band)")
    ap.add_argument("--htf-completed", action="store_true",
                    help="judge weekly/monthly RSI on the last completed week/month (analysis only)")
    a = ap.parse_args()

    s = load_settings()
    e = dict(s.strategies[a.strategy]["entry"])
    for k, attr in (("below", "below"), ("above", "above"), ("touch_bars", "touch_bars"),
                    ("weekly_rsi_min", "weekly_min"), ("monthly_rsi_min", "monthly_min"), ("min_rr", "min_rr"),
                    ("alert_mode", "alert_mode"), ("rr_mode", "rr_mode")):
        if getattr(a, attr) is not None:
            e[k] = getattr(a, attr)
    level = a.level if a.level is not None else float(e.get("daily_rsi_level", 60.0 if a.strategy == "agfs" else 40.0))
    need_cip = a.strategy == "gfs_cip"

    data = load_csv_dir(a.data_dir or ROOT / s.system["paths"]["cache_dir"])
    wanted = [x.strip().upper() for x in a.symbols.split(",")] if a.symbols else s.universe["lists"][a.list]
    syms = [x for x in wanted if x in data]
    if not syms:
        raise SystemExit("no cached data for this list - run scripts/fetch_history.py")
    end = pd.Timestamp(a.end) if a.end else max(data[x].index[-1] for x in syms)
    days = sorted({t for x in syms for t in data[x].index[-(a.days + 40):] if t <= end})[-a.days:]

    print(f"{a.strategy}: level {level:g} band [{level - e['below']:g}, {level + e['above']:g}] over "
          f"{e['touch_bars']} bars, weekly >= {e['weekly_rsi_min']:g}, monthly >= {e['monthly_rsi_min']:g}, "
          f"min R:R {float(e.get('min_rr') or 0):g} ({e.get('rr_mode', 'filter')}), alert {e.get('alert_mode', 'patterns')}; "
          f"{len(syms)} stocks, {len(days)} sessions {days[0].date()} -> {days[-1].date()}"
          f"{'; weekly/monthly = last COMPLETED bar' if a.htf_completed else ''}")
    stages = [x for x in STAGES if (need_cip or x != "cip") and (float(e.get("min_rr") or 0) or x != "min_rr")]
    rows, near, closest = [], [], []
    for t in days:
        fail = Counter()
        for sym in syms:
            d = data[sym].loc[:t]
            if not len(d) or d.index[-1] != t:
                fail["data"] += 1
                continue
            res, v = evaluate(d, e, level, need_cip, t.date(), a.htf_completed, data[sym],
                              s.strategies[a.strategy]["exit"])
            fail[res] += 1
            if "_low" in v:
                closest.append({"date": str(t.date()), "symbol": sym, "m_rsi": v["m_rsi"], "w_rsi": v["w_rsi"],
                                "d_rsi_low3": v["_low"], "d_rsi": v["d_rsi"]})
            v.pop("_low", None)
            if a.symbols or res not in ("data", "monthly", "weekly", "rsi_band"):
                near.append({"date": str(t.date()), "symbol": sym, "stopped_at": res, **v})
        left, row = len(syms), {"date": str(t.date())}
        for st in stages:
            left -= fail[st]
            row[st] = left
        rows.append(row)
    print("\nstocks still in after each rule (cumulative):")
    print(pd.DataFrame(rows).to_string(index=False))
    if near:
        nm = pd.DataFrame(near)
        print(f"\n{'every stock-day' if a.symbols else 'near misses (passed monthly, weekly and the RSI band)'} - {len(nm)} stock-days, "
              f"showing the latest {min(a.show, len(nm))}:")
        print(nm.sort_values("date", ascending=False).head(a.show).to_string(index=False))
    else:
        print("\nno stock-day passed monthly + weekly + the RSI band in this window")
    if closest:
        c = pd.DataFrame(closest).sort_values("d_rsi_low3").drop_duplicates("symbol").head(a.show)
        print(f"\nlowest daily RSI (last {e['touch_bars']} bars) among stocks that passed monthly + weekly - "
              f"how close they came to the {level - e['below']:g}-{level + e['above']:g} band:")
        print(c.to_string(index=False))


if __name__ == "__main__":
    main()