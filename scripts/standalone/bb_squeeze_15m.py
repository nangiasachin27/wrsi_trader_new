"""
Bollinger Band squeeze scanner on the 15-minute chart - standalone (needs only requests, pandas,
numpy; does not import the trader package).

Lists the stocks in a universe list whose 15-min Bollinger Bands are in a squeeze right now.

    set UPSTOX_ACCESS_TOKEN=...            (PowerShell: $env:UPSTOX_ACCESS_TOKEN = "...")
    python scripts/standalone/bb_squeeze_15m.py                       # nifty500, TTM squeeze
    python scripts/standalone/bb_squeeze_15m.py --mode bandwidth      # narrowest-band squeeze
    python scripts/standalone/bb_squeeze_15m.py --mode both --min-bars 4 --csv test/squeeze.csv
    python scripts/standalone/bb_squeeze_15m.py --symbols RELIANCE,TCS --show-all
    python scripts/standalone/bb_squeeze_15m.py --fired               # squeezes that just released

Two squeeze definitions (--mode):
  ttm        (default) Bollinger Bands (20, 2) fully inside the Keltner Channel (20, 1.5) - the
             TTM squeeze. --kc-style lazybear (default) builds the channel like TradingView's
             "Squeeze Momentum Indicator [LazyBear]": SMA20 +- 1.5 x SMA20 of the true range;
             --kc-style ttm uses John Carter's EMA20 +- 1.5 x ATR20.
  bandwidth  BB width (upper - lower) / middle is in the lowest --bw-pct % of its own last
             --bw-lookback 15-min bars (default: lowest 10% of the last 125 bars = ~5 sessions).
  both       must satisfy both.
Columns:
  close       last completed 15-min close
  bw%         Bollinger bandwidth now, % of the middle band
  bw_rank     % of the previous --bw-lookback bars that were narrower than now (0 = narrowest)
  on_bars     consecutive 15-min bars the squeeze has been on (longer = more coiled)
  mom         TTM momentum (linear-regression value of close minus the Donchian/SMA midline):
              + = price leaning up inside the squeeze, - = leaning down
  mom_dir     rising / falling versus the previous bar
  fired       squeeze was on the previous bar and is off on the last bar (it just released)
  last_bar    time of the last completed 15-min bar used

Data: Upstox V3 historical candles (minutes/15) for the past --days calendar days, plus today's
candles from the V3 intraday endpoint. By default only COMPLETED 15-min bars are used (a bar that
started less than 15 minutes ago is dropped while the market is open); --include-forming keeps it.
Rate-limited (--rate requests/second, default 7) to stay under Upstox's per-minute limits:
~500 stocks x 2 calls take about 2.5 minutes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))
BASE = "https://api.upstox.com"
ROOT = Path(__file__).resolve().parents[2]          # repo root (scripts/standalone/ -> ../..)


# ---- data ------------------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, per_sec: float):
        self.gap, self.lock, self.next = 1.0 / per_sec, threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


class Upstox:
    def __init__(self, token: str, per_sec: float, retries: int = 4):
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/json", "Authorization": f"Bearer {token}"})
        self.rl, self.retries = RateLimiter(per_sec), retries

    def _get(self, url: str) -> list:
        for attempt in range(self.retries):
            self.rl.wait()
            try:
                r = self.s.get(url, timeout=20)
            except requests.RequestException:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                raise SystemExit(f"Upstox rejected the token ({r.status_code}) - set a valid "
                                 f"UPSTOX_ACCESS_TOKEN (the 1-year Analytics Token works). {r.text[:150]}")
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code >= 400:
                return []                                  # bad key / no data: skip this stock
            return r.json().get("data", {}).get("candles", [])
        return []

    def candles_15m(self, key: str, days: int, today: date, with_today: bool) -> pd.DataFrame:
        k = quote(key, safe="")
        frm = today - timedelta(days=days)
        rows = self._get(f"{BASE}/v3/historical-candle/{k}/minutes/15/{today:%Y-%m-%d}/{frm:%Y-%m-%d}")
        if with_today:
            rows += self._get(f"{BASE}/v3/historical-candle/intraday/{k}/minutes/15")
        return to_frame(rows)


def to_frame(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame([r[:6] for r in rows], columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    return df.drop_duplicates("ts").set_index("ts").sort_index().astype(float)


def completed_only(df: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Drop a 15-min bar that has not finished yet (start + 15 min > now)."""
    if df.empty:
        return df
    cutoff = pd.Timestamp(now.astimezone(IST).replace(tzinfo=None)) - pd.Timedelta(minutes=15)
    return df[df.index <= cutoff]


# ---- indicators -----------------------------------------------------------------------------
def atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def linreg_last(y: np.ndarray) -> float:
    """Value of the least-squares line at the last point (TradingView linreg(src, n, 0))."""
    x = np.arange(len(y), dtype=float)
    b, a = np.polyfit(x, y, 1)
    return float(a + b * x[-1])


def squeeze_table(df: pd.DataFrame, a) -> dict | None:
    n = a.bb_len
    need = max(n, a.kc_len) + max(a.bw_lookback, n) + 2
    if len(df) < need:
        return None
    c = df["close"]
    mid = c.rolling(n).mean()
    sd = c.rolling(n).std(ddof=0)                       # TradingView's stdev is the population one
    up, lo = mid + a.bb_mult * sd, mid - a.bb_mult * sd
    bw = (up - lo) / mid * 100.0

    if a.kc_style == "lazybear":                        # TradingView "Squeeze Momentum" (LazyBear)
        kc_mid = c.rolling(a.kc_len).mean()
        pc = c.shift()
        tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
        rng = tr.rolling(a.kc_len).mean()
    else:                                               # John Carter's TTM: EMA +- ATR
        kc_mid = c.ewm(span=a.kc_len, adjust=False).mean()
        rng = atr(df, a.kc_len)
    kc_up, kc_lo = kc_mid + a.kc_mult * rng, kc_mid - a.kc_mult * rng
    ttm_on = (up < kc_up) & (lo > kc_lo)

    hist = bw.iloc[-a.bw_lookback - 1:-1]
    rank = float((hist < bw.iloc[-1]).mean() * 100.0)  # % of the previous bars narrower than now
    bw_on = bw.rolling(a.bw_lookback + 1).apply(lambda w: (w[:-1] < w[-1]).mean() * 100.0 <= a.bw_pct,
                                               raw=True) > 0

    on = {"ttm": ttm_on, "bandwidth": bw_on, "both": ttm_on & bw_on}[a.mode]
    on = on.fillna(False).astype(bool)
    run = 0
    for v in on.to_numpy()[::-1]:
        if not v:
            break
        run += 1

    # TTM momentum: linreg(close - avg(avg(highest high, lowest low), SMA), len, 0)
    hh, ll = df["high"].rolling(a.kc_len).max(), df["low"].rolling(a.kc_len).min()
    base = c - ((hh + ll) / 2 + c.rolling(a.kc_len).mean()) / 2
    vals = base.to_numpy()
    mom_now = linreg_last(vals[-a.kc_len:])
    mom_prev = linreg_last(vals[-a.kc_len - 1:-1])
    return {
        "close": round(float(c.iloc[-1]), 2), "bw%": round(float(bw.iloc[-1]), 2), "bw_rank": round(rank, 1),
        "squeeze": bool(on.iloc[-1]), "on_bars": run, "fired": bool(on.iloc[-2] and not on.iloc[-1]),
        "mom": round(mom_now, 2), "mom_dir": "rising" if mom_now > mom_prev else "falling",
        "last_bar": df.index[-1].strftime("%d-%b %H:%M"),
    }


# ---- universe -------------------------------------------------------------------------------
def load_universe(path: Path, list_name: str, symbols: str | None) -> dict[str, str]:
    u = json.loads(path.read_text())
    inst = u["instruments"]
    names = [s.strip().upper() for s in symbols.split(",")] if symbols else u["lists"][list_name]
    missing = [s for s in names if s not in inst]
    if missing:
        print(f"no instrument key for: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    return {s: inst[s] for s in names if s in inst}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", default="nifty500", help="list name in the universe file")
    ap.add_argument("--symbols", help="comma list instead of --list")
    ap.add_argument("--universe", default=str(ROOT / "config" / "universe.json"))
    ap.add_argument("--mode", choices=["ttm", "bandwidth", "both"], default="ttm")
    ap.add_argument("--bb-len", type=int, default=20), ap.add_argument("--bb-mult", type=float, default=2.0)
    ap.add_argument("--kc-len", type=int, default=20), ap.add_argument("--kc-mult", type=float, default=1.5)
    ap.add_argument("--kc-style", choices=["lazybear", "ttm"], default="lazybear",
                    help="Keltner basis: lazybear = SMA +- SMA(true range) (TradingView 'Squeeze Momentum'); "
                         "ttm = EMA +- ATR (John Carter)")
    ap.add_argument("--bw-lookback", type=int, default=125, help="bars for the bandwidth rank (~25 per session)")
    ap.add_argument("--bw-pct", type=float, default=10.0, help="bandwidth mode: lowest X%% of the lookback")
    ap.add_argument("--min-bars", type=int, default=1, help="squeeze on for at least this many bars")
    ap.add_argument("--fired", action="store_true", help="list squeezes that released on the last bar instead")
    ap.add_argument("--show-all", action="store_true", help="print every stock, squeeze or not")
    ap.add_argument("--days", type=int, default=20, help="calendar days of 15-min history to fetch (max ~30)")
    ap.add_argument("--no-today", action="store_true", help="skip the intraday call (weekend / before open)")
    ap.add_argument("--include-forming", action="store_true", help="keep the 15-min bar still forming")
    ap.add_argument("--rate", type=float, default=7.0, help="API requests per second")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--csv", help="also write the table here")
    a = ap.parse_args()

    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise SystemExit("set UPSTOX_ACCESS_TOKEN first (the 1-year Analytics Token works)")
    uni = load_universe(Path(a.universe), a.list, a.symbols)
    now = datetime.now(IST)
    with_today = not a.no_today and now.weekday() < 5 and now.time() >= datetime.strptime("09:15", "%H:%M").time()
    api = Upstox(token, a.rate)

    def work(sym: str, key: str):
        df = api.candles_15m(key, a.days, now.date(), with_today)
        if not a.include_forming:
            df = completed_only(df, now)
        return sym, squeeze_table(df, a), len(df)

    t0, rows, short = time.time(), [], []
    print(f"fetching 15-min candles for {len(uni)} stocks "
          f"({'with' if with_today else 'without'} today's bars, {a.rate:g} req/s) ...")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, s, k) for s, k in uni.items()]
        for i, f in enumerate(as_completed(futs), 1):
            sym, res, nbars = f.result()
            if res is None:
                short.append(f"{sym}({nbars})")
            else:
                rows.append({"symbol": sym, **res})
            if i % 100 == 0:
                print(f"  {i}/{len(uni)}  {time.time() - t0:.0f}s")

    if not rows:
        raise SystemExit("no stock had enough 15-min bars - check the token, --days, or the date")
    df = pd.DataFrame(rows)
    if a.show_all:
        out = df
    elif a.fired:
        out = df[df["fired"]]
    else:
        out = df[df["squeeze"] & (df["on_bars"] >= a.min_bars)]
    out = out.sort_values(["on_bars", "bw_rank"], ascending=[False, True])

    desc = {"ttm": f"BB({a.bb_len},{a.bb_mult:g}) inside KC({a.kc_len},{a.kc_mult:g})",
            "bandwidth": f"bandwidth in the lowest {a.bw_pct:g}% of {a.bw_lookback} bars",
            "both": f"BB inside KC AND bandwidth in the lowest {a.bw_pct:g}% of {a.bw_lookback} bars"}[a.mode]
    what = "squeeze just FIRED (released on the last bar)" if a.fired else f"in squeeze >= {a.min_bars} bar(s)"
    print(f"\n15-min Bollinger squeeze - {desc}; {what}")
    print(f"{len(out)} of {len(df)} stocks  (last bar {df['last_bar'].mode().iat[0]}, {time.time() - t0:.0f}s)")
    if short:
        print(f"skipped, not enough bars: {', '.join(short[:15])}{' ...' if len(short) > 15 else ''}")
    if len(out):
        with pd.option_context("display.width", 200, "display.max_rows", 1000):
            print(out[["symbol", "close", "bw%", "bw_rank", "on_bars", "mom", "mom_dir", "fired", "last_bar"]]
                  .to_string(index=False))
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.csv, index=False)
        print(f"\nwrote {len(out)} rows -> {a.csv}")


if __name__ == "__main__":
    main()