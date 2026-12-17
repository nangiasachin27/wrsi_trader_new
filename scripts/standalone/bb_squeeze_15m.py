"""
Bollinger Band squeeze scanner on any timeframe (default 15-minute) - standalone (needs only requests, pandas,
numpy; does not import the trader package).

Lists the stocks in a universe list whose Bollinger Bands are in a squeeze right now on the chosen
timeframe (--timeframe, default 15m).

    set UPSTOX_ACCESS_TOKEN=...            (PowerShell: $env:UPSTOX_ACCESS_TOKEN = "...")
    python scripts/standalone/bb_squeeze_15m.py                       # nifty500, TTM squeeze
    python scripts/standalone/bb_squeeze_15m.py --mode bandwidth      # narrowest-band squeeze
    python scripts/standalone/bb_squeeze_15m.py --mode both --min-bars 4 --csv test/squeeze.csv
    python scripts/standalone/bb_squeeze_15m.py --symbols RELIANCE,TCS --show-all
    python scripts/standalone/bb_squeeze_15m.py --fired               # squeezes that just released
    python scripts/standalone/bb_squeeze_15m.py --fno                 # only stocks that have F&O
    python scripts/standalone/bb_squeeze_15m.py --fno-file test/fno.csv   # F&O list saved by fno_stocks.py
    python scripts/standalone/bb_squeeze_15m.py --timeframe 1h        # hourly chart
    python scripts/standalone/bb_squeeze_15m.py --timeframe 1d --fno  # daily chart, F&O stocks
    python scripts/standalone/bb_squeeze_15m.py --timeframe 5m --days 10

--timeframe: Nm (1m-300m, e.g. 5m, 15m, 30m, 75m), Nh (1h-5h) or 1d. Every setting below counts BARS
of that timeframe (BB/KC length, --bw-lookback, --min-bars, on_bars). Bars are used as Upstox returns
them; anything outside the 09:15-15:30 session is dropped, and a day's last bar is treated as ending at
15:30 even if it is shorter (e.g. a 1h bar starting 15:15). If Upstox's hourly bars are aligned
differently from your TradingView chart, the readings can differ slightly. --days (calendar days of history) is worked out from the
timeframe if not given: enough for the BB/KC length + --bw-lookback + a margin. Upstox keeps
minute/hour candles only from Jan 2022; long ranges are fetched in chunks (1 month per call for
1-15m, 1 quarter for >15m and hours, 10 years for days).

--fno scans only stocks with stock futures/options on NSE, taken from Upstox's public instrument file
(NSE.json.gz, no token needed). The F&O list replaces --list, so F&O stocks outside your nifty500 are
scanned too (their instrument keys come from the same file); with --symbols it keeps only those that
have F&O. --fno-file PATH uses a CSV with a "symbol" column instead (e.g. the --csv output of
standalone/scripts/fno_stocks.py) - use it if the Upstox file can't be downloaded. With either flag the
table gets a "lot" column (lot size of the nearest expiry, when known).

Two squeeze definitions (--mode):
  ttm        (default) Bollinger Bands (20, 2) fully inside the Keltner Channel (20, 1.5) - the
             TTM squeeze. --kc-style lazybear (default) builds the channel like TradingView's
             "Squeeze Momentum Indicator [LazyBear]": SMA20 +- 1.5 x SMA20 of the true range;
             --kc-style ttm uses John Carter's EMA20 +- 1.5 x ATR20.
  bandwidth  BB width (upper - lower) / middle is in the lowest --bw-pct % of its own last
             --bw-lookback bars (default: lowest 10% of the last 125 bars = ~5 sessions on 15m).
  both       must satisfy both.
Columns:
  close       last completed close
  bw%         Bollinger bandwidth now, % of the middle band
  bw_rank     % of the previous --bw-lookback bars that were narrower than now (0 = narrowest)
  on_bars     consecutive bars the squeeze has been on (longer = more coiled)
  mom         TTM momentum (linear-regression value of close minus the Donchian/SMA midline):
              + = price leaning up inside the squeeze, - = leaning down
  mom_dir     rising / falling versus the previous bar
  fired       squeeze was on the previous bar and is off on the last bar (it just released)
  last_bar    start time (date on 1d) of the last completed bar used

Data: Upstox V3 historical candles for the past --days calendar days, plus today's candles from the
V3 intraday endpoint. By default only COMPLETED bars are used: a bar is complete once its start +
timeframe has passed, or 15:30 for the last bar of the day (on 1d: today's bar counts only after
15:30); --include-forming keeps the bar still forming.
Rate-limited (--rate requests/second, default 7) to stay under Upstox's per-minute limits:
~500 stocks x 2 calls take about 2.5 minutes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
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

    def candles(self, key: str, tf: "Timeframe", days: int, today: date, with_today: bool) -> pd.DataFrame:
        k = quote(key, safe="")
        rows, to, start = [], today, today - timedelta(days=days)
        while to >= start:                                  # Upstox caps the range per request
            frm = max(start, to - timedelta(days=tf.max_span_days - 1))
            rows += self._get(f"{BASE}/v3/historical-candle/{k}/{tf.unit}/{tf.n}/{to:%Y-%m-%d}/{frm:%Y-%m-%d}")
            to = frm - timedelta(days=1)
        if with_today:
            rows += self._get(f"{BASE}/v3/historical-candle/intraday/{k}/{tf.unit}/{tf.n}")
        return to_frame(rows, tf)


# ---- timeframe -------------------------------------------------------------------------------
SESSION_OPEN, SESSION_CLOSE = pd.Timedelta(hours=9, minutes=15), pd.Timedelta(hours=15, minutes=30)


class Timeframe:
    """--timeframe parsed into Upstox's unit/interval: 15m -> minutes/15, 1h -> hours/1, 1d -> days/1."""

    def __init__(self, text: str):
        m = re.fullmatch(r"\s*(\d+)\s*(m|min|mins|minute|minutes|h|hr|hour|hours|d|day|days)\s*", text.lower())
        if not m:
            raise SystemExit(f"--timeframe {text!r}: use e.g. 5m, 15m, 30m, 1h, 2h, 1d")
        self.n, u = int(m.group(1)), m.group(2)[0]
        self.unit = {"m": "minutes", "h": "hours", "d": "days"}[u]
        limits = {"minutes": (1, 300), "hours": (1, 5), "days": (1, 1)}[self.unit]
        if not limits[0] <= self.n <= limits[1]:
            raise SystemExit(f"--timeframe {text!r}: Upstox allows {self.unit} {limits[0]}-{limits[1]}")
        self.label = f"{self.n}{u}"
        self.daily = self.unit == "days"
        self.length = pd.Timedelta(**{self.unit: self.n})
        # Upstox V3 max range per historical request
        self.max_span_days = 3650 if self.daily else (28 if self.unit == "minutes" and self.n <= 15 else 88)

    def bars_per_session(self) -> int:
        return 1 if self.daily else math.ceil(375 / (self.length / pd.Timedelta(minutes=1)))

    def default_days(self, bars_needed: int) -> int:
        sessions = math.ceil(bars_needed / self.bars_per_session())
        return int(sessions * 7 / 5 * 1.1) + 7                  # weekends + holidays + slack


def to_frame(rows: list, tf: Timeframe) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame([r[:6] for r in rows], columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    df = df.drop_duplicates("ts").set_index("ts").sort_index().astype(float)
    if tf.daily:
        df.index = df.index.normalize()
        return df[~df.index.duplicated(keep="last")]
    tod = df.index - df.index.normalize()                       # drop stray stubs outside the session
    return df[(tod >= SESSION_OPEN) & (tod < SESSION_CLOSE)]


def completed_only(df: pd.DataFrame, now: datetime, tf: Timeframe) -> pd.DataFrame:
    """Drop the bar still forming: a bar ends at start + timeframe, or 15:30 if that is earlier."""
    if df.empty:
        return df
    now_ts = pd.Timestamp(now.astimezone(IST).replace(tzinfo=None))
    ends = df.index + tf.length
    close = df.index.normalize() + SESSION_CLOSE
    ends = ends.where(ends < close, close)
    return df[ends <= now_ts]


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
        "last_bar": df.index[-1].strftime("%d-%b-%Y" if a.tf.daily else "%d-%b %H:%M"),
    }


# ---- universe -------------------------------------------------------------------------------
UPSTOX_JSON = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
FNO_INDICES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}


def load_fno(file: str | None) -> tuple[dict[str, int | None], dict[str, str]]:
    """F&O stocks -> lot size, plus equity instrument keys (from the Upstox file; empty for --fno-file)."""
    if file:
        f = pd.read_csv(file)
        f.columns = [c.strip().lower() for c in f.columns]
        lots = f["lot_size"] if "lot_size" in f.columns else [None] * len(f)
        return {str(sy).strip().upper(): (int(l) if pd.notna(l) else None)
                for sy, l in zip(f["symbol"], lots)}, {}
    try:
        raw = pd.read_json(UPSTOX_JSON, compression="gzip")
    except Exception as e:                                           # noqa: BLE001
        raise SystemExit(f"couldn't download the Upstox instrument file for --fno ({e}); "
                         "run standalone/scripts/fno_stocks.py --source nse --csv fno.csv and use --fno-file fno.csv")
    fut = raw[(raw["segment"] == "NSE_FO") & (raw["instrument_type"] == "FUT")]
    if "underlying_type" in fut.columns:
        fut = fut[fut["underlying_type"] == "EQUITY"]
    fut = fut[~fut["underlying_symbol"].isin(FNO_INDICES)].sort_values("expiry")
    first = fut.groupby("underlying_symbol").first()
    lots = {s: int(l) for s, l in first["lot_size"].items()}
    keys = {}
    if "underlying_key" in first.columns:
        keys = {s: k for s, k in first["underlying_key"].items() if isinstance(k, str) and k}
    eq = raw[(raw["segment"] == "NSE_EQ")]
    if "trading_symbol" in eq.columns:
        eqk = dict(zip(eq["trading_symbol"], eq["instrument_key"]))
        for s in lots:
            keys.setdefault(s, eqk.get(s))
    return lots, {s: k for s, k in keys.items() if k}

def load_universe(path: Path, list_name: str, symbols: str | None,
                  fno: dict | None = None, fno_keys: dict | None = None) -> dict[str, str]:
    u = json.loads(path.read_text())
    inst = {**(fno_keys or {}), **u["instruments"]}
    names = [s.strip().upper() for s in symbols.split(",")] if symbols else u["lists"][list_name]
    if fno is not None:
        names = [s for s in names if s in fno] if symbols else sorted(fno)
    missing = [s for s in names if s not in inst]
    if missing:
        print(f"no instrument key for: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    return {s: inst[s] for s in names if s in inst}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeframe", "--tf", default="15m", help="bar size: 5m, 15m, 30m, 1h, 2h, 1d ... (default 15m)")
    ap.add_argument("--list", default="nifty500", help="list name in the universe file")
    ap.add_argument("--symbols", help="comma list instead of --list")
    ap.add_argument("--universe", default=str(ROOT / "config" / "universe.json"))
    ap.add_argument("--mode", choices=["ttm", "bandwidth", "both"], default="ttm")
    ap.add_argument("--bb-len", type=int, default=20), ap.add_argument("--bb-mult", type=float, default=2.0)
    ap.add_argument("--kc-len", type=int, default=20), ap.add_argument("--kc-mult", type=float, default=1.5)
    ap.add_argument("--kc-style", choices=["lazybear", "ttm"], default="lazybear",
                    help="Keltner basis: lazybear = SMA +- SMA(true range) (TradingView 'Squeeze Momentum'); "
                         "ttm = EMA +- ATR (John Carter)")
    ap.add_argument("--bw-lookback", type=int, default=125, help="bars for the bandwidth rank (25 = one session on 15m)")
    ap.add_argument("--bw-pct", type=float, default=10.0, help="bandwidth mode: lowest X%% of the lookback")
    ap.add_argument("--min-bars", type=int, default=1, help="squeeze on for at least this many bars")
    ap.add_argument("--fired", action="store_true", help="list squeezes that released on the last bar instead")
    ap.add_argument("--show-all", action="store_true", help="print every stock, squeeze or not")
    ap.add_argument("--days", type=int, help="calendar days of history to fetch (default: worked out from --timeframe)")
    ap.add_argument("--no-today", action="store_true", help="skip the intraday call (weekend / before open)")
    ap.add_argument("--include-forming", action="store_true", help="keep the bar still forming")
    ap.add_argument("--rate", type=float, default=7.0, help="API requests per second")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fno", action="store_true", help="only stocks that have F&O (Upstox instrument file)")
    ap.add_argument("--fno-file", help="only the stocks in this CSV (needs a 'symbol' column); implies --fno")
    ap.add_argument("--csv", help="also write the table here")
    a = ap.parse_args()
    a.tf = Timeframe(a.timeframe)
    need = max(a.bb_len, a.kc_len) + a.bw_lookback + 30
    if a.days is None:
        a.days = a.tf.default_days(need)

    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise SystemExit("set UPSTOX_ACCESS_TOKEN first (the 1-year Analytics Token works)")
    fno, fno_keys = load_fno(a.fno_file) if (a.fno or a.fno_file) else (None, {})
    uni = load_universe(Path(a.universe), a.list, a.symbols, fno, fno_keys)
    if fno is not None:
        print(f"F&O filter: {len(fno)} F&O stocks"
              f"{' (from ' + a.fno_file + ')' if a.fno_file else ''}; scanning {len(uni)}")
        if not uni:
            raise SystemExit("no F&O stock left to scan")
    now = datetime.now(IST)
    with_today = not a.no_today and now.weekday() < 5 and now.time() >= datetime.strptime("09:15", "%H:%M").time()
    api = Upstox(token, a.rate)

    def work(sym: str, key: str):
        df = api.candles(key, a.tf, a.days, now.date(), with_today)
        if not a.include_forming:
            df = completed_only(df, now, a.tf)
        return sym, squeeze_table(df, a), len(df)

    t0, rows, short = time.time(), [], []
    calls = math.ceil(a.days / a.tf.max_span_days) + (1 if with_today else 0)
    print(f"fetching {a.tf.label} candles ({a.days} calendar days, {calls} call(s) per stock) for {len(uni)} stocks "
          f"({'with' if with_today else 'without'} today's bars, {a.rate:g} req/s) ...")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, s, k) for s, k in uni.items()]
        for i, f in enumerate(as_completed(futs), 1):
            sym, res, nbars = f.result()
            if res is None:
                short.append(f"{sym}({nbars})")
            else:
                rows.append({"symbol": sym, **({"lot": fno.get(sym)} if fno is not None else {}), **res})
            if i % 100 == 0:
                print(f"  {i}/{len(uni)}  {time.time() - t0:.0f}s")

    if not rows:
        raise SystemExit(f"no stock had enough {a.tf.label} bars - check the token, --days, or the date")
    df = pd.DataFrame(rows)
    if a.show_all:
        out = df
    elif a.fired:
        out = df[df["fired"]]
    else:
        out = df[df["squeeze"] & (df["on_bars"] >= a.min_bars)]
    out = out.sort_values(["on_bars", "bw_rank"], ascending=[False, True])

    cols = ["symbol"] + (["lot"] if fno is not None else []) + \
        ["close", "bw%", "bw_rank", "on_bars", "mom", "mom_dir", "fired", "last_bar"]
    desc = {"ttm": f"BB({a.bb_len},{a.bb_mult:g}) inside KC({a.kc_len},{a.kc_mult:g})",
            "bandwidth": f"bandwidth in the lowest {a.bw_pct:g}% of {a.bw_lookback} bars",
            "both": f"BB inside KC AND bandwidth in the lowest {a.bw_pct:g}% of {a.bw_lookback} bars"}[a.mode]
    what = "squeeze just FIRED (released on the last bar)" if a.fired else f"in squeeze >= {a.min_bars} bar(s)"
    print(f"\n{a.tf.label} Bollinger squeeze{' (F&O stocks only)' if fno is not None else ''} - {desc}; {what}")
    print(f"{len(out)} of {len(df)} stocks  (last bar {df['last_bar'].mode().iat[0]}, {time.time() - t0:.0f}s)")
    if short:
        print(f"skipped, not enough bars: {', '.join(short[:15])}{' ...' if len(short) > 15 else ''}")
    if len(out):
        with pd.option_context("display.width", 200, "display.max_rows", 1000):
            print(out[cols].astype(object).where(out[cols].notna(), "-").to_string(index=False))
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.csv, index=False)
        print(f"\nwrote {len(out)} rows -> {a.csv}")


if __name__ == "__main__":
    main()