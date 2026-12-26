"""Volume delta ESTIMATE for one day, from Upstox 1-minute candles (screener column, 2026-12-25).

True delta (volume of trades that hit the ask minus trades that hit the bid) needs trade-by-trade
data with the aggressor side, which Upstox does not provide. This estimates it from 1-minute bars
with the tick rule: a minute whose close is above the previous minute's close counts as buying
(its whole volume to buyers), below as selling; an unchanged close falls back to the bar's own
direction (close vs open); a flat bar counts as neither.

    delta     = buy volume - sell volume, in shares (not comparable across stocks)
    delta_pct = delta / total volume x 100, from -100 (all selling) to +100 (all buying) -
                comparable across stocks, so use this one to judge strength

Multi-day window (2026-12-25): a strategy's config "delta_days" (default 1) sets how many trading
days, ending on the signal day, are added up - weekly_rsi_sma20 uses 5 (one week of trading),
because its signal comes from a weekly bar. get_window() sums buy/sell volume over those days.

Past days are final, so each result is stored in <cache_dir>/_delta/<SYMBOL>_<YYYY-MM-DD>.json
and reused. Today's value is only stored after 15:35 IST. Upstox keeps minute candles from Jan 2022.
"""
from __future__ import annotations

import json
import logging
from datetime import date, time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def delta_from_bars(bars: pd.DataFrame) -> dict | None:
    """bars: 1-minute OHLCV for one session, sorted by time."""
    if bars is None or bars.empty:
        return None
    c = bars["close"].to_numpy(dtype=float)
    o = bars["open"].to_numpy(dtype=float)
    v = bars["volume"].to_numpy(dtype=float)
    side = np.sign(np.diff(c, prepend=np.nan))
    side[0] = np.nan
    fallback = np.sign(c - o)
    side = np.where(np.isnan(side) | (side == 0), fallback, side)
    buy, sell = float(v[side > 0].sum()), float(v[side < 0].sum())
    tot = float(v.sum())
    if tot <= 0:
        return None
    return {"delta": int(round(buy - sell)), "delta_pct": round((buy - sell) / tot * 100, 1),
            "buy_vol": int(buy), "sell_vol": int(sell), "volume": int(tot), "minutes": int(len(bars))}


def combine(days: list[dict | None]) -> dict | None:
    """Delta over several sessions: summed buy/sell volume; delta_pct = summed delta / summed volume.
    None if any session is missing (a partial window would be misleading)."""
    if not days or any(d is None for d in days):
        return None
    buy = sum(d["buy_vol"] for d in days)
    sell = sum(d["sell_vol"] for d in days)
    vol = sum(d.get("volume") or (d["buy_vol"] + d["sell_vol"]) for d in days)   # older files lack "volume"
    if vol <= 0:
        return None
    return {"delta": int(buy - sell), "delta_pct": round((buy - sell) / vol * 100, 1),
            "buy_vol": int(buy), "sell_vol": int(sell), "volume": int(vol), "days": len(days)}


class DeltaSource:
    def __init__(self, upstox, instruments: dict[str, str], store_dir: Path | str, tz: str = "Asia/Kolkata"):
        """upstox: UpstoxProvider (uses its _get and base_url)."""
        self.up = upstox
        self.instruments = instruments
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tz = tz

    def _bars(self, key: str, day: date) -> pd.DataFrame:
        base = self.up.c["base_url"]
        k = quote(key, safe="")
        today = pd.Timestamp.now(tz=self.tz).date()
        url = (f"{base}/v3/historical-candle/intraday/{k}/minutes/1" if day == today
               else f"{base}/v3/historical-candle/{k}/minutes/1/{day:%Y-%m-%d}/{day:%Y-%m-%d}")
        rows = self.up._get(url)["data"]["candles"]
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame([r[:6] for r in rows], columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(self.tz).dt.tz_localize(None)
        df = df[df["ts"].dt.date == day].drop_duplicates("ts").set_index("ts").sort_index()
        return df.astype(float)

    def get_window(self, sym: str, days: list[date]) -> dict | None:
        """Combined delta over these sessions (e.g. the last 5 trading days up to the signal day)."""
        if len(days) == 1:
            return self.get(sym, days[0])
        return combine([self.get(sym, d) for d in days])

    def get(self, sym: str, day: date) -> dict | None:
        key = self.instruments.get(sym)
        if not key:
            return None
        f = self.dir / f"{sym}_{day.isoformat()}.json"
        if f.exists():
            try:
                rec = json.loads(f.read_text())
                return None if rec.get("empty") else rec
            except (OSError, ValueError):
                pass
        try:
            bars = self._bars(key, day)
            res = delta_from_bars(bars)
        except Exception as e:                           # noqa: BLE001 - informational column
            log.warning("%s: delta for %s unavailable (%s)", sym, day, e)
            return None
        now = pd.Timestamp.now(tz=self.tz)
        final = day < now.date() or now.time() >= time(15, 35)
        if final:
            try:                      # an empty past day is stored too, so it isn't asked for again
                f.write_text(json.dumps(res if res is not None else {"empty": True}))
            except OSError:
                pass
        return res
