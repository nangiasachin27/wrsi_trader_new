"""All-time-high lookups for the screener (2026-12-22).

The daily cache only goes back to its first bar (often 2021), so "highest high in the cache" is
not an all-time high for a stock that peaked earlier. AthHistory fetches each symbol's daily
history from Upstox from 2000-01-01 up to the day before its first cached bar ONCE, keeps only
the highest high of that older stretch, and stores it in <cache_dir>/_ath/<SYMBOL>.json. Older
history never changes, so the file is reused on every later scan; it is fetched again only if
the cache's first bar moves later (the stored window would no longer reach it) or the symbol's
instrument key changes. ATH = max(that older peak, the cached highs up to the scan date).

Needs UPSTOX_ACCESS_TOKEN (the read-only Analytics Token is enough). Without it the screener
falls back to the cache alone and says "high since <first cached day>".
"""
from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

HISTORY_START = date(2000, 1, 1)          # Upstox daily candles start in Jan 2000


class AthHistory:
    def __init__(self, upstox, instruments: dict[str, str], store_dir: Path | str):
        """upstox: anything with _fetch(key, start, end) -> daily DataFrame (UpstoxProvider)."""
        self.up = upstox
        self.instruments = instruments
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fetched = 0                  # API fetches done in this run (for the screener's note)

    def _load(self, sym: str) -> dict | None:
        p = self.dir / f"{sym}.json"
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except (OSError, ValueError):
            return None

    def pre_peak(self, sym: str, before: date) -> dict | None:
        """Highest high from HISTORY_START to the day before `before`, as
        {"high": float|None, "date": "YYYY-MM-DD"|None, "first": first bar seen or None,
         "before": "YYYY-MM-DD", "key": instrument key}. high None = no bars before `before`
        (listed later). Returns None when it cannot be fetched (no key / API error)."""
        key = self.instruments.get(sym)
        if not key:
            return None
        rec = self._load(sym)
        if rec and rec.get("key") == key and date.fromisoformat(rec["before"]) >= before:
            return rec
        end = before - timedelta(days=1)
        if end < HISTORY_START:
            rec = {"high": None, "date": None, "first": None, "before": before.isoformat(), "key": key}
        else:
            try:
                df = self.up._fetch(key, HISTORY_START, end)
            except Exception as e:                       # noqa: BLE001 - fall back to the cache
                log.warning("%s: ATH history fetch failed (%s)", sym, e)
                return None
            self.fetched += 1
            hi = pd.to_numeric(df["high"], errors="coerce").dropna() if not df.empty else pd.Series(dtype=float)
            rec = {"high": float(hi.max()) if len(hi) else None,
                   "date": hi.idxmax().date().isoformat() if len(hi) else None,
                   "first": df.index[0].date().isoformat() if not df.empty else None,
                   "before": before.isoformat(), "key": key}
        try:
            (self.dir / f"{sym}.json").write_text(json.dumps(rec))
        except OSError as e:
            log.warning("%s: could not store ATH history (%s)", sym, e)
        return rec


def ath_info(daily: pd.DataFrame, pre: dict | None, near_pct: float = 2.0) -> dict:
    """ATH reading for the last bar of `daily` (the scan date).
    ath: "NEW ATH" = the last bar's high is the highest high on record (older peak included);
         "near ATH" = close within near_pct % of that high; "" otherwise.
    from_ath_pct: close vs the all-time high (<= 0). ath_date: day of that high.
    ath_since: first day the high was searched from ("full" history when the older stretch was
    fetched, else the first cached day)."""
    out = {"ath": None, "from_ath_pct": None, "ath_date": None, "ath_since": None, "ath_full": False}
    if daily is None or daily.empty:
        return out
    hi = daily["high"].astype(float)
    close = float(daily["close"].iloc[-1])
    prior = float(hi.iloc[:-1].max()) if len(hi) > 1 else float("-inf")
    ath, ath_day = float(hi.max()), hi.idxmax().date().isoformat()
    since = daily.index[0].date().isoformat()
    if pre is not None:
        since = pre.get("first") or since
        if pre.get("high") is not None:
            prior = max(prior, float(pre["high"]))
            if float(pre["high"]) > ath:
                ath, ath_day = float(pre["high"]), pre["date"]
    frm = round((close / ath - 1) * 100, 2)
    flag = "NEW ATH" if float(hi.iloc[-1]) >= prior else ("near ATH" if -frm <= near_pct else "")
    out.update(ath=flag, from_ath_pct=frm, ath_date=ath_day, ath_since=since, ath_full=pre is not None)
    return out
