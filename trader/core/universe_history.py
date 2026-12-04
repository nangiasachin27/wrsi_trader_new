"""Point-in-time index membership, so backtests trade only stocks that were in the Nifty 500 AT
THE TIME - not today's list projected back to 2021 (survivorship bias: winners that grew into
the index are in, losers that dropped out are missing).

config/universe_history.json (built by scripts/build_universe_history.py):
    {"snapshots": [{"date": "2021-03-31", "isins": ["INE...", ...]}, ...],
     "names": {"INE...": {"symbol": "ZOMATO", "company": "Zomato Ltd."}}, ...}

Each snapshot is the constituent list as captured on `date`; it is taken to hold until the next
snapshot. Membership is keyed by ISIN and mapped to today's trading symbol through
universe.json's instruments ("NSE_EQ|<ISIN>"), so symbol renames (ZOMATO -> ETERNAL) do not
break the history. Before the first snapshot, the first snapshot is used (logged once).
"""
from __future__ import annotations

import bisect
import json
import logging
from datetime import date
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


REBALANCE_MONTHS = (4, 10)        # Nifty 500 semi-annual changes take effect ~end of Mar / Sep


def _norm_company(x: str) -> set[str]:
    drop = {"ltd", "limited", "the", "and", "co", "company", "india", "of"}
    w = "".join(c.lower() if c.isalnum() else " " for c in (x or "")).split()
    return {t for t in w if t not in drop}


def _same_company(a: str, b: str) -> bool:
    ta, tb = _norm_company(a), _norm_company(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / min(len(ta), len(tb)) >= 0.5


def _next_rebalance(d: date) -> date:
    for y in (d.year, d.year + 1):
        for m in REBALANCE_MONTHS:
            r = date(y, m, 1)
            if r > d:
                return r
    raise AssertionError


class UniverseHistory:
    """gap_fill:
        "none"  (default) each snapshot holds until the next one, so a stock that joined at a
                rebalance between two archived lists only counts from the later list's date -
                a LOWER bound for strategies that buy new entrants (late joiners, late leavers).
        "early" the changes between two snapshots take effect at the first semi-annual rebalance
                (Apr 1 / Oct 1) after the earlier one - an UPPER bound (joiners and leavers as
                early as possible). Run both to bracket the truth when the archive has gaps.
    """

    def __init__(self, path: Path | str, instruments: dict[str, str], gap_fill: str = "none"):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        isin_to_sym = {v.split("|", 1)[1]: k for k, v in instruments.items() if v.startswith("NSE_EQ|")}
        names = raw.get("names", {})
        snaps = sorted(raw.get("snapshots", []), key=lambda x: x["date"])
        if not snaps:
            raise ValueError(f"{path}: no snapshots")
        # Same company, new ISIN (face-value split, bonus restructuring): NSE keeps the trading
        # symbol, but the old ISIN is dead at the broker and has no bars. Older builds of
        # scripts/build_universe_history.py mapped such ISINs to a separate "SYM_1234" instrument,
        # which silently dropped e.g. BAJFINANCE / DRREDDY / HAL from years of history. Map the
        # old ISIN to today's symbol when the company name matches.
        self.aliases: dict[str, str] = {}
        for isin, meta in names.items():
            hsym = meta.get("symbol")
            cur = isin_to_sym.get(isin)
            if not hsym or cur == hsym or hsym not in instruments:
                continue
            other = instruments[hsym].split("|", 1)[-1]
            if other == isin:
                continue
            other_name = names.get(other, {}).get("company")
            if other_name is None or _same_company(meta.get("company", ""), other_name):
                self.aliases[isin] = hsym
        dates = [date.fromisoformat(x["date"]) for x in snaps]
        if gap_fill == "early":
            dates = [dates[0]] + [min(d, _next_rebalance(prev)) for prev, d in zip(dates, dates[1:])]
        elif gap_fill != "none":
            raise ValueError(f"universe_history.gap_fill must be 'none' or 'early', got {gap_fill!r}")
        self.gap_fill = gap_fill
        self.dates = dates
        self.sets: list[frozenset[str]] = []
        self.unmapped: set[str] = set()
        for x in snaps:
            syms = set()
            for isin in x["isins"]:
                sym = self.aliases.get(isin) or isin_to_sym.get(isin)
                if sym:
                    syms.add(sym)
                else:
                    self.unmapped.add(isin)
            self.sets.append(frozenset(syms))
        self.all_symbols = sorted(set().union(*self.sets))
        self._warned_early = False
        if self.aliases:
            log.info("UNIVERSE HISTORY: %d old ISINs mapped to today's symbol (same company, new ISIN)",
                     len(self.aliases))
        if self.unmapped:
            log.warning("UNIVERSE HISTORY: %d historical ISINs have no instrument in universe.json "
                        "(not tradable in backtests - re-run scripts/build_universe_history.py)",
                        len(self.unmapped))

    def members(self, d: date) -> frozenset[str]:
        i = bisect.bisect_right(self.dates, d) - 1
        if i < 0:
            if not self._warned_early:
                log.warning("UNIVERSE HISTORY: %s is before the first snapshot (%s) - using it",
                            d, self.dates[0])
                self._warned_early = True
            i = 0
        return self.sets[i]

    def is_member(self, symbol: str, d: date) -> bool:
        return symbol in self.members(d)

    def membership_frame(self, index: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
        """Boolean dates x symbols mask (for breadth): True where the symbol was a member."""
        out = {}
        pos = [max(bisect.bisect_right(self.dates, t.date()) - 1, 0) for t in index]
        for s in symbols:
            out[s] = [s in self.sets[p] for p in pos]
        return pd.DataFrame(out, index=index)
