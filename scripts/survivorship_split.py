"""How much of a normal (today's-list) backtest's profit came from stocks that were NOT in the
Nifty 500 when the trade was entered - i.e. stocks that only joined the index later, usually
because they had already gone up? That share is survivorship bias.

    python scripts\\survivorship_split.py state\\regression_2021-01-01_2026-11-13_f_cur
    python scripts\\survivorship_split.py <run dir> --until 2024-06-10
    python scripts\\survivorship_split.py <run dir> --pit-run <point-in-time run dir>   # side by side

Uses closed trades (trade_log.csv), split by membership on the ENTRY date
(config/universe_history.json).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trader.core.config import load_settings  # noqa: E402
from trader.core.universe_history import UniverseHistory  # noqa: E402


def load(run: str, until: str | None) -> pd.DataFrame:
    tl = pd.read_csv(Path(run) / "trade_log.csv")
    if until:
        tl = tl[tl["exit_date"] <= until]
    return tl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run folder with trade_log.csv (today's-list run, e.g. f_cur)")
    ap.add_argument("--until", help="only trades closed on/before this date (YYYY-MM-DD)")
    ap.add_argument("--pit-run", help="optional point-in-time run folder to compare against")
    ap.add_argument("--gap-fill", default=None, help="none | early (default: system_config value)")
    a = ap.parse_args()

    s = load_settings()
    uh = s.system.get("universe_history", {})
    pit = UniverseHistory(ROOT / uh.get("path", "config/universe_history.json"), s.universe["instruments"],
                          a.gap_fill or uh.get("gap_fill", "none"))
    print(f"membership: gap_fill {pit.gap_fill}, {len(pit.aliases)} same-company ISIN aliases\n")
    pd.set_option("display.width", 160)

    tl = load(a.run, a.until)
    tl["member_at_entry"] = [pit.is_member(sym, date.fromisoformat(str(d)[:10]))
                             for sym, d in zip(tl["symbol"], tl["entry_date"])]
    tl["year"] = tl["entry_date"].astype(str).str[:4]

    tot = tl["pnl"].sum()
    g = tl.groupby("member_at_entry")["pnl"].agg(trades="count", pnl="sum")
    g["share_of_pnl_pct"] = (g["pnl"] / tot * 100).round(1) if tot else 0
    print(f"{a.run}  ({len(tl)} closed trades{', exits <= ' + a.until if a.until else ''}, "
          f"total P&L {tot:,.0f})\n")
    print(g.rename(index={True: "member at entry", False: "NOT a member (joined later)"}).to_string())

    print("\nby entry year (P&L):")
    y = tl.pivot_table(index="year", columns="member_at_entry", values="pnl", aggfunc="sum", fill_value=0)
    y = y.rename(columns={True: "member", False: "not_member"})
    print(y.round(0).to_string())

    print("\nbiggest contributors that were NOT members at entry:")
    nm = (tl[~tl["member_at_entry"]].groupby("symbol")["pnl"].agg(trades="count", pnl="sum")
          .sort_values("pnl", ascending=False))
    print(nm.head(15).round(0).to_string())

    if a.pit_run:
        p = load(a.pit_run, a.until)
        print(f"\npoint-in-time run {a.pit_run}: {len(p)} closed trades, total P&L {p['pnl'].sum():,.0f}")
        print(f"today's-list run, member-at-entry trades only: {g.loc[True, 'pnl'] if True in g.index else 0:,.0f}")
        print("(if those two are close, the gap between the runs is survivorship, not a bug)")


if __name__ == "__main__":
    main()
