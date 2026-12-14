"""Index-and-gold trend core: a simple, rules-fixed allocation backtest (2026-12-06).

Strategies (all rules fixed before the first run - do not tune them on these results):
  trend         at each month-end close: equity ETF if its close > its 200-day SMA; otherwise
                the gold ETF if gold's close > its 200-day SMA; otherwise the liquid leg.
                Switch at the next session's open.
  trend_nogold  the same without gold: equity ETF or liquid - shows what gold adds.
  mix_60_40     60% equity / 40% gold, rebalanced to target at the first session of each quarter.
  bh_equity     buy and hold the equity ETF (the bar to beat).
  bh_gold       buy and hold the gold ETF.

Liquid = interest at risk_config portfolio.cash_sleeve.liquid.yield_pct_by_year (approximate net
liquid-ETF returns; default_yield_pct for years not listed). Costs: --cost-bps on every rupee
traded (brokerage + spread; ETFs pay no or negligible STT). Pre-tax.

NIFTYBEES reinvests dividends, so its price is close to a total return; NIFTY500 is a price
index (no dividends, ~1-1.5%/yr low). Each window starts fresh with Rs10L; the 200-day SMA uses
the bars before the window, so the first decision is made with full history.

    python scripts\\fetch_history.py --symbols NIFTYBEES,GOLDBEES
    python scripts\\trend_core.py
    python scripts\\trend_core.py --equity NIFTY500 --plot trend_core.png --csv trend_core.csv
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(sym: str) -> pd.DataFrame:
    p = ROOT / "data_cache" / f"{sym}.csv"
    if not p.exists():
        raise SystemExit(f"{p} not found - run: python scripts\\fetch_history.py --symbols {sym}")
    df = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")][["open", "close"]]


def liquid_yields() -> tuple[dict, float]:
    try:
        lq = json.loads((ROOT / "config" / "risk_config.json").read_text())["portfolio"]["cash_sleeve"]["liquid"]
        return {int(k): float(v) for k, v in lq.get("yield_pct_by_year", {}).items()}, float(lq.get("default_yield_pct", 5.0))
    except (KeyError, FileNotFoundError, ValueError):
        return {}, 5.0


def simulate(name: str, eq: pd.DataFrame, gd: pd.DataFrame, days: pd.DatetimeIndex, start, end,
             sma_n: int, cost_bps: float, yields: dict, ydef: float, capital: float = 1_000_000.0):
    """Daily simulation over [start, end]. Returns (equity curve, n_rebalances, % days in equity)."""
    eq_sma = eq["close"].rolling(sma_n, min_periods=sma_n).mean()
    gd_sma = gd["close"].rolling(sma_n, min_periods=sma_n).mean()
    win = days[(days >= start) & (days <= end)]
    if len(win) < 20:
        return None
    units = {"eq": 0.0, "gd": 0.0}
    cash = capital
    curve, rebal, in_eq = [], 0, 0
    month_end = set(pd.Series(days, index=days).groupby([days.year, days.month]).max())
    pending: dict | None = None

    def target_for(d_prev) -> dict:
        if name in ("bh_equity",):
            return {"eq": 1.0, "gd": 0.0}
        if name == "bh_gold":
            return {"eq": 0.0, "gd": 1.0}
        if name == "mix_60_40":
            return {"eq": 0.6, "gd": 0.4}
        e_up = eq["close"].get(d_prev, math.nan) > eq_sma.get(d_prev, math.nan)
        if e_up:
            return {"eq": 1.0, "gd": 0.0}
        if name == "trend":
            g_up = gd["close"].get(d_prev, math.nan) > gd_sma.get(d_prev, math.nan)
            if g_up:
                return {"eq": 0.0, "gd": 1.0}
        return {"eq": 0.0, "gd": 0.0}                      # liquid

    prev_day = days[days < win[0]]
    pending = target_for(prev_day[-1] if len(prev_day) else win[0])   # initial allocation at day 1 open
    last_d = None
    for d in win:
        # liquid interest on cash for the calendar days since the previous session
        if last_d is not None and cash > 0:
            r = yields.get(d.year, ydef) / 100.0
            cash *= (1 + r) ** ((d - last_d).days / 365.0)
        # trades at today's open
        if pending is not None:
            po = {"eq": eq["open"].get(d, math.nan), "gd": gd["open"].get(d, math.nan)}
            if not any(math.isnan(v) for v in po.values()):
                val = cash + units["eq"] * po["eq"] + units["gd"] * po["gd"]
                traded = 0.0
                for k in ("eq", "gd"):
                    want = val * pending[k] / po[k]
                    traded += abs(want - units[k]) * po[k]
                    units[k] = want
                cost = traded * cost_bps / 1e4
                cash = val - units["eq"] * po["eq"] - units["gd"] * po["gd"] - cost
                if traded > 1 and d != win[0]:         # the initial purchase is not a switch
                    rebal += 1
                pending = None
        pc = {"eq": eq["close"].get(d, math.nan), "gd": gd["close"].get(d, math.nan)}
        value = cash + sum(units[k] * pc[k] for k in units if not math.isnan(pc[k]))
        curve.append((d, value))
        in_eq += units["eq"] > 0
        # decisions at today's close, executed tomorrow
        if name in ("trend", "trend_nogold") and d in month_end:
            tgt = target_for(d)
            cur = {k: (units[k] * pc[k] / value if value else 0) for k in units}
            if any(abs(tgt[k] - cur[k]) > 0.5 for k in tgt):  # an actual switch
                pending = tgt
        elif name == "mix_60_40":
            nxt = days[days > d]
            if len(nxt) and (nxt[0].quarter != d.quarter):
                pending = {"eq": 0.6, "gd": 0.4}
        last_d = d
    s = pd.Series(dict(curve))
    return s, rebal, 100.0 * in_eq / len(win)


def stats(s: pd.Series) -> dict:
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = ((s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1) * 100 if yrs > 0 else math.nan
    dd = ((s / s.cummax()) - 1).min() * 100
    return {"CAGR %": round(cagr, 2), "maxDD %": round(dd, 2),
            "MAR": round(cagr / abs(dd), 2) if dd else math.nan, "final Rs L": round(s.iloc[-1] / 1e5, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", default="NIFTYBEES", help="equity ETF/index in data_cache (default NIFTYBEES)")
    ap.add_argument("--gold", default="GOLDBEES")
    ap.add_argument("--sma", type=int, default=200)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--end", default="2026-11-13")
    ap.add_argument("--plot", help="save the long-window equity curves to this PNG")
    ap.add_argument("--csv", help="save the results table to this CSV")
    a = ap.parse_args()

    eq, gd = load(a.equity), load(a.gold)
    days = eq.index.intersection(gd.index)
    days = days[days <= pd.Timestamp(a.end)]
    first_ok = days[a.sma] if len(days) > a.sma else None
    if first_ok is None:
        raise SystemExit("not enough history for the SMA")
    end = days[-1]
    windows = [("long", first_ok, end), ("full 2021-26", pd.Timestamp("2021-01-01"), end),
               ("2021-01..2023-12", pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
               ("2024-07..2026-11", pd.Timestamp("2024-07-01"), end)]
    yields, ydef = liquid_yields()
    names = ["trend", "trend_nogold", "mix_60_40", "bh_equity", "bh_gold"]
    rows, curves = [], {}
    print(f"equity {a.equity}, gold {a.gold}, SMA{a.sma}, cost {a.cost_bps:g} bps per rupee traded; "
          f"data {days[0].date()}..{end.date()}")
    for wname, st, en in windows:
        if st < first_ok:
            st = first_ok
        for n in names:
            r = simulate(n, eq, gd, days, st, en, a.sma, a.cost_bps, yields, ydef)
            if r is None:
                continue
            s, rebal, pct_eq = r
            yrs = max((s.index[-1] - s.index[0]).days / 365.25, 1e-9)
            rows.append({"window": wname, "from": s.index[0].date(), "strategy": n, **stats(s),
                         "switches/yr": round(rebal / yrs, 1), "% days holding equity": round(pct_eq, 0)})
            if wname == "long":
                curves[n] = s
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for wname, g in t.groupby("window", sort=False):
        print(f"\n{wname}  (from {g['from'].iloc[0]})")
        print(g.drop(columns=["window", "from"]).to_string(index=False))
    if a.csv:
        t.to_csv(a.csv, index=False)
        print(f"\nsaved {a.csv}")
    if a.plot and curves:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed - no plot")
            return
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for n, s in curves.items():
            ax.plot(s.index, s.values / 1e5, label=n, linewidth=2 if n == "trend" else 1.2)
        ax.set_yscale("log")
        ax.set_ylabel("Rs lakh (log scale)")
        ax.set_title(f"Trend core vs buy-and-hold ({a.equity} / {a.gold}, Rs10L start)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()
