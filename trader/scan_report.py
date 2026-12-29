"""Console report of the screener (`python -m trader.cli scan`), redesigned 2026-12-26 for reading.

Per strategy: 1 WHAT TO BUY (one line per stock, best first), 2 CHECKS (the information columns),
3 HOW TO TRADE (each rule once). Then blocked signals and the divergence + range shift list. A short key
closes the report; --explain prints the full meaning of every column, --wide each stock's full exit text.
Every value is also in the --csv file.
"""
from __future__ import annotations

import re
import shutil
import textwrap
from datetime import date

import pandas as pd

DIV = {"Bullish": "Bull", "Bearish": "BEAR", "None": "-"}

EXPLAIN = """
pick        how divergence orders the list (see 'Choosing'); '#' is the engine's own rank by score
buy above   buy only if the price trades above this level (the alert candle's high). '-' = buy at the next open
close       the signal day's close; stop = first stop; risk = distance from the buy price to the stop
target 1    first price target; 'type' says how it was set:
            swing high   the previous swing high
            2R           the swing high was too close, so 2 x the risk
            1R, then 2R  no usable swing high above in the lookback: checkpoint at 1R, then the 2R price
qty, value  suggested size for a fresh book of the stated capital, at the buy price. The engine re-sizes at the
            actual fill. qty 0 = the trade would be under the minimum size or over the per-position cap
age         gfs / agfs: sessions since the daily RSI made its support low ('support' = that day and its RSI). 1 = RSI
            turned up today. A lower RSI low is a new support. 'moved' = the close's move from the support day.
            Other strategies: sessions in a row the rules have passed, 1 = fresh. For 2+, 'since' is the
            first day and 'moved' the close's move from then. Filters are not re-checked for earlier days
div D/W/M   RSI divergence on the daily / weekly / monthly chart, completed bars only.
            Peaks and lows are CLOSING prices, not wicks. BEAR = higher closing peak, lower RSI. Bull = lower
            closing low, higher RSI. A peak counts once 3 later sessions (2 weeks / months) closed no higher
shift       RSI range shift at the strategy's own level (gfs 40, agfs 60): RSI was below it, crossed, came back and
            held. div+shift = a bullish daily divergence and a shift at 40 on the same low (rare)
ATH         NEW = today's high is the highest on record; near = the close is within --ath-pct of it.
            'from ATH' = close vs that high; 'ATH date' = when it was made
delta %     ESTIMATED buying minus selling volume from 1-minute candles, % of the volume (-100..+100). 'shares' is the
            same in shares, 'days' the sessions added up. + = buying pressure. Not true bid/ask delta. Information
            only: on gfs signals of 2022-26 a higher delta did not give better trades
div+shift   the list at the end: price lower low, RSI higher low, and that RSI low held 40. age 1 = first day, buy at the
list        next open. 'entry' = that open ('~' = today's close, the open is still to come). At another buy price:
            R = your price - first stop, 3R level = price + 3 x R, stop after 3R = price + R
"""


def _width() -> int:
    return max(100, min(149, shutil.get_terminal_size((140, 40)).columns - 1))


def _say(text: str, indent: str = "  ", hang: str | None = None) -> None:
    print(textwrap.fill(text, _width(), initial_indent=indent, subsequent_indent=indent if hang is None else hang,
                        break_long_words=False, break_on_hyphens=False))


def _num(v, nd: int = 2, sign: bool = False, comma: bool = False, tail: str = "") -> str:
    if v is None or v != v or v == "" or v == "-":
        return "-"
    return f"{float(v):{'+' if sign else ''}{',' if comma else ''}.{nd}f}{tail}"


def _day(v) -> str:
    if v is None or v != v or v in ("", "-"):
        return "-"
    return pd.Timestamp(v).strftime("%d-%b-%y")


def table(head: list[str], rows: list[list[str]], left: tuple[str, ...] = (), indent: str = "  ") -> None:
    """Plain aligned table with a rule under the header; columns in `left` are left-aligned."""
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]
    line = lambda r: indent + "  ".join(c.ljust(n) if h in left else c.rjust(n)          # noqa: E731
                                        for c, n, h in zip(r, w, head)).rstrip()
    print(line(head))
    print(indent + "  ".join("-" * n for n in w))
    for r in rows:
        print(line(r))


def _title(text: str) -> None:
    print(f"\n{text}\n{'=' * len(text)}")


def _get(r, k):
    v = r.get(k)
    return None if v is None or v != v else v


def _buy_table(g: pd.DataFrame) -> None:
    pick, tgt = "pick" in g and (g["pick"] != "-").any(), g["target"].notna().any()
    head = (["pick"] if pick else []) + ["#", "stock", "age", "close", "buy above", "stop", "risk"] + \
        (["target 1", "gain", "type"] if tgt else []) + ["qty", "value Rs"]
    rows = []
    for r in g.to_dict("records"):
        kind, t2 = _get(r, "target_type") or "-", _get(r, "target_2")
        rows.append(([str(r["pick"])] if pick else [])
                    + [_num(_get(r, "rank"), 0), r["symbol"], str(_get(r, "age") or "-"), _num(r["signal_close"]),
                       _num(_get(r, "entry_min")), _num(r["stop"]), _num(_get(r, "risk_pct"), 1, tail="%")]
                    + ([_num(_get(r, "target")), _num(_get(r, "target_pct"), 1, tail="%"),
                        kind + (f" {t2:.2f}" if t2 else "")] if tgt else [])
                    + [str(r["qty"]), _num(r["value"], 0, comma=True)])
    table(head, rows, left=("pick", "stock", "type"))


def _check_table(g: pd.DataFrame) -> None:
    has = set(g.columns)
    shift = "range_shift" in has and (g["range_shift"] != "-").any()
    delta = "delta" in has and g["delta"].notna().any()
    sup = "support_rsi" in has and g["support_rsi"].notna().any()
    aged = not sup and "age" in has and g["first_seen"].notna().any() and (g["age"].astype(str) != "1").any()
    head = ["stock", "score"] + (["div D", "W", "M"] if "div_D" in has else []) + (["shift"] if shift else []) + \
        (["div+shift"] if "div_shift" in has else []) + (["ATH", "from ATH", "ATH date"] if "ath" in has else []) + \
        (["delta %", "shares", "days"] if delta else []) + (["since", "moved"] if aged else []) + \
        (["support", "RSI", "moved"] if sup else [])
    rows = []
    for r in g.to_dict("records"):
        old = str(_get(r, "age") or "1") != "1"
        rows.append([r["symbol"], _num(r["score"], 2)]
                    + ([DIV.get(r[c], str(r[c])) for c in ("div_D", "div_W", "div_M")] if "div_D" in has else [])
                    + ([str(r["range_shift"])] if shift else [])
                    + ([str(r["div_shift"])] if "div_shift" in has else [])
                    + ([{"NEW ATH": "NEW", "near ATH": "near"}.get(_get(r, "ath") or "", "-"),
                        _num(_get(r, "from_ath_pct"), 1, tail="%"), _day(_get(r, "ath_date"))] if "ath" in has else [])
                    + ([_num(_get(r, "delta_pct"), 1, sign=True), _num(_get(r, "delta"), 0, sign=True, comma=True),
                        str(_get(r, "delta_days") or "-")] if delta else [])
                    + ([_day(_get(r, "first_seen")) if old else "today",
                        _num(_get(r, "run_pct"), 1, sign=True, tail="%") if old else "-"] if aged else [])
                    + ([_day(_get(r, "first_seen")), _num(_get(r, "support_rsi"), 1),
                        _num(_get(r, "run_pct"), 1, sign=True, tail="%")] if sup else []))
    table(head, rows, left=("stock", "ATH"))


def _entry_rules(g: pd.DataFrame) -> tuple[list[str], list[tuple[str, str]]]:
    """(the shared entry rule(s), per-stock extras). Prices are replaced by the column names of the table."""
    rules, extra = [], []
    for r in g.to_dict("records"):
        head, _, t1 = str(r["entry"]).partition("; target 1 = ")
        if _get(r, "entry_min"):
            head = re.sub(r"(buy-stop at|opens above) [\d.]+ \(alert high\)", r"\1 the 'buy above' price (alert high)", head)
        if head not in rules:
            rules.append(head)
        if "opens above" in t1:
            extra.append((r["symbol"], f"target 1 = {t1}"))
    return rules, extra


def _strategy_block(st: str, g: pd.DataFrame, note: str | None, wide: bool) -> None:
    _title(f"{st.upper()}: {len(g)} stock(s)")
    print("\n  1. WHAT TO BUY (best first)")
    _buy_table(g)
    if note:
        print()
        _say(f"Choosing: {note}", hang="            ")
    print("\n  2. CHECKS (information, same order)")
    _check_table(g)
    if "div_detail" in g and g["div_detail"].astype(bool).any():
        print("\n  Divergence, the two swings compared:")
        for r in g[g["div_detail"].astype(bool)].itertuples():
            _say(f"{r.symbol:<12} {r.div_detail}", hang=" " * 15)
    print("\n  3. HOW TO TRADE")
    rules, extra = _entry_rules(g)
    for t in rules:
        _say(f"Entry: {t}", hang="         ")
    _say(f"Exit:  {g['exit_rules'].iloc[0]}", hang="         ")
    if g["target"].notna().any():
        _say("Targets are worked out again from the actual fill price.", indent="         ")
    if extra:
        print("  Target 1 if the fill is higher than planned:")
        for s, t in extra:
            _say(f"{s:<12} {t}", hang=" " * 15)
    if wide:
        print("\n  Full exit plan per stock:")
        for r in g.itertuples():
            _say(f"{r.symbol:<12} {r.exit_mechanism}", hang=" " * 15)


def print_scan(asof: date, cands: pd.DataFrame, filt: pd.DataFrame, enabled: list[str], base_capital: float,
               wide: bool = False, risk_pct: float = 0.0, max_pos_pct: float = 0.0, notes: dict | None = None) -> None:
    print(f"\nSCREENER  signal day {pd.Timestamp(asof):%a %d-%b-%Y}   strategies: {', '.join(enabled) or 'none'}")
    print(f"{len(cands)} CANDIDATE(S)")
    if cands.empty:
        print("  none")
    else:
        tot = float(cands["value"].sum())
        print(f"Sizes for a fresh Rs{base_capital / 1e5:g}L book: risk {risk_pct:g}% (Rs{base_capital * risk_pct / 100:,.0f}) "
              f"a trade, max {max_pos_pct:g}% (Rs{base_capital * max_pos_pct / 100:,.0f}) a stock")
        print(f"Buying all would need Rs{tot:,.0f} ({tot / base_capital * 100:.0f}% of the book)"
              + (": take them from the top until the money runs out" if tot > base_capital else ""))
        zero = cands.loc[cands["qty"] == 0, "symbol"]
        if len(zero):
            print(f"Too small or over the cap at this capital (qty 0): {', '.join(zero)}")
        ordered = set(cands.loc[cands["pick"] != "-", "strategy"]) if "pick" in cands else set()
        for st in cands["strategy"].unique():
            note = None
            if "div_D" in cands and (st not in ("gfs", "agfs") or st in ordered):   # those two describe an ordered list
                note = (notes or {}).get(st, "divergence not tested here, information only")
            _strategy_block(st, cands[cands["strategy"] == st], note, wide)
        if "ath" in cands and "ath_full" in cands:
            part = cands[cands["ath"].notna() & ~cands["ath_full"].fillna(False).astype(bool)]
            if len(part):
                print()
                _say(f"WARNING: the all-time high of {len(part)} stock(s) was checked in the cache only (no "
                     f"UPSTOX_ACCESS_TOKEN or the fetch failed); it goes back only to {part['ath_since'].min()}")
        if "delta" in cands and cands["delta"].isna().any():
            print()
            who = "any stock (columns left out)" if cands["delta"].isna().all() else \
                ", ".join(cands.loc[cands["delta"].isna(), "symbol"])
            _say(f"No delta for {who}: no UPSTOX_ACCESS_TOKEN, no "
                 f"minute data, or the day's candles are not final yet")
    _title(f"BLOCKED BY A FILTER: {len(filt)}")
    if filt.empty:
        print("  none")
    else:
        for r in filt.itertuples():
            _say(f"{r.symbol:<12} {r.strategy}, {r.blocked_by}: {r.reason}", hang=" " * 15)


def print_divergence_shift(df: pd.DataFrame, n_symbols: int, calendar=None) -> None:
    _title(f"DIVERGENCE + RANGE SHIFT, daily: all {n_symbols} stocks, not tied to a strategy")
    new = df[df["age"] == 1] if not df.empty else df
    old = df[df["age"] > 1] if not df.empty else df
    print(f"\n  NEW TODAY, buy at the next open ({len(new)})")
    if new.empty:
        print("  none")
    else:
        table(["stock", "close", "entry", "first stop", "risk", "3R level", "stop after 3R", "exit by"],
              [[r.symbol, _num(r.close), r.entry, _num(r.first_stop), _num(r.risk_pct, 1, tail="%"), _num(r.level_3R),
                _num(r.stop_after_3R), _day(r.exit_by)] for r in new.itertuples()], left=("stock",))
        for r in new.itertuples():
            _say(f"{r.symbol:<12} {r.why}" + ("; an earlier setup of this stock is still open below"
                                               if r.symbol in set(old["symbol"]) else ""), hang=" " * 15)
    print(f"\n  STILL OPEN if bought on the first day, too late to buy now ({len(old)})")
    if old.empty:
        print("  none")
    else:
        o = old.assign(sell=old["status"].str.startswith("SELL")).sort_values(["sell", "age"], ascending=[False, True])
        table(["stock", "since", "age", "entry", "close", "gain", "first stop", "risk", "3R level", "stop now", "exit by", "what to do"],
              [[r.symbol, _day(r.since), str(r.age), r.entry, _num(r.close), _num(r.gain_pct, 1, sign=True, tail="%"),
                _num(r.first_stop), _num(r.risk_pct, 1, tail="%"), _num(r.level_3R), _num(r.stop_now), _day(r.exit_by),
                _action(r.status)] for r in o.itertuples()], left=("stock", "what to do"))
    if not df.empty:
        print()
        _say("Exit rule: (1) a CLOSE below the stop = sell at the next open. (2) At the 3R level do not sell, raise the "
             "stop to entry + 1R. (3) Sell what is left on the 'exit by' date (session 60).", hang="             ")
        _say("Paper trades only: most of these lose, the winners are bigger.")
        last = max(df["exit_by"])
        if calendar is not None and calendar.holidays and last[:4] > str(max(calendar.holidays).year):
            _say(f"config/holidays.json has no {last[:4]} holidays yet, so 'exit by' can be a few sessions early (update "
                 f"it with scripts/fetch_holidays.py).")


def _action(status: str) -> str:
    if status == "holding, first stop":
        return "hold"
    m = re.match(r"3R reached (\S+): stop now", status)
    return f"hold, 3R reached {_day(m[1])}" if m else status


def print_key(explain: bool = False) -> None:
    if explain:
        _title("WHAT EVERY COLUMN MEANS")
        print(EXPLAIN.strip("\n"))
        return
    _title("KEY")
    print("  age = sessions since the RSI support, 1 = fresh | R = the risk, entry minus first stop | BEAR / Bull = bearish / bullish divergence\n"
          "  shift = RSI held the strategy's level after crossing it | delta = buying minus selling volume (estimate)\n"
          "  Every column explained: add --explain.  Full exit text per stock: --wide.  Everything as a file: --csv NAME.csv")
