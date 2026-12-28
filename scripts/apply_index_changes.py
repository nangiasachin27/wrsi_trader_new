"""Fill the gaps between the archived Nifty 500 lists with NSE's real change dates.

config/universe_history.json only has the days on which the Internet Archive saved the list, with gaps of up
to 21 months. config/index_changes.json holds the changes and effective dates from NSE Indices press releases.
This script merges them, and links old share codes (ISIN) that died in a split or a rename to the code in use
today, so those members have prices again.

    python scripts/apply_index_changes.py                      # report only, writes nothing
    python scripts/apply_index_changes.py --write              # write (a .bak copy of each file is kept)
    python scripts/apply_index_changes.py --write --live-list  # also make the newest list the live scan list

Safe to run again: earlier results are undone first. Run it again after scripts/build_universe_history.py.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trader.core.universe_history import UniverseHistory  # noqa: E402

MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"


def load_master(src: str) -> dict[str, str]:
    """{isin: symbol} of the NSE shares that can be traded today."""
    df = pd.read_csv(src, compression="infer" if not src.startswith("http") else "gzip", low_memory=False)
    df = df[(df["exchange"] == "NSE_EQ") & (df["instrument_type"] == "EQUITY")]
    return {k.split("|", 1)[1]: str(s).strip() for k, s in zip(df["instrument_key"], df["tradingsymbol"])
            if "|" in str(k)}


def one_name_per_stock(uni: dict, master: dict[str, str]) -> dict[str, str]:
    """Older builds stored a share's second ISIN as an extra instrument "KSB_1023". Drop those and keep "KSB",
    with the live code. Returns {extra name: real name} where the extra one held the live code (= the prices)."""
    inst, live, moved = uni["instruments"], set(uni["lists"]["default"]), {}
    for name in [n for n in inst if re.fullmatch(r".+_\d{4}", n)]:
        base, isin = name[:-5], inst[name].split("|", 1)[-1]
        if base not in inst or not isin.endswith(name[-4:]) or inst[base].split("|", 1)[-1][:9] != isin[:9]:
            continue                                   # not the same share
        if isin in master and base not in live:
            inst[base] = inst[name]
            moved[name] = base
        del inst[name]
    return moved


def link_codes(hist: dict, uni: dict, master: dict[str, str]) -> dict[str, str]:
    """Old ISIN -> today's symbol, for members whose code is dead. The first 9 characters of an ISIN name the
    company and the share type and survive a split, so exactly one live code with them is the same share."""
    inst, live = uni["instruments"], set(uni["lists"]["default"])
    by_prefix: dict[str, list[str]] = {}
    for isin in master:
        by_prefix.setdefault(isin[:9], []).append(isin)
    linked = {}
    ever = {i for s in hist["snapshots"] for i in s["isins"]}
    for isin in sorted(ever - set(master)):
        new = by_prefix.get(isin[:9], [])
        if len(new) != 1:
            continue
        sym = master[new[0]]
        old_name = hist["names"].get(isin, {})
        if sym not in live:                            # never touch the code of a live-list stock
            inst[sym] = f"NSE_EQ|{new[0]}"
        if old_name.get("symbol") != sym:              # renamed: take over the new name, or it is not matched
            company = hist["names"].get(new[0], {}).get("company", old_name.get("company"))
            hist["names"][isin] = {**old_name, "symbol": sym, "company": company, "was": old_name.get("symbol")}
        linked[isin] = sym
    return linked


def merge(hist: dict, uni: dict, changes: dict, master: dict[str, str], path: Path) -> list[str]:
    """Insert one list per press release between the archived ones. Returns the symbols it could not find."""
    inst, names = uni["instruments"], hist["names"]
    path.write_text(json.dumps(hist), encoding="utf-8")
    uh = UniverseHistory(path, inst)
    by_code = {v.split("|", 1)[1]: k for k, v in inst.items() if v.startswith("NSE_EQ|")}

    def sym(isin: str) -> str:
        return uh.aliases.get(isin) or by_code.get(isin) or names.get(isin, {}).get("symbol", isin)

    by_symbol = {s: i for i, s in master.items()}
    unknown: set[str] = set()

    def code(s: str, nxt: dict[str, str]) -> str | None:
        if s in nxt:
            return nxt[s]
        if s in inst:
            return inst[s].split("|", 1)[1]
        for t in [s, *changes.get("new_symbols", {}).get(s, [])]:
            if t in by_symbol:                         # in the index only inside a gap: new to our files
                inst[t] = f"NSE_EQ|{by_symbol[t]}"
                names.setdefault(by_symbol[t], {"symbol": t, "company": t, "industry": ""})
                by_code[by_symbol[t]] = t
                return by_symbol[t]
        unknown.add(s)
        return None

    for r in changes["redate"]:
        for s in hist["snapshots"]:
            if s["date"] == r["from"]:
                s.update(date=r["to"], archived=r["from"])
    base = sorted(hist["snapshots"], key=lambda s: s["date"])
    out = [base[0]]
    for prev, nxt in zip(base, base[1:]):
        cur, ahead = set(prev["isins"]), {sym(i): i for i in nxt["isins"]}
        for e in sorted(changes["events"], key=lambda e: e["date"]):
            if prev["date"] < e["date"] < nxt["date"]:
                gone = set(e["out"]) | {t for s in e["out"] for t in changes.get("new_symbols", {}).get(s, [])}
                cur = {i for i in cur if sym(i) not in gone}
                have = {sym(i) for i in cur}
                cur |= {c for c in (code(s, ahead) for s in e["in"] if s not in have) if c}
                out.append({"date": e["date"], "isins": sorted(cur), "source": e["source"]})
        out.append(nxt)
    hist["snapshots"] = out
    return sorted(unknown)


def undo(hist: dict) -> None:
    hist["snapshots"] = [s for s in hist["snapshots"] if "source" not in s]
    for s in hist["snapshots"]:
        if "archived" in s:
            s["date"] = s.pop("archived")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write the files (default: report only)")
    ap.add_argument("--live-list", action="store_true", help="also set the live scan list to the newest index list")
    ap.add_argument("--master", default=MASTER_URL, help="Upstox instrument file (a URL or a local .csv/.csv.gz)")
    ap.add_argument("--config-dir", default=str(ROOT / "config"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data_cache"))
    a = ap.parse_args()
    cfg = Path(a.config_dir)
    files = {n: cfg / f"{n}.json" for n in ("universe_history", "universe", "sector_map")}
    hist, uni, sec = (json.loads(p.read_text(encoding="utf-8")) for p in files.values())
    changes = json.loads((cfg / "index_changes.json").read_text(encoding="utf-8"))
    print("reading Upstox's list of shares ...")
    master = load_master(a.master)
    if len(master) < 1000:
        sys.exit(f"only {len(master)} shares in the Upstox list, that cannot be right - nothing changed")

    tmp = cfg / "_universe_history.tmp"
    before = dict(uni["instruments"])
    undo(hist)
    try:
        moved = one_name_per_stock(uni, master)
        linked = link_codes(hist, uni, master)
        unknown = merge(hist, uni, changes, master, tmp)
        tmp.write_text(json.dumps(hist), encoding="utf-8")
        uh = UniverseHistory(tmp, uni["instruments"])
    finally:
        tmp.unlink(missing_ok=True)

    uni["lists"]["nifty500_pit"] = uh.all_symbols
    cache = Path(a.cache_dir)
    reuse = {n: b for n, b in moved.items() if (cache / f"{n}.csv").exists() and not (cache / f"{b}.csv").exists()}
    fresh = sorted(s for s, k in uni["instruments"].items()
                   if before.get(s) != k and s not in reuse.values() and not (cache / f"{s}.csv").exists())
    print(f"\n{'from':<12}{'stocks':>6}  source")
    for s, m in zip(hist["snapshots"], uh.sets):
        print(f"{s['date']:<12}{len(m):>6}  {'press release' if 'source' in s else 'archived list'}")
    d = [date.fromisoformat(s["date"]) for s in hist["snapshots"]]
    print(f"longest gap now: {max((y - x).days for x, y in zip(d, d[1:]))} days")
    print(f"\nold codes linked to a live share: {len(linked)}")
    print(f"price files reused under the real name: {', '.join(sorted(reuse.values())) or 'none'}")
    print(f"stocks whose prices must be fetched ({len(fresh)}): {', '.join(fresh) or 'none'}")
    if unknown:
        print(f"no longer listed, left out ({len(unknown)}): {', '.join(unknown)}")

    if a.live_list:
        new, old = uh.sets[-1], set(uni["lists"]["default"])
        print(f"\nlive list: +{len(new - old)} {', '.join(sorted(new - old))}\n           -{len(old - new)} "
              f"{', '.join(sorted(old - new))}")
        uni["lists"]["default"] = uni["lists"]["nifty500"] = sorted(new)
        ind = {**sec.get("historical_symbol_to_industry", {}), **sec["symbol_to_industry"]}
        for m in hist["names"].values():
            if m.get("industry"):
                ind.setdefault(m["symbol"], m["industry"])
        sec["symbol_to_industry"] = {s: ind.get(s, "Unknown") for s in sorted(new)}
        sec["historical_symbol_to_industry"] = {s: v for s, v in sorted(ind.items()) if s not in new}

    if not a.write:
        print("\nreport only, nothing written. Add --write to apply.")
        return 0
    hist["changes_applied"] = date.today().isoformat()
    for (n, p), obj in zip(files.items(), (hist, uni, sec)):
        if n == "sector_map" and not a.live_list:
            continue
        if not p.with_suffix(".json.bak").exists():    # keep the first original
            shutil.copy2(p, p.with_suffix(".json.bak"))
        p.write_text(json.dumps(obj, indent=1 if n == "universe_history" else 2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {p.name}")
    for n, b in reuse.items():
        shutil.copy2(cache / f"{n}.csv", cache / f"{b}.csv")
    if fresh:
        print(f"\nnext, fetch their prices:\n  python scripts/fetch_history.py --symbols {','.join(fresh)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
