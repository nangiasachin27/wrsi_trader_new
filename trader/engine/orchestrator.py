from __future__ import annotations

import logging
from datetime import date, timedelta

from trader.brokers.base import Broker
from trader.brokers.paper import compute_fees
from trader.core.calendar import TradingCalendar
from trader.core.config import Settings
from trader.core.models import Lot, PendingOrder, Position, Signal
from trader.data.base import DataProvider
from trader.filters.base import Filter, build_filter
from trader.portfolio.state import Portfolio, StateStore
from trader.risk.capital import CapitalManager
from trader.risk.sizing import effective_risk, size_add, size_entry, total_open_risk
from trader.strategies.base import SymbolContext, build_strategy

log = logging.getLogger(__name__)


class DataHealthError(RuntimeError):
    """Live EOD/open refused to run on stale or missing market data (strict_data mode)."""


class Engine:
    """Two phases per trading day, both idempotent:
       run_eod(d)  : after close - manage positions, scan universe, write pending orders for d+1
       run_open(d) : right after open - validate (Rule 3), size, execute pending orders for d"""

    def __init__(self, settings: Settings, provider: DataProvider, broker: Broker,
                 store: StateStore, calendar: TradingCalendar):
        self.s, self.provider, self.broker, self.store, self.cal = settings, provider, broker, store, calendar
        self.capital = CapitalManager(settings.risk)
        self.strategies = {n: build_strategy(n, c) for n, c in settings.strategies.items() if c["enabled"]}
        intraday = [n for n, st in self.strategies.items() if st.intraday]
        if intraday and not getattr(broker, "simulates_fills", False):
            # Intraday mode books fills from the session's OHLC after the close - valid for paper
            # and backtests only. Live needs the buy-stop / stop-loss / limit orders placed at the
            # broker before the session, which is not built yet.
            raise RuntimeError(f"strategies {intraday} use execution.mode 'intraday', which is "
                               f"simulated and needs a paper broker; {type(broker).__name__} can't run it")
        self.filters: dict[str, Filter] = {n: build_filter(n, c) for n, c in settings.filters.items()}
        # Backlog item from the 2026-10-25 session: a filter that needs a per-strategy
        # PARAMETER (regime_match's tag, market_efficiency's threshold override) reads it from
        # the originating strategy's own config, bound here once - see Filter.bind_strategy_cfgs
        # (trader/filters/base.py) for the full rationale. Only enabled strategies are included
        # (a disabled one never produces a candidate signal, so it's never looked up).
        strategy_cfgs = {n: s.cfg for n, s in self.strategies.items()}
        for filt in self.filters.values():
            filt.bind_strategy_cfgs(strategy_cfgs)
        self._status_logged = False
        # Live EOD/open set this (trader.cli); backtests leave it off. When on, run_eod refuses
        # to save state if too few symbols got today's bar, and run_open if quotes are missing.
        self.strict_data = False
        # Point-in-time index membership (system_config.universe_history): entries only for
        # stocks that were in the index on that day; exits/holds are never restricted.
        uh = settings.system.get("universe_history") or {}
        self.pit = None
        if uh.get("enabled"):
            from trader.core.config import ROOT
            from trader.core.universe_history import UniverseHistory
            self.pit = UniverseHistory(ROOT / uh.get("path", "config/universe_history.json"),
                                       settings.universe["instruments"], uh.get("gap_fill", "none"))
            # only symbols that were ever members can be entered (aliased old ISINs resolve to
            # today's symbols); scan_list is no longer needed for scanning
            scan = list(self.pit.all_symbols)
            data = getattr(provider, "data", None)
            if isinstance(data, dict):        # backtest: members without bars cannot be traded
                nodata = sorted(x for x in scan if x not in data)
                scan = [x for x in scan if x in data]
                if nodata:
                    log.warning("UNIVERSE HISTORY: %d of %d ever-members have no cached bars and are "
                                "left out (residual survivorship bias): %s%s", len(nodata), len(self.pit.all_symbols),
                                ", ".join(nodata[:15]), " ..." if len(nodata) > 15 else "")
            self._pit_scan = scan
            tradable = set(scan)
            for f in self.filters.values():           # percentile filters rank vs that day's members
                if hasattr(f, "universe_fn"):
                    f.universe_fn = lambda d, _t=tradable: sorted(self.pit.members(d) & _t)
            log.warning("UNIVERSE HISTORY on (gap_fill %s): %d snapshots %s..%s, %d symbols ever in the "
                        "index, %d tradable", self.pit.gap_fill, len(self.pit.dates), self.pit.dates[0],
                        self.pit.dates[-1], len(self.pit.all_symbols), len(scan))
        self._seen: set[str] = set()
        self._fresh: set[str] = set()
        # Idle-cash sleeve (risk_config portfolio.cash_sleeve; off = None = original behaviour)
        self.sleeve = None
        sc = settings.risk["portfolio"].get("cash_sleeve") or {}
        if sc.get("enabled"):
            from trader.portfolio.sleeve import CashSleeve
            self.sleeve = CashSleeve(sc, provider, broker, store, settings.system["execution"]["slippage_bps"])

    # ---- helpers ---------------------------------------------------------------------------
    def _ctx(self, sym: str, asof: date) -> SymbolContext | None:
        self._seen.add(sym)
        try:
            df = self.provider.get_daily(sym, asof)
        except Exception as e:  # one symbol's data problem must not abort the whole EOD
            log.error("%s: data fetch failed - skipped (%s)", sym, e)
            return None
        if df.empty or df.index[-1].date() != asof:
            log.warning("%s: no bar for %s (last=%s) - skipped", sym, asof, None if df.empty else df.index[-1].date())
            return None
        self._fresh.add(sym)
        return SymbolContext(sym, df, asof, self.cal)

    def _check_data_health(self, asof: date, pf: Portfolio) -> None:
        """strict_data only. Fail the run (nothing saved) when fewer than
        system.data.min_fresh_pct % of the symbols looked at today got a bar dated `asof` - the
        signature of an expired token or an API outage, where every fetch falls back to cached
        bars and EOD would otherwise 'succeed' without marking prices or checking stops."""
        seen, fresh = len(self._seen), len(self._fresh)
        pct = 100.0 * fresh / seen if seen else 100.0
        min_pct = float(self.s.system["data"].get("min_fresh_pct", 90))
        stale_held = sorted(set(pf.positions) - self._fresh)
        self.store.journal(date=asof, event="DATA_HEALTH", symbols=seen, fresh=fresh,
                           fresh_pct=round(pct, 1), stale_held=stale_held)
        if pct < min_pct:
            sample = ", ".join(sorted(self._seen - self._fresh)[:8])
            raise DataHealthError(
                f"only {fresh}/{seen} symbols ({pct:.0f}%) have a bar for {asof} - below "
                f"min_fresh_pct {min_pct:g}%. Nothing was saved. Likely an expired/invalid Upstox "
                f"token or an API outage. Stale e.g.: {sample}"
                + (f". Held positions without fresh data (stops NOT checked): {', '.join(stale_held)}"
                   if stale_held else ""))
        if stale_held:
            log.error("DATA HEALTH %s: held positions without a bar today - stops not checked: %s",
                      asof, ", ".join(stale_held))
        log.info("DATA HEALTH %s: %d/%d symbols fresh (%.1f%%)", asof, fresh, seen, pct)

    def _order(self, sig: Signal, exec_date: date) -> PendingOrder:
        log.info("SIGNAL %-5s %-12s %s -> exec %s | %s",
                 sig.action, sig.symbol, sig.asof, exec_date, sig.reason)
        return PendingOrder(sig.symbol, sig.strategy, sig.action, sig.asof, exec_date.isoformat(),
                            sig.reason, sig.score, sig.stop, sig.ref_price, sig.meta)

    def _universe(self, name: str) -> list[str]:
        if self.pit is not None:          # scan everything that was ever a member; filter per day
            return self._pit_scan
        return self.s.universe["lists"][self.s.strategies[name]["universe"]]

    # ---- EOD -------------------------------------------------------------------------------
    def _log_filter_status(self) -> None:
        if self._status_logged:  # backtests call run_eod once per simulated day - print the header once
            return
        self._status_logged = True
        log.info("STRATEGIES: %s", ", ".join(self.strategies) or "none")
        on = [(n, f) for n, f in self.filters.items() if f.enabled]
        off = [n for n, f in self.filters.items() if not f.enabled]
        log.info("FILTERS ON (%d):", len(on))
        for n, f in on:
            log.info("  + %-15s %s", n, f.describe())
        log.info("FILTERS OFF (%d): %s", len(off), ", ".join(off) or "none")

    def run_eod(self, asof: date) -> list[PendingOrder]:
        self._log_filter_status()
        self._seen, self._fresh = set(), set()
        pf = self.store.load_portfolio(self.capital.initial_cash())
        nxt, orders, exiting = self.cal.next_trading_day(asof), [], set()
        max_adds = self.s.risk["pyramiding"]["max_adds"]

        gtt = (self.s.system.get("execution") or {}).get("stop_orders", "close") == "gtt"
        for sym, pos in list(pf.positions.items()):
            ctx = self._ctx(sym, asof)
            if ctx is None:
                continue
            strat = self.strategies[pos.strategy]
            # Resting orders (intraday-mode strategies only) fill DURING today's session, so they
            # are settled before anything that looks at today's close.
            if strat.intraday and self._intraday_fills(pf, pos, ctx, strat, asof) == "EXIT":
                continue
            if gtt and not strat.intraday and self._gtt_stop(pf, pos, ctx, asof):
                continue
            self._manage(pos, ctx, strat, nxt, orders, exiting, max_adds)

        slots = self.s.risk["portfolio"]["max_positions"] - (len(pf.positions) - len(exiting))
        for filt in self.filters.values():
            filt.prepare(asof, self.provider)
        # Portfolio-level regime throttle (config/filters/regime_exposure.json, disabled by
        # default): while NIFTY500 is not bullish, cap the slots granted to NEW entries (and
        # optionally scale their risk via meta.risk_scale, consumed by _buy). Held positions above
        # the cap are never sold - they just block new entries until exits bring the count down.
        regime = self.filters.get("regime_exposure")
        risk_scale = 1.0
        if regime is not None and getattr(regime, "throttled", None) and regime.throttled():
            max_pos = self.s.risk["portfolio"]["max_positions"]
            eff_max = regime.max_positions_cap(max_pos)
            slots = min(slots, eff_max - (len(pf.positions) - len(exiting)))
            risk_scale = regime.risk_scale()
            log.info("REGIME THROTTLE %s: max_positions %d -> %d for new entries, entry risk x%.2f | %s",
                     asof, max_pos, eff_max, risk_scale, regime.reason())
            self.store.journal(date=asof, event="REGIME_THROTTLE", max_positions=eff_max,
                               risk_scale=risk_scale, reason=regime.reason())

        cands: list[Signal] = []
        for name, strat in self.strategies.items():
            members = self.pit.members(asof) if self.pit is not None else None
            scan = self._universe(name)
            strat.prepare(asof, self.provider, scan if members is None else [x for x in scan if x in members])
            for sym in scan:
                if sym in pf.positions or any(c.symbol == sym for c in cands):
                    continue
                if members is not None and sym not in members:
                    continue                  # not in the index on this day: no new entry
                ctx = self._ctx(sym, asof)
                if not ctx:
                    continue
                sig = strat.entry_signal(ctx)
                if not sig:
                    log.debug("SCAN  %-12s no entry signal (%s)", sym, name)
                    continue
                # Overlay filters, applied identically regardless of which strategy produced
                # this candidate: every enabled, non-excluded filter must pass. `exclude_filters`
                # is the strategy's OWN config (backlog item from the 2026-10-25 session,
                # replacing the old per-filter exempt_strategies/applicable_strategies/
                # applicable_regimes maps) - a filter named there is skipped entirely for this
                # strategy's candidates: it never runs, never scores, never gates. See
                # trader/filters/base.py's class docstring.
                #
                # Ranking score (backlog item from the 2026-10-26 session - see
                # Filter.max_score()'s docstring for the full rationale): signal.score is the
                # AVERAGE of score/max_score() across every non-excluded filter that actually
                # scores (max_score() > 0) - NOT a raw sum. Summing used to systematically favor
                # whichever strategy's winning combo happened to include more scoring filters or
                # filters with a wider native scale (e.g. trend_strength's 0-2 vs sector_regime's
                # 0-1), independent of actual signal quality - confirmed as the dominant driver
                # of pullback_ma's near-total starvation (max possible raw score of 1, vs
                # sr_reversal's 4) when all 5 strategies ran together sharing max_positions. A
                # pure pass/fail gate (resistance/market_regime/regime_match, max_score()==0) is
                # excluded from the average entirely, not counted as a zero - it was never meant
                # to carry ranking weight, only gate.
                excluded = strat.cfg.get("exclude_filters", [])
                blocked_by, results, score_fracs = None, {}, []
                for fname, filt in self.filters.items():
                    if fname in excluded:
                        continue
                    res = filt.evaluate(sig, ctx)
                    results[fname] = res
                    fmax = filt.max_score()
                    # contributes_to_score (2026-10-29): a per-CANDIDATE opt-out, distinct from
                    # fmax>0 (a per-FILTER one). A filter can have a genuine "no information"
                    # case for this specific candidate (e.g. candlestick.py when no pattern
                    # matched at all) - see FilterResult's own docstring for why averaging that
                    # in as a flat 0 is the same bias already fixed twice elsewhere, confirmed by
                    # a controlled A/B. Default True, so every other filter's behavior is
                    # unchanged.
                    if fmax > 0 and res.contributes_to_score:
                        score_fracs.append(res.score / fmax)
                    if not res.passed and blocked_by is None:
                        blocked_by = fname
                # No scoring filter for this candidate (all excluded): system.ranking.unscored_score.
                # 0.0 (default, original behaviour) ranks it below EVERY scored candidate, so a
                # strategy with no ranking filter is starved of slots whenever others compete;
                # 0.5 = neutral (mid-scale) so it competes evenly. Found 2026-12-05: pullback_ma
                # without sector_regime and new_high_momentum without filters got ~0 trades.
                sig.score = (sum(score_fracs) / len(score_fracs) if score_fracs
                             else float(self.s.system.get("ranking", {}).get("unscored_score", 0.0)))
                # A strategy's own ranking preference (2026-12-12, gfs family: green alert candles
                # ahead of red ones). Absent = 0, so every other strategy ranks exactly as before.
                sig.score += float(sig.meta.get("rank_bonus") or 0.0)
                sig.meta["filters"] = {k: {"passed": r.passed, "reason": r.reason, "score": r.score, **r.meta}
                                       for k, r in results.items()}
                if blocked_by:
                    log.debug("SCAN  %-12s blocked by filter '%s': %s", sym, blocked_by, results[blocked_by].reason)
                    self.store.journal(date=asof, symbol=sym, event="ENTRY_FILTERED", strategy=name,
                                       filter=blocked_by, reason=results[blocked_by].reason)
                    continue
                cands.append(sig)

        cands.sort(key=lambda s: (-s.score, -s.meta.get("rsi_w", 0.0)))
        # Full post-filter, pre-slot shortlist for this eod, one record per candidate, each
        # tagged with its own strategy and rank - added 2026-10-27 specifically so the day's
        # ~N qualifying candidates can be audited by hand (symbol + strategy + score) without
        # reconstructing them from the ENTRY_SKIPPED winners text, which only ever carried a
        # symbol and was never tagged with which strategy produced it. This event fires even on
        # a day with zero competition (candidates <= free slots), unlike ENTRY_SKIPPED.
        if cands:
            self.store.journal(date=asof, event="SHORTLIST", n_candidates=len(cands), n_slots=max(slots, 0),
                               candidates=[{"rank": i, "symbol": s.symbol, "strategy": s.strategy,
                                            "score": round(s.score, 4), "taken": i <= max(slots, 0)}
                                           for i, s in enumerate(cands, 1)])
        if cands:
            log.info("ENTRY RANKING %s: %d candidate(s), %d slot(s) available",
                     asof, len(cands), max(slots, 0))
            log.info("  %-3s %-12s %6s %6s %6s %10s %5s  %s",
                     "#", "SYMBOL", "SCORE", "wRSI", "mRSI", "ATH_DIST%", "CUP", "RESULT")
            for i, sig in enumerate(cands, 1):
                q = sig.meta.get("filters", {}).get("quality", {})
                ath = f"{q['ath_dist_pct']:.1f}" if "ath_dist_pct" in q else "n/a"
                cup = "Y" if q.get("cup_ok") else ("N" if "cup_ok" in q else "n/a")
                taken = "TAKEN" if i <= max(slots, 0) else "no free slot"
                log.info("  %-3d %-12s %6.2f %6.1f %6.1f %10s %5s  %s",
                         i, sig.symbol, sig.score, sig.meta.get("rsi_w", 0), sig.meta.get("rsi_m", 0),
                         ath, cup, taken)
        for sig in cands[:max(slots, 0)]:
            if risk_scale != 1.0:
                sig.meta["risk_scale"] = risk_scale
            strat = self.strategies[sig.strategy]
            if strat.intraday:
                self._enter_intraday(pf, sig, strat, asof, nxt, orders, exiting, max_adds)
            else:
                orders.append(self._order(sig, nxt))
        n_slots = max(slots, 0)
        winners = ", ".join(f"{c.symbol}[{c.strategy}](score {c.score:g}, wRSI {c.meta.get('rsi_w', 0):.1f})"
                            for c in cands[:n_slots]) or f"none - {len(pf.positions)} positions already held"
        for rank, sig in enumerate(cands[n_slots:], start=n_slots + 1):
            why = (f"no free slot: ranked #{rank} of {len(cands)} (score {sig.score:g}, "
                   f"wRSI {sig.meta.get('rsi_w', 0):.1f}); {n_slots} slot(s) went to: {winners}")
            log.info("SIGNAL ENTRY %-12s skipped: %s", sig.symbol, why)
            self.store.journal(date=asof, symbol=sig.symbol, event="ENTRY_SKIPPED", strategy=sig.strategy, why=why)

        if self.strict_data:
            self._check_data_health(asof, pf)      # raises before anything is saved
        # Trend-aware gross cap: record tonight's market-trend reading (journal GROSS_REGIME + log)
        # so it is visible in every EOD run; tomorrow's buys read the same session's state.
        if (self.s.risk["portfolio"].get("regime_gross_exposure") or {}).get("enabled"):
            try:
                self._regime_gross_pct(asof)
            except Exception as e:  # noqa: BLE001 - a reporting step must never block EOD
                log.warning("GROSS REGIME %s: could not evaluate (%s)", asof, e)
        if self.sleeve is not None:
            self.sleeve.eod(pf, asof)
        self.store.save_pending(orders)
        self.store.save_portfolio(pf)
        self.store.append_equity(asof, pf)
        log.info("EOD %s: %d pending orders, equity %.0f", asof, len(orders), pf.equity())
        return orders

    # ---- OPEN ------------------------------------------------------------------------------
    def run_open(self, asof: date) -> None:
        pf = self.store.load_portfolio(self.capital.initial_cash())
        pending = self.store.load_pending()
        iso = asof.isoformat()
        due = [o for o in pending if o.exec_date == iso]
        keep = [o for o in pending if o.exec_date > iso]
        for o in (o for o in pending if o.exec_date < iso):
            self.store.journal(date=asof, symbol=o.symbol, event="STALE_DROPPED", action=o.action)
        if not due and self.sleeve is None:
            log.info("OPEN %s: no pending orders due", asof)
            self.store.save_pending(keep)
            return

        syms = sorted({o.symbol for o in due})
        gold = self.sleeve.gold_symbol if self.sleeve is not None else None
        quote_syms = syms + ([gold] if gold and gold not in syms else [])
        opens = self.provider.get_open_quotes(quote_syms, asof) if quote_syms else {}
        missing = [x for x in syms if opens.get(x) is None]
        if missing:
            log.error("OPEN %s: no opening quote for %s", asof, ", ".join(missing))
        if self.strict_data and len(missing) * 2 > len(syms):
            raise DataHealthError(f"no opening quote for {len(missing)}/{len(syms)} symbols with orders "
                                  f"due ({', '.join(missing[:8])}) - nothing was executed or saved. "
                                  f"Likely an expired Upstox token, an API outage, or a run before 09:15 IST.")
        prev_day = asof - timedelta(days=1)

        for o in (o for o in due if o.action == "EXIT"):
            px = opens.get(o.symbol)
            if px is None or o.symbol not in pf.positions:
                if o.symbol in pf.positions:  # never lose an exit: retry next session
                    o.exec_date = self.cal.next_trading_day(asof).isoformat()
                    keep.append(o)
                continue
            self._close_position(pf, o.symbol, o.strategy, px, asof, o.reason)

        for o in (o for o in due if o.action == "TRIM"):
            px = opens.get(o.symbol)
            pos = pf.positions.get(o.symbol)
            if pos is None:          # fully exited by an EXIT processed above - nothing to trim
                continue
            if px is None:           # no quote: retry next session, same policy as EXIT
                o.exec_date = self.cal.next_trading_day(asof).isoformat()
                keep.append(o)
                continue
            self._trim(pf, pos, o, px, asof)

        # Idle-cash sleeve: gold units count as cash while buys are sized, then the sleeve is
        # re-sized to what the buys left over (net change traded only).
        held = self.sleeve.release(pf, opens) if self.sleeve is not None else 0
        for o in sorted((o for o in due if o.action in ("ENTRY", "ADD")), key=lambda x: -x.score):
            self._buy(pf, o, opens.get(o.symbol), prev_day, asof)
        if self.sleeve is not None:
            self.sleeve.rebalance(pf, opens, held, asof)

        self.store.save_portfolio(pf)
        self.store.save_pending(keep)
        log.info("OPEN %s: processed %d due orders, equity %.0f", asof, len(due), pf.equity())

    # ---- shared position mechanics -----------------------------------------------------------
    def _manage(self, pos: Position, ctx: SymbolContext, strat, nxt: date, orders: list,
                exiting: set, max_adds: int) -> None:
        """Close-based management of one held position (unchanged logic, factored out so a
        position bought intraday today is managed at today's close exactly like a held one)."""
        sym = pos.symbol
        pos.last_price = ctx.last_close
        pos.stop = strat.stop_level(ctx, pos) or pos.stop
        sig = strat.exit_signal(ctx, pos)
        if sig:
            orders.append(self._order(sig, nxt))
            # A TRIM is a partial sell - the position (and its slot) survives it.
            if sig.action != "TRIM":
                exiting.add(sym)
        elif pos.adds < max_adds and (sig := strat.add_signal(ctx, pos)):
            orders.append(self._order(sig, nxt))
        else:
            log.debug("HOLD  %-12s qty %d avg %.2f stop %.2f last %.2f",
                     sym, pos.qty, pos.avg_cost, pos.stop, pos.last_price)

    def _gtt_stop(self, pf: Portfolio, pos: Position, ctx: SymbolContext, asof: date) -> bool:
        """system_config execution.stop_orders = "gtt": a GTT stop-loss rests at pos.stop - the
        level the previous EOD computed (or the entry stop for a position bought this morning) -
        and triggers during the session once the price trades at or below it, selling at market:
        filled at the stop, or at the open when the stock gaps below it; the broker's slippage
        applies on top. The position's own close-based exit rules still run for whatever
        survives. Every evening the stop is recomputed as usual - that is the new GTT trigger."""
        if not pos.stop:
            return False
        bar = ctx.daily.iloc[-1]
        o, lo = float(bar["open"]), float(bar["low"])
        if lo > pos.stop + 1e-9:
            return False
        px = min(o, pos.stop)
        how = "gapped below - filled at open" if o < pos.stop else "filled at trigger"
        self.store.journal(date=asof, symbol=pos.symbol, event="GTT_STOP", stop=round(pos.stop, 2),
                           low=round(lo, 2), open=round(o, 2), price=round(px, 2))
        self._close_position(pf, pos.symbol, pos.strategy, px, asof,
                             f"GTT stop {pos.stop:.2f} triggered: low {lo:.2f} ({how})")
        return True

    def _close_position(self, pf: Portfolio, symbol: str, strategy: str, px: float, asof: date,
                        reason: str) -> None:
        pos = pf.positions.pop(symbol)
        fill = self.broker.execute("SELL", symbol, pos.qty, px, asof)
        proceeds = fill.qty * fill.price - fill.fees
        # Realized P&L of any earlier TRIM(s) on this position is folded into the closing
        # SELL row, so every consumer (summarize, trade_log, analyze_trades, Monte Carlo,
        # repeat_loser_cooldown) still sees exactly ONE SELL row per round trip whose pnl is
        # the whole trade's result. avg_cost is the ORIGINAL entry cost basis.
        partial_pnl = float(pos.meta.get("realized_pnl", 0.0))
        trimmed_qty = int(pos.meta.get("trimmed_qty", 0))
        pnl = proceeds - pos.cost - pos.fees_paid + partial_pnl
        hold_days = (asof - date.fromisoformat(pos.opened)).days if pos.opened else None
        log.info("FILL  SELL %-12s qty %-6d @ %8.2f  fees %6.2f  pnl %+9.2f  held %sd  (%s)",
                 symbol, fill.qty, fill.price, fill.fees, pnl, hold_days, reason)
        pf.cash += proceeds
        pf.trades.append({"date": asof.isoformat(), "symbol": symbol, "strategy": strategy, "side": "SELL",
                          "qty": fill.qty, "price": fill.price, "fees": fill.fees,
                          "avg_cost": round(pos.meta.get("entry_avg_cost", pos.avg_cost), 2),
                          "pnl": round(pnl, 2),
                          "adds": pos.adds, "reason": reason,
                          "entry_date": pos.opened, "holding_days": hold_days,
                          **({"partial_qty": trimmed_qty, "partial_pnl": round(partial_pnl, 2)}
                             if trimmed_qty else {})})

    # ---- resting orders (strategies with "execution": {"mode": "intraday"}) -------------------
    def _intraday_fills(self, pf: Portfolio, pos: Position, ctx: SymbolContext, strat,
                        asof: date) -> str | None:
        """Simulates the resting orders that were in force for `pos` during session `asof`:
        1. hard stop-loss at pos.stop: low <= stop -> sell everything at min(open, stop)
           (a gap below the stop fills at the open, as a real SL-M order would);
        2. otherwise a take-profit limit from strat.take_profit_order(): high >= price -> sell
           its fraction at max(open, price) and ratchet the stop to its new_stop.
        The stop is checked first - with only daily OHLC the intrabar order is unknown, so a
        session that touched both is booked as the (conservative) stop-out. After a take-profit
        fill the raised stop applies from the next session. Returns "EXIT", "TRIM" or None."""
        bar = ctx.daily.iloc[-1]
        o, h, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
        # execution.hard_stop false (2026-12-14, gfs family): buy-stop entries, but the stop stays
        # close-based - left to the strategy's own exit_signal at the close
        hard = strat.cfg.get("execution", {}).get("hard_stop", True)
        if hard and pos.stop and lo <= pos.stop + 1e-9:
            px = min(o, pos.stop)
            how = "gap below stop, filled at open" if o < pos.stop else "filled at stop"
            self._close_position(pf, pos.symbol, pos.strategy, px, asof,
                                 f"hard stop {pos.stop:.2f}: low {lo:.2f} ({how})")
            return "EXIT"
        tp = strat.take_profit_order(ctx, pos)
        if tp and h >= tp["price"] - 1e-9:
            px = max(o, tp["price"])
            order = PendingOrder(pos.symbol, pos.strategy, "TRIM", asof.isoformat(), asof.isoformat(),
                                 f"{tp['reason']} (limit {tp['price']:.2f}, filled {px:.2f})", 0.0,
                                 tp.get("new_stop"), px,
                                 {"fraction": tp["fraction"], "new_stop": tp.get("new_stop")})
            self._trim(pf, pos, order, px, asof)
            return "TRIM"
        return None

    def _enter_intraday(self, pf: Portfolio, sig: Signal, strat, asof: date, nxt: date,
                        orders: list, exiting: set, max_adds: int) -> None:
        """Buy-stop entry filled on its own trigger session `asof` at strat.entry_fill_price(),
        through the normal _buy path (validate_open, sizing, caps). Then, on that same session:
        - if the low also reached the (post-validate_open) stop, the stop is booked as hit at the
          stop price - daily bars cannot show whether that low came before or after the entry,
          so the conservative outcome is assumed (config execution.same_bar_stop: "assume_hit";
          "ignore" skips this check);
        - otherwise the new position goes through the same close-based management as every held
          position (so a 'closes positive on day 1' rule sees day 1)."""
        ctx = self._ctx(sig.symbol, asof)
        if ctx is None:
            return
        bar = ctx.daily.iloc[-1]
        px = strat.entry_fill_price(sig, bar)
        o = PendingOrder(sig.symbol, sig.strategy, sig.action, sig.asof, asof.isoformat(),
                         sig.reason, sig.score, sig.stop, sig.ref_price, sig.meta)
        log.info("SIGNAL %-5s %-12s %s -> buy-stop filled same session @ %.2f | %s",
                 sig.action, sig.symbol, asof, px, sig.reason)
        if not self._buy(pf, o, px, asof - timedelta(days=1), asof):
            return
        pos = pf.positions[sig.symbol]
        if strat.cfg.get("execution", {}).get("same_bar_stop", "assume_hit") == "assume_hit" \
                and float(bar["low"]) <= pos.stop + 1e-9:
            self._close_position(pf, pos.symbol, pos.strategy, pos.stop, asof,
                                 f"hard stop {pos.stop:.2f} hit on entry session (low {float(bar['low']):.2f}; "
                                 f"intrabar order unknown - assumed after entry)")
            return
        self._manage(pos, ctx, strat, nxt, orders, exiting, max_adds)

    def _buy(self, pf: Portfolio, o: PendingOrder, px: float | None, prev_day: date, asof: date) -> bool:
        """Returns True only when a fill happened (existing callers ignore the result)."""
        def skip(why: str) -> bool:
            log.info("skip %s %s: %s", o.action, o.symbol, why)
            self.store.journal(date=asof, symbol=o.symbol, event=f"{o.action}_SKIPPED", why=why)
            return False

        if px is None:
            return skip("no open quote")
        prev = self.provider.get_daily(o.symbol, prev_day)
        if prev.empty:
            return skip("no previous close")
        ok, why = self.strategies[o.strategy].validate_open(o, px, float(prev["close"].iloc[-1]))
        if not ok:
            return skip(why)

        # Per-strategy `sizing` override (effective_risk) - a strategy without one gets exactly
        # self.s.risk / capital.mode / the open-risk cap, as before.
        risk, cap_mode, use_open_risk_cap = effective_risk(self.s.risk, self.strategies[o.strategy].cfg)
        est = px * (1 + self.s.system["execution"]["slippage_bps"] / 1e4)  # size on the price we will actually pay
        eq = pf.equity()
        base = self.capital.strategy_base(o.strategy, eq, cap_mode)
        amt = self.capital.risk_amount(o.strategy, eq, cap_mode, risk["per_trade"]["risk_pct_of_base"])
        # regime_exposure throttle (stamped at EOD when the order was granted its slot): scale
        # the ENTRY risk amount. ADDs are untouched - pyramiding is already capped per position.
        scale = float(o.meta.get("risk_scale") or 1.0)
        if o.action == "ENTRY" and scale != 1.0:
            amt *= scale
        # Gross-exposure cap (risk_config portfolio.max_gross_exposure_pct; absent/null = off):
        # open positions (marked at their latest prices) plus this buy may not exceed that % of
        # current equity. The headroom stands in for cash when sizing, so the order shrinks to
        # fit and the rest of equity stays in cash. Applies to ENTRY and ADD alike.
        sizing_cash = pf.cash
        gross_pct = risk["portfolio"].get("max_gross_exposure_pct")
        if (self.s.risk["portfolio"].get("regime_gross_exposure") or {}).get("enabled"):
            gross_pct = self._regime_gross_pct(prev_day)   # overrides the static cap
        if gross_pct is not None:
            headroom = eq * float(gross_pct) / 100.0 - (eq - pf.cash)
            if headroom < risk["per_trade"]["min_notional"]:
                return skip(f"gross exposure cap {float(gross_pct):g}% of equity "
                            f"(invested {(eq - pf.cash) / eq * 100:.1f}%)")
            sizing_cash = min(pf.cash, headroom)
        if o.action == "ENTRY":
            if o.symbol in pf.positions or len(pf.positions) >= risk["portfolio"]["max_positions"]:
                return skip("held or max positions")
            qty, why = size_entry(amt, est, o.stop, base, sizing_cash, risk)
            new_risk = qty * max(est - o.stop, 0.0)
            cap = base * risk["portfolio"]["max_total_open_risk_pct_of_base"] / 100.0
            if qty and use_open_risk_cap and total_open_risk(pf.positions) + new_risk > cap:
                return skip("portfolio open-risk cap")
        else:
            pos = pf.positions.get(o.symbol)
            if pos is None:
                return skip("no position to add to")
            qty, why = size_add(pos, est, o.stop, base, sizing_cash, risk)
        # Fees must fit in cash too. Only binds when a strategy sizes with no cash buffer (the
        # spec-sized strategies); with risk_config's 1% buffer it never triggers, so existing
        # strategies are unaffected. Without it cash could go fractionally negative.
        while qty > 0 and qty * est + compute_fees("BUY", qty * est, self.s.fees) > pf.cash:
            qty -= 1
        if qty <= 0:
            return skip(why if why != "ok" else "cash does not cover qty + fees")

        fill = self.broker.execute("BUY", o.symbol, qty, px, asof)
        log.info("FILL  BUY  %-12s qty %-6d @ %8.2f  fees %6.2f  (%s, stop %.2f)",
                 o.symbol, fill.qty, fill.price, fill.fees, o.action, o.stop)
        pf.cash -= fill.qty * fill.price + fill.fees
        lot = Lot(fill.qty, fill.price, fill.date)
        if o.action == "ENTRY":
            # initial_stop is the stop the trade was SIZED against (after any validate_open
            # adjustment) - strategies that scale out at a multiple of initial risk (R) need it,
            # because pos.stop itself moves (breakeven, trails) during the trade.
            pf.positions[o.symbol] = Position(o.symbol, o.strategy, [lot], o.stop, fill.price,
                                              fees_paid=fill.fees, opened=fill.date,
                                              meta={"initial_stop": o.stop,
                                                    # entry-time facts a strategy's exits need
                                                    # (e.g. the target level), frozen at entry
                                                    **(o.meta.get("position_meta") or {})})
        else:
            p = pf.positions[o.symbol]
            p.lots.append(lot)
            p.adds += 1
            p.fees_paid += fill.fees
            p.stop, p.last_price = o.stop, fill.price
        pf.trades.append({"date": fill.date, "symbol": o.symbol, "strategy": o.strategy,
                          "side": "BUY", "action": o.action, "qty": fill.qty, "price": fill.price,
                          "fees": fill.fees, "stop": round(o.stop, 2), "reason": o.reason})
        return True

    def _regime_gross_pct(self, signal_day: date) -> float:
        """Trend-aware gross-exposure cap (risk_config portfolio.regime_gross_exposure):
        bull_pct while the market-trend signal is bullish, bear_pct otherwise. The signal is read
        as of `signal_day` - the session BEFORE the fill - so a morning order never sees that
        day's close. signal "breadth" = % of the strategies' universe above its SMA (with
        hysteresis, trader.risk.market_breadth); "index" = benchmark weekly close vs weekly SMA
        (trader.risk.regime, same test as market_regime). Computed once per day and journaled
        as GROSS_REGIME."""
        cache = getattr(self, "_rg_cache", None)
        if cache and cache[0] == signal_day:
            return cache[1]
        rg = self.s.risk["portfolio"]["regime_gross_exposure"]
        sig = rg.get("signal", "breadth")
        if sig == "breadth":
            if getattr(self, "_breadth", None) is None:
                from trader.risk.market_breadth import MarketBreadth
                self._breadth = MarketBreadth(rg.get("breadth"))
                lists = self.s.universe["lists"]
                if self.pit is not None:      # breadth over the members of each day
                    self._breadth_syms = list(self._pit_scan)
                    self._breadth.membership = self.pit.membership_frame
                else:
                    self._breadth_syms = sorted({sym for c in self.s.strategies.values() if c.get("enabled")
                                                 for sym in lists.get(c.get("universe", "default"), [])})
            st = self._breadth.status(signal_day, self.provider, self._breadth_syms)
            bull, reason = st.bullish, st.reason
        elif sig == "index":
            from trader.risk.regime import RegimeFilter
            icfg = {"benchmark_symbol": "NIFTY500", "timeframe_rule": "W-FRI", "sma_period": 20,
                    "buffer_pct": 0.0, "min_bars": 30, "fail_mode": "allow", **(rg.get("index") or {})}
            try:
                bench = self.provider.get_daily(icfg["benchmark_symbol"], signal_day)
            except Exception:  # noqa: BLE001
                bench = None
            st = RegimeFilter(icfg).status(bench, signal_day, icfg["benchmark_symbol"])
            bull, reason = st.bullish, st.reason
        else:
            raise ValueError(f"regime_gross_exposure.signal must be 'breadth' or 'index', got {sig!r}")
        pct = float(rg["bull_pct"] if bull else rg["bear_pct"])
        self._rg_cache = (signal_day, pct)
        self.store.journal(date=signal_day, event="GROSS_REGIME", signal=sig, bullish=bull,
                           max_gross_exposure_pct=pct, reason=reason)
        log.info("GROSS REGIME %s: %s -> gross cap %g%% | %s", signal_day, sig, pct, reason)
        return pct

    def _trim(self, pf: Portfolio, pos: Position, o: PendingOrder, px: float, asof: date) -> None:
        """Partial sell of meta['fraction'] of the position (FIFO across lots). Never sells the
        whole position - that is what EXIT is for - so a trim always leaves >= 1 share and keeps
        its slot. Realized P&L (with this sale's fees and a pro-rata share of the entry fees) is
        banked in pos.meta and reported on the eventual closing SELL row, not as its own SELL."""
        frac = float(o.meta.get("fraction", 0.0))
        qty = min(int(pos.qty * frac), pos.qty - 1)
        if qty <= 0:
            log.info("skip TRIM %s: %.0f%% of %d shares rounds to 0", o.symbol, frac * 100, pos.qty)
            self.store.journal(date=asof, symbol=o.symbol, event="TRIM_SKIPPED", why="qty rounds to 0")
            return
        pos.meta.setdefault("entry_avg_cost", round(pos.avg_cost, 4))
        fill = self.broker.execute("SELL", o.symbol, qty, px, asof)
        entry_fee_share = pos.fees_paid * qty / pos.qty
        cost_sold, left = 0.0, qty
        for lot in pos.lots:                 # FIFO consume
            take = min(lot.qty, left)
            cost_sold += take * lot.price
            lot.qty -= take
            left -= take
            if left == 0:
                break
        pos.lots = [l for l in pos.lots if l.qty > 0]
        pos.fees_paid -= entry_fee_share
        pnl = fill.qty * fill.price - fill.fees - cost_sold - entry_fee_share
        pf.cash += fill.qty * fill.price - fill.fees
        pos.meta["realized_pnl"] = float(pos.meta.get("realized_pnl", 0.0)) + pnl
        pos.meta["trimmed_qty"] = int(pos.meta.get("trimmed_qty", 0)) + qty
        pos.meta["trims"] = int(pos.meta.get("trims", 0)) + 1
        new_stop = o.meta.get("new_stop")
        if new_stop is not None:
            pos.stop = max(pos.stop, float(new_stop))   # ratchet only
        pos.last_price = fill.price
        log.info("FILL  TRIM %-12s qty %-6d @ %8.2f  fees %6.2f  pnl %+9.2f  left %d  stop %.2f  (%s)",
                 o.symbol, fill.qty, fill.price, fill.fees, pnl, pos.qty, pos.stop, o.reason)
        # side "TRIM" (not "SELL") on purpose: existing SELL-counting consumers keep treating a
        # round trip as one closed trade; total_fees (sums every row) still includes this fee.
        pf.trades.append({"date": fill.date, "symbol": o.symbol, "strategy": o.strategy, "side": "TRIM",
                          "qty": fill.qty, "price": fill.price, "fees": fill.fees,
                          "pnl": round(pnl, 2), "remaining_qty": pos.qty, "new_stop": round(pos.stop, 2),
                          "reason": o.reason, "entry_date": pos.opened})
