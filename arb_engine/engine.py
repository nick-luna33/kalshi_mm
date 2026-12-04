"""The autonomous loop: scan -> filter -> size -> execute -> settle -> rebalance."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .detector import find_arbs, build_opportunity
from .executor import ExecConfig, PaperExecutor
from .ledger import Ledger, LimitModel
from .providers import DEFAULT_BOOKS, MarketSimulator, OddsAPIProvider
from .risk import RiskConfig, check
from .staking import size_arb


@dataclass
class DayStats:
    day: int
    bankroll: float
    detected: int = 0
    filtered: int = 0
    attempted: int = 0
    complete: int = 0
    hedged: int = 0
    partial: int = 0
    aborted: int = 0
    turnover: float = 0.0
    pnl: float = 0.0
    live_soft_books: int = 0


class SimEngine:
    """Runs the full engine against MarketSimulator, day by day."""

    def __init__(self, bankroll=10_000, seed=0, events_per_day=60,
                 risk: RiskConfig = None, exec_cfg: ExecConfig = None,
                 limit_model: LimitModel = None, books=None, sim_kwargs=None,
                 poll_interval_s: float = 60.0):
        self.books = books or DEFAULT_BOOKS
        self.rng = np.random.default_rng(seed + 1000)
        self.sim = MarketSimulator(self.books, seed=seed, **(sim_kwargs or {}))
        self.ledger = Ledger(bankroll, self.books, self.rng, limit_model)
        self.exec = PaperExecutor(self.sim, self.ledger, {b.name: b for b in self.books},
                                  self.rng, exec_cfg)
        self.risk = risk or RiskConfig()
        self.events_per_day = events_per_day
        # odds feeds are polled, not streamed: the engine only sees prices this old
        self.poll_ticks = max(1, int(round(poll_interval_s / self.sim.TICK_S)))
        self._cache = []
        self.open: Dict[str, list] = {}
        self.taken = set()
        self.days: List[DayStats] = []
        self.records = []

    def run_day(self, day: int) -> DayStats:
        st = DayStats(day, self.ledger.total())
        ticks_per_day = int(86400 / self.sim.TICK_S / 8)   # ~3h of active pre-game window
        spawn_every = max(1, ticks_per_day // self.events_per_day)
        for t in range(ticks_per_day + self.sim.window_ticks):
            if t < ticks_per_day and t % spawn_every == 0:
                self.sim.new_event()
            self.sim.step()
            now = self.sim.now
            if t % self.poll_ticks == 0:
                self._cache = list(self.sim.snapshots())
            for snap in self._cache:
                if snap.event_id not in self.sim.events:
                    continue
                for key, best, o in find_arbs(snap, now):
                    st.detected += 1
                    tag = (snap.event_id, snap.market, key)
                    if tag in self.taken:
                        continue
                    margin = 1 / o - 1
                    # quote age is measured from when the feed captured it
                    if check(best, margin, now, snap.commence_time, self.risk):
                        st.filtered += 1
                        continue
                    caps = self.ledger.caps()
                    budget = self.ledger.total() * self.risk.max_bankroll_frac_per_arb
                    stakes = size_arb(best, budget, caps)
                    if not stakes:
                        st.filtered += 1
                        continue
                    opp = build_opportunity(snap, key, best, o, now, stakes)
                    self.taken.add(tag)
                    rec = self.exec.execute(opp, day)
                    st.attempted += 1
                    setattr(st, rec.status, getattr(st, rec.status) + 1)
                    if rec.filled_legs:
                        st.turnover += sum(l.stake for l in rec.filled_legs)
                        self.open.setdefault(snap.event_id, []).append(rec)
                    self.records.append(rec)
            for eid, winner in self.sim.settle_due().items():
                for rec in self.open.pop(eid, []):
                    st.pnl += self.exec.settle(rec, winner)
        self.ledger.rebalance()
        st.bankroll = self.ledger.total()
        st.live_soft_books = sum(1 for a in self.ledger.accounts.values()
                                 if a.limits_winners and a.alive and a.cuts == 0)
        self.days.append(st)
        return st

    def run(self, days: int):
        for d in range(days):
            self.run_day(d)
        return self.days


class LiveScanner:
    """Real odds, paper fills. Logs every arb that passes the filters to CSV.

    A fully covered arb's profit doesn't depend on the result, so the log is a
    track record of what the engine *would* have locked at quoted prices
    (an upper bound: real fills suffer the slippage the simulator models).
    """

    def __init__(self, sports: List[str], risk: RiskConfig = None, bankroll=10_000,
                 log_path="arb_log.csv", provider: Optional[OddsAPIProvider] = None):
        self.provider = provider or OddsAPIProvider()
        self.sports, self.risk, self.bankroll, self.log_path = sports, risk or RiskConfig(), bankroll, log_path
        self.seen = set()

    def scan_once(self) -> list:
        now = time.time()
        hits = []
        for sport in self.sports:
            for snap in self.provider.snapshots(sport):
                for key, best, o in find_arbs(snap, now):
                    margin = 1 / o - 1
                    reason = check(best, margin, now, snap.commence_time, self.risk)
                    stakes = size_arb(best, self.bankroll * self.risk.max_bankroll_frac_per_arb, {})
                    if not stakes:
                        continue
                    opp = build_opportunity(snap, key, best, o, now, stakes)
                    hits.append((opp, reason))
        self._log(hits)
        return hits

    def _log(self, hits):
        new = [(o, r) for o, r in hits if (o.event_id, o.market, o.point_key,
                                           tuple(l.quote.book for l in o.legs)) not in self.seen]
        if not new:
            return
        write_header = False
        try:
            open(self.log_path).close()
        except FileNotFoundError:
            write_header = True
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["time", "sport", "event", "market", "line", "margin_pct",
                            "stake", "locked_profit", "passed", "reject_reason", "legs"])
            for o, r in new:
                self.seen.add((o.event_id, o.market, o.point_key, tuple(l.quote.book for l in o.legs)))
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), o.sport, o.event_id, o.market,
                            o.point_key or "", f"{o.margin*100:.2f}", f"{o.total_stake:.0f}",
                            f"{o.guaranteed_profit:.2f}", r is None, r or "",
                            " | ".join(f"{l.quote.outcome}@{l.quote.decimal}:{l.quote.book}:${l.stake:.0f}"
                                       for l in o.legs)])

    def run(self, interval_s=300, iterations=None):
        i = 0
        while iterations is None or i < iterations:
            hits = self.scan_once()
            ok = [o for o, r in hits if r is None]
            print(f"[{time.strftime('%H:%M:%S')}] {len(hits)} raw arbs, {len(ok)} pass filters "
                  f"(quota left: {self.provider.requests_remaining})")
            for o in ok:
                print(o.describe())
            i += 1
            if iterations is None or i < iterations:
                time.sleep(interval_s)
