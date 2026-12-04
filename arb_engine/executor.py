"""Execution.

PaperExecutor simulates what actually happens when you try to fire an arb:
  * legs go in one at a time with latency (no cross-book atomicity exists)
  * the fragile leg (slowest, softest book: the one holding the stale price)
    goes first, because if it fails you've lost nothing
  * a book can re-price during latency, reject the bet, or accept only up to
    its max stake
  * if a later leg can't be placed at a profitable price, the engine hedges
    at the best price available anywhere, locking a small loss instead of
    holding a naked bet
  * soft books may void "palpable error" bets after the fact

There is deliberately no live real-money executor. US sportsbooks have no
public betting API, and automating their apps breaks their terms. If you ever
run this where it's legal, the place to plug in is a venue that offers an
official order API (e.g. a betting exchange) by implementing `Venue`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol

import numpy as np

from .models import BetRecord, Leg, Opportunity, Quote
from .ledger import Ledger


class Venue(Protocol):
    def maybe_reprice(self, event_id: str, book: str, latency_s: float) -> bool: ...
    def price(self, event_id: str, book: str, outcome: str) -> float: ...


@dataclass
class ExecConfig:
    latency_s: float = 6.0            # time to place one leg (human ~15-30s, bot ~2-8s)
    palpable_margin: float = 0.05     # above this margin, soft books may void after the fact
    palpable_void_prob: float = 0.20
    rule_void_prob: float = 0.004     # one leg voided by a settlement-rule mismatch


class PaperExecutor:
    def __init__(self, venue: Venue, ledger: Ledger, books: Dict[str, object],
                 rng: np.random.Generator, cfg: ExecConfig = None):
        self.venue, self.ledger, self.books, self.rng = venue, ledger, books, rng
        self.cfg = cfg or ExecConfig()

    def _order(self, legs: List[Leg]) -> List[Leg]:
        # fragile first: lowest update rate (most likely the stale outlier), then lowest limit
        return sorted(legs, key=lambda l: (self.books[l.quote.book].update_prob,
                                           self.ledger.accounts[l.quote.book].limit))

    def _try_place(self, ev: str, leg: Leg) -> Optional[Leg]:
        b = leg.quote.book
        acct = self.ledger.accounts[b]
        if self.rng.random() < self.books[b].reject_prob:
            return None
        self.venue.maybe_reprice(ev, b, self.cfg.latency_s)
        price = self.venue.price(ev, b, leg.quote.outcome)   # live price, not the scanned one
        if price < leg.quote.decimal - 1e-9:
            return None  # price moved against us -> book shows "odds changed", we decline
        stake = min(leg.stake, acct.cap())
        stake = float(np.floor(stake))
        if stake < 1:
            return None
        q = Quote(b, leg.quote.outcome, leg.quote.decimal, leg.quote.point, leg.quote.timestamp)
        return Leg(q, stake)

    def _hedge(self, ev: str, outcome: str, target_payout: float) -> Optional[Leg]:
        """Cover `outcome` at the best price available at any live book."""
        best = None
        for b in self.books:
            acct = self.ledger.accounts[b]
            if not acct.alive:
                continue
            self.venue.maybe_reprice(ev, b, self.cfg.latency_s)
            d = self.venue.price(ev, b, outcome)
            stake = np.ceil(target_payout / d)
            if stake <= acct.cap() and (best is None or d > best[1]):
                best = (b, d, stake)
        if best is None:
            return None
        b, d, stake = best
        return Leg(Quote(b, outcome, d), float(stake))

    def execute(self, opp: Opportunity, day: int) -> BetRecord:
        rec = BetRecord(opp)
        legs = self._order(opp.legs)
        first = self._try_place(opp.event_id, legs[0])
        if first is None:
            rec.status = "aborted"; rec.notes.append("first leg failed, no exposure")
            return rec
        # first leg may have been partially accepted: rescale remaining legs
        scale = first.stake / legs[0].stake
        filled = [first]
        self.ledger.lock(first.quote.book, first.stake)
        self.ledger.record_arb_leg(first.quote.book, day)
        target = first.payout

        for leg in legs[1:]:
            want = Leg(leg.quote, float(np.ceil(leg.stake * scale)))
            got = self._try_place(opp.event_id, want)
            if got is not None and got.stake >= want.stake - 1:
                filled.append(got)
                self.ledger.lock(got.quote.book, got.stake)
                self.ledger.record_arb_leg(got.quote.book, day)
                continue
            if got is not None:   # partial: keep it, hedge the remainder
                filled.append(got)
                self.ledger.lock(got.quote.book, got.stake)
                self.ledger.record_arb_leg(got.quote.book, day)
                rem = target - got.payout
            else:
                rem = target
            h = self._hedge(opp.event_id, leg.quote.outcome, rem)
            if h is not None:
                filled.append(h)
                self.ledger.lock(h.quote.book, h.stake)
                rec.notes.append(f"hedged {leg.quote.outcome} @ {h.quote.decimal} on {h.quote.book}")
                rec.status = "hedged"
            else:
                rec.status = "partial"
                rec.notes.append(f"UNHEDGED exposure on {leg.quote.outcome}")
        if rec.status == "pending":
            rec.status = "complete"
        rec.filled_legs = filled
        return rec

    def settle(self, rec: BetRecord, winner: str):
        """Pay out a record. Voids refund the stake on that leg."""
        pnl = 0.0
        legs = rec.filled_legs
        void_idx = set()
        if legs and self.rng.random() < self.cfg.rule_void_prob:
            void_idx.add(int(self.rng.integers(len(legs))))
        if rec.opp.margin > self.cfg.palpable_margin:
            soft = [i for i, l in enumerate(legs) if self.books[l.quote.book].limits_winners]
            if soft and self.rng.random() < self.cfg.palpable_void_prob:
                void_idx.add(soft[0]); rec.notes.append("palpable-error void")
        for i, l in enumerate(legs):
            if i in void_idx:
                payout = l.stake
            elif l.quote.outcome == winner:
                payout = l.payout
            else:
                payout = 0.0
            self.ledger.release(l.quote.book, l.stake, payout)
            pnl += payout - l.stake
        rec.pnl = pnl
        return pnl
