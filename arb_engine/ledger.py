"""Bankroll split across books, plus the account-restriction model.

Arbing at a soft book means repeatedly taking its outlier price, which is the
exact pattern its risk team screens for. Each arb leg there raises a hazard of
the account's max stake being cut. After two cuts the account is effectively
dead (stake-limited to pocket change) and its balance is withdrawn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class Account:
    book: str
    balance: float
    limit: float
    limits_winners: bool
    arb_legs: int = 0
    cuts: int = 0
    locked: float = 0.0           # money sitting in unsettled bets
    dead_at_day: int = -1

    @property
    def alive(self) -> bool:
        return self.limit >= 25

    def cap(self) -> float:
        return max(0.0, min(self.limit, self.balance)) if self.alive else 0.0


@dataclass
class LimitModel:
    base_hazard: float = 0.030    # per arb leg at a soft book
    hazard_growth: float = 0.05   # hazard rises with each leg (pattern becomes obvious)
    cut_factor: float = 0.15      # a cut leaves 15% of the previous max stake

    def maybe_cut(self, acct: Account, rng: np.random.Generator) -> bool:
        if not acct.limits_winners:
            return False
        h = self.base_hazard * (1 + self.hazard_growth * acct.arb_legs)
        if rng.random() < min(h, 0.5):
            acct.limit *= self.cut_factor
            acct.cuts += 1
            return True
        return False


class Ledger:
    def __init__(self, bankroll: float, books, rng: np.random.Generator,
                 limit_model: LimitModel = None):
        n = len(books)
        self.rng = rng
        self.limit_model = limit_model or LimitModel()
        self.start_bankroll = bankroll
        self.accounts: Dict[str, Account] = {
            b.name: Account(b.name, bankroll / n, b.base_limit, b.limits_winners) for b in books
        }

    def total(self) -> float:
        return sum(a.balance + a.locked for a in self.accounts.values())

    def caps(self) -> Dict[str, float]:
        return {k: a.cap() for k, a in self.accounts.items()}

    def lock(self, book: str, stake: float):
        a = self.accounts[book]
        a.balance -= stake
        a.locked += stake

    def release(self, book: str, stake: float, payout: float):
        a = self.accounts[book]
        a.locked -= stake
        a.balance += payout

    def record_arb_leg(self, book: str, day: int) -> bool:
        a = self.accounts[book]
        a.arb_legs += 1
        cut = self.limit_model.maybe_cut(a, self.rng)
        if cut and not a.alive and a.dead_at_day < 0:
            a.dead_at_day = day
        return cut

    def rebalance(self, transfer_cost: float = 0.0):
        """End-of-day: pull cash out of dead books, spread free cash evenly over live ones."""
        live = [a for a in self.accounts.values() if a.alive]
        if not live:
            return
        free = sum(a.balance for a in self.accounts.values())
        free -= transfer_cost * len(live)
        for a in self.accounts.values():
            a.balance = 0.0
        # weight live books by their limit: no point parking cash where you can't bet it
        w = np.array([a.limit for a in live]); w = w / w.sum()
        for a, wi in zip(live, w):
            a.balance = free * wi
