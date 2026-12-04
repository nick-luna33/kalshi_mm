"""Stake sizing.

Equal-payout split: stake_i = B * (1/d_i) / sum(1/d_j), so every outcome
returns B / overround. Then the engine applies, in order:
  1. per-book maximum stake (known limit or account limit)
  2. per-book available balance
  3. bankroll fraction cap per arb
  4. rounding to whole units (books reject odd cents and it simplifies records)
and re-checks that the rounded stakes still lock a profit.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

from .models import Quote


def equal_payout_stakes(best: Dict[str, Quote], total: float) -> Dict[str, float]:
    inv = {k: 1.0 / q.decimal for k, q in best.items()}
    s = sum(inv.values())
    return {k: total * v / s for k, v in inv.items()}


def size_arb(best: Dict[str, Quote], budget: float,
             book_caps: Dict[str, float], round_to: float = 1.0) -> Optional[Dict[str, float]]:
    """Largest equal-payout stakes that respect every per-book cap.

    book_caps[book] = the most we can put at that book right now
    (min of account limit, market max stake and available balance).
    Returns None if the rounded result no longer locks a profit.
    """
    raw = equal_payout_stakes(best, 1.0)  # fractions summing to 1
    # The binding constraint scales the whole bet down proportionally
    total = budget
    for out, frac in raw.items():
        q = best[out]
        cap = book_caps.get(q.book, math.inf)
        if q.max_stake is not None:
            cap = min(cap, q.max_stake)
        if frac > 0:
            total = min(total, cap / frac)
    if total <= 0:
        return None

    stakes = {k: math.floor(total * f / round_to) * round_to for k, f in raw.items()}
    if any(v <= 0 for v in stakes.values()):
        return None
    # Rounding down unevenly can break the lock; nudge the weakest leg up if room allows
    for _ in range(3):
        tot = sum(stakes.values())
        payouts = {k: stakes[k] * best[k].decimal for k in stakes}
        if min(payouts.values()) > tot:
            return stakes
        weakest = min(payouts, key=payouts.get)
        cap = book_caps.get(best[weakest].book, math.inf)
        if stakes[weakest] + round_to <= cap:
            stakes[weakest] += round_to
        else:
            break
    tot = sum(stakes.values())
    return stakes if min(stakes[k] * best[k].decimal for k in stakes) > tot else None
