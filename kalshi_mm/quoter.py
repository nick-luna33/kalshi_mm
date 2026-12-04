"""Quote logic: where to bid and offer YES, in integer cents.

  reservation = fair - skew * (inventory / max_inventory)      (lean against what you hold)
  target_bid  = floor(reservation - half_edge)
  target_ask  = ceil(reservation + half_edge)
  bid = min(target_bid, best_bid + 1)     improve the market by 1c only while still >= edge
  ask = max(target_ask, best_ask - 1)

No quote on a side when inventory is at its limit, fair is stale, books disagree
too much, the game is about to start, or fair is too close to 0 or 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class QuoteParams:
    half_edge_c: float = 2.0       # min distance from fair, in cents (covers fee + adverse selection)
    skew_c: float = 3.0            # cents of lean at full inventory
    size: int = 5                  # contracts per quote
    max_inventory: int = 40        # contracts, net, per market
    min_fair: float = 0.06
    max_fair: float = 0.94
    max_dispersion: float = 0.04   # skip if books disagree by > 4 points
    max_fair_age_s: float = 90
    stop_before_start_s: float = 300


@dataclass
class Quote2:
    bid: Optional[int]   # cents, None = no bid
    ask: Optional[int]
    bid_size: int
    ask_size: int
    reason: str = ""


def make_quotes(fair: float, best_bid: Optional[int], best_ask: Optional[int], inventory: int,
                p: QuoteParams, fair_age_s: float = 0, dispersion: float = 0,
                secs_to_start: float = 1e9) -> Quote2:
    if fair_age_s > p.max_fair_age_s:
        return Quote2(None, None, 0, 0, "fair stale")
    if secs_to_start < p.stop_before_start_s:
        return Quote2(None, None, 0, 0, "near start")
    if dispersion > p.max_dispersion:
        return Quote2(None, None, 0, 0, "books disagree")
    if not (p.min_fair <= fair <= p.max_fair):
        return Quote2(None, None, 0, 0, "fair extreme")

    r = fair * 100 - p.skew_c * inventory / max(1, p.max_inventory)
    tb = math.floor(r - p.half_edge_c)
    ta = math.ceil(r + p.half_edge_c)
    bid = tb if best_bid is None else min(tb, best_bid + 1)
    ask = ta if best_ask is None else max(ta, best_ask - 1)
    bid = max(1, min(98, bid))
    ask = max(2, min(99, ask))
    if bid >= ask:
        bid, ask = ask - 1, ask
    bsz = min(p.size, max(0, p.max_inventory - inventory))
    asz = min(p.size, max(0, p.max_inventory + inventory))
    return Quote2(bid if bsz > 0 else None, ask if asz > 0 else None, bsz, asz)
