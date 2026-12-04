"""Arbitrage detection across books.

Groups quotes by line (so a total of 220.5 at one book is never paired with
220.0 at another), takes the best price per outcome, and flags any group whose
implied probabilities sum below 1.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .models import MarketSnapshot, Opportunity, Quote, Leg
from .odds import overround


def _line_key(market: str, q: Quote, outcomes: List[str]) -> Optional[str]:
    """Key that makes outcomes comparable across books.

    totals:  Over 220.5 and Under 220.5 share key "220.5".
    spreads: expressed from the first team's side, so "A -3.5" and "B +3.5"
             share key "A -3.5", while "A +3.5" / "B -3.5" is a different line.
    h2h:     no key.
    """
    if q.point is None or market == "h2h":
        return None
    if market == "spreads":
        p = q.point if q.outcome == outcomes[0] else -q.point
        return f"{outcomes[0]} {p:+g}"
    return f"{q.point:g}"


def find_arbs(snap: MarketSnapshot, now: float, exclude_books=(),
              min_books: int = 2) -> List[Tuple[Optional[str], Dict[str, Quote], float]]:
    """Return (line_key, best_quote_by_outcome, overround) for every arb in the snapshot."""
    groups: Dict[Optional[str], List[Quote]] = defaultdict(list)
    for q in snap.quotes:
        if q.book in exclude_books:
            continue
        groups[_line_key(snap.market, q, snap.outcomes)].append(q)

    found = []
    for key, quotes in groups.items():
        best: Dict[str, Quote] = {}
        for q in quotes:
            cur = best.get(q.outcome)
            if cur is None or q.decimal > cur.decimal:
                best[q.outcome] = q
        if set(best) != set(snap.outcomes):
            continue  # some outcome has no price -> not a complete cover
        if snap.market == "spreads":
            pts = [q.point for q in best.values()]
            if not (len(pts) == 2 and pts[0] is not None and abs(pts[0] + pts[1]) < 1e-9):
                continue
        if len({q.book for q in best.values()}) < min_books:
            continue  # a single book never offers a real arb; usually a data error
        o = overround(q.decimal for q in best.values())
        if o < 1.0:
            found.append((key, best, o))
    return found


def build_opportunity(snap: MarketSnapshot, key, best: Dict[str, Quote], o: float,
                      now: float, stakes: Dict[str, float]) -> Opportunity:
    legs = [Leg(best[out], stakes[out]) for out in snap.outcomes]
    return Opportunity(snap.event_id, snap.sport, snap.market, key, legs, o, now)
