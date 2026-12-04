"""Pre-trade filters. Every arb must pass all of them before execution."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .models import Quote


@dataclass
class RiskConfig:
    min_margin: float = 0.010          # skip arbs under 1.0%: execution risk eats them
    max_margin: float = 0.080          # above ~8% is usually a stale feed or palpable error
    max_quote_age_s: float = 60.0      # stale prices are the #1 source of fake arbs
    min_decimal: float = 1.05
    max_decimal: float = 15.0          # longshots move fastest and get voided most
    min_seconds_to_start: float = 120  # avoid the pre-start scramble / live markets
    max_bankroll_frac_per_arb: float = 0.10
    excluded_books: Set[str] = field(default_factory=set)
    # Book pairs whose settlement rules differ for this market (void/OT/retirement)
    rule_conflicts: Set[Tuple[str, str]] = field(default_factory=set)


def check(best: Dict[str, Quote], margin: float, now: float, commence: float,
          cfg: RiskConfig) -> Optional[str]:
    """Return a rejection reason, or None if the arb is acceptable."""
    if margin < cfg.min_margin:
        return f"margin {margin:.2%} below min"
    if margin > cfg.max_margin:
        return f"margin {margin:.2%} suspiciously high (likely stale/palpable)"
    if commence and commence - now < cfg.min_seconds_to_start:
        return "too close to start"
    books = [q.book for q in best.values()]
    for q in best.values():
        if q.book in cfg.excluded_books:
            return f"book {q.book} excluded"
        if now - q.timestamp > cfg.max_quote_age_s:
            return f"quote at {q.book} is {now - q.timestamp:.0f}s old"
        if not (cfg.min_decimal <= q.decimal <= cfg.max_decimal):
            return f"price {q.decimal} out of range"
    for a in books:
        for b in books:
            if (a, b) in cfg.rule_conflicts:
                return f"settlement-rule conflict {a}/{b}"
    return None
