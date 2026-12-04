"""Core data structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Quote:
    """One book's price on one outcome of one market."""
    book: str
    outcome: str          # e.g. "Lakers", "Draw", "Over"
    decimal: float
    point: Optional[float] = None   # spread / total line, None for moneyline
    timestamp: float = 0.0          # seconds (epoch or sim clock)
    max_stake: Optional[float] = None


@dataclass
class MarketSnapshot:
    """All quotes for one market of one event at one moment."""
    event_id: str
    sport: str
    market: str           # "h2h", "spreads", "totals"
    outcomes: List[str]   # the full, mutually exclusive outcome set
    quotes: List[Quote]
    commence_time: float = 0.0

    def best_by_outcome(self, exclude_books=()) -> Dict[str, Quote]:
        best: Dict[str, Quote] = {}
        for q in self.quotes:
            if q.book in exclude_books:
                continue
            cur = best.get(q.outcome)
            if cur is None or q.decimal > cur.decimal:
                best[q.outcome] = q
        return best


@dataclass
class Leg:
    quote: Quote
    stake: float

    @property
    def payout(self) -> float:
        return self.stake * self.quote.decimal


@dataclass
class Opportunity:
    event_id: str
    sport: str
    market: str
    point_key: Optional[str]
    legs: List[Leg]
    overround: float
    detected_at: float

    @property
    def margin(self) -> float:
        """Theoretical return on total stake at perfect (unrounded) sizing."""
        return 1.0 / self.overround - 1.0

    @property
    def total_stake(self) -> float:
        return sum(l.stake for l in self.legs)

    @property
    def guaranteed_profit(self) -> float:
        """Worst-case profit with the actual (rounded) stakes."""
        return min(l.payout for l in self.legs) - self.total_stake

    def describe(self) -> str:
        parts = [f"{self.event_id} [{self.market}{' ' + self.point_key if self.point_key else ''}] "
                 f"margin {self.margin*100:.2f}%  stake ${self.total_stake:,.0f}  "
                 f"locked profit ${self.guaranteed_profit:,.2f}"]
        for l in self.legs:
            parts.append(f"    {l.quote.outcome:<20} @ {l.quote.decimal:.3f} on {l.quote.book:<14} stake ${l.stake:,.0f}")
        return "\n".join(parts)


@dataclass
class BetRecord:
    opp: Opportunity
    filled_legs: List[Leg] = field(default_factory=list)
    status: str = "pending"   # complete | hedged | partial | aborted
    notes: List[str] = field(default_factory=list)
    pnl: Optional[float] = None
