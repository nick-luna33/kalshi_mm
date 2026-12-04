"""Estimate Kalshi Liquidity Incentive Program rewards for paper quotes.

Kalshi's published scoring (help.kalshi.com, "Liquidity Incentive Program"):
  * one order-book snapshot per second; a snapshot is excluded if either side
    lacks resting depth >= Target Size
  * Reference Price per side: walk down from the best bid until cumulative
    size reaches Target Size / 5
  * qualifying orders: those that help reach Target Size on their side
  * multiplier: 1.0 at or better than the Reference Price, else
    Discount Factor ^ (ticks below Reference Price)
  * your snapshot score = your share of YES-side raw score + your share of
    NO-side raw score (max 2.0 per snapshot across everyone)
  * reward = your share of period score x period reward x (valid / total snapshots)
    = period_reward x sum(your snapshot scores) / (2 x total snapshots)
  * paid only if >= $1.00 per market program; capped by max_reward_per_account

The bot samples a snapshot every loop (not every second) and accrues each
sample over the time since the previous one. Paper orders are inserted into
the real book for scoring; they don't really rest there, so this is an estimate
of what they WOULD earn.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .kalshi import Book

TICK = 0.01


@dataclass
class Program:
    id: str
    ticker: str
    kind: str
    start: float
    end: float
    period_reward: float          # dollars
    discount_factor: float        # 0..1
    target_size: float
    max_per_account: Optional[float] = None
    description: str = ""

    @property
    def daily_reward(self) -> float:
        days = max((self.end - self.start) / 86400, 1e-9)
        return self.period_reward / days


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def parse_programs(data: dict) -> List[Program]:
    out = []
    for p in data.get("incentive_programs", []):
        if p.get("incentive_type") != "liquidity":
            continue
        cc = lambda v: None if v is None else float(v) / 10000.0   # centi-cents -> dollars
        out.append(Program(
            id=str(p["id"]), ticker=p["market_ticker"], kind=p["incentive_type"],
            start=_ts(p["start_date"]), end=_ts(p["end_date"]),
            period_reward=cc(p.get("period_reward")) or 0.0,
            discount_factor=(float(p["discount_factor_bps"]) / 10000.0) if p.get("discount_factor_bps") is not None else 1.0,
            target_size=float(p.get("target_size_fp") or 0) or 0.0,
            max_per_account=cc(p.get("max_reward_per_account")),
            description=p.get("incentive_description", "")))
    return out


def side_share(levels: List[Tuple[float, float]], ours: Optional[Tuple[float, float]],
               target: float, discount: float) -> Optional[float]:
    """Our share of one side's raw score in one snapshot.

    levels: other participants' bids on this side, (price, size), any order.
    ours:   (price, size) of our paper order on this side, or None.
    Returns None if the side doesn't reach Target Size (snapshot excluded).
    """
    entries = [(p, s, False) for p, s in levels if s > 0]
    if ours and ours[1] > 0:
        entries.append((ours[0], ours[1], True))
    # best price first; at equal price ours goes last (others were there first)
    entries.sort(key=lambda e: (-e[0], e[2]))
    if sum(s for _, s, _ in entries) < target:
        return None

    cum, ref = 0.0, None
    for p, s, _ in entries:
        cum += s
        if cum >= target / 5:
            ref = p
            break
    cum, total, mine = 0.0, 0.0, 0.0
    for p, s, is_ours in entries:
        if cum >= target:
            break                      # order doesn't help reach Target Size
        cum += s
        ticks = 0 if p >= ref - 1e-9 else round((ref - p) / TICK)
        raw = s * (discount ** ticks)
        total += raw
        if is_ours:
            mine += raw
    return mine / total if total > 0 else 0.0


def snapshot_score(book: Book, our_bid: Optional[Tuple[float, float]],
                   our_ask: Optional[Tuple[float, float]], prog: Program) -> Optional[float]:
    """Score 0..2 for one snapshot, or None if the snapshot is excluded.

    YES side = YES bids. NO side = NO bids; a YES ask at a is a NO bid at 1 - a.
    """
    no_levels = [(round(1 - p, 4), s) for p, s in book.yes_asks]
    our_no = (round(1 - our_ask[0], 4), our_ask[1]) if our_ask else None
    y = side_share(book.yes_bids, our_bid, prog.target_size, prog.discount_factor)
    n = side_share(no_levels, our_no, prog.target_size, prog.discount_factor)
    if y is None or n is None:
        return None
    return y + n


@dataclass
class Accrual:
    program: Program
    samples: int = 0
    valid: int = 0
    score_sum: float = 0.0         # sum of snapshot scores over valid samples
    estimate: float = 0.0          # dollars accrued so far
    seconds: float = 0.0
    last_ts: Optional[float] = None

    @property
    def payable(self) -> float:
        v = self.estimate
        if self.program.max_per_account is not None:
            v = min(v, self.program.max_per_account)
        v = math.floor(v * 100) / 100
        return v if v >= 1.0 else 0.0


class RewardTracker:
    def __init__(self, log_path: str = "rewards_estimate.csv", max_gap_s: float = 120):
        self.programs: Dict[str, List[Program]] = {}
        self.acc: Dict[str, Accrual] = {}
        self.log_path, self.max_gap_s = log_path, max_gap_s

    def load(self, programs: List[Program], now: float):
        self.programs = {}
        for p in programs:
            if p.start <= now < p.end and p.target_size > 0:
                self.programs.setdefault(p.ticker, []).append(p)
                self.acc.setdefault(p.id, Accrual(p))

    def sample(self, ticker: str, book: Book, our_bid_c: Optional[int], bid_size: int,
               our_ask_c: Optional[int], ask_size: int, now: float):
        for prog in self.programs.get(ticker, []):
            a = self.acc[prog.id]
            dt = 0.0 if a.last_ts is None else min(now - a.last_ts, self.max_gap_s)
            a.last_ts = now
            a.samples += 1
            bid = (our_bid_c / 100, bid_size) if our_bid_c and bid_size > 0 else None
            ask = (our_ask_c / 100, ask_size) if our_ask_c and ask_size > 0 else None
            sc = snapshot_score(book, bid, ask, prog)
            a.seconds += dt
            if sc is None:
                continue
            a.valid += 1
            a.score_sum += sc
            a.estimate += prog.period_reward * (sc / 2.0) * dt / (prog.end - prog.start)

    def total(self) -> Tuple[float, float]:
        """(accrued estimate, payable after $1 minimum and caps)."""
        return (sum(a.estimate for a in self.acc.values()),
                sum(a.payable for a in self.acc.values()))

    def write(self):
        with open(self.log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["program_id", "ticker", "daily_reward", "target_size", "discount",
                        "hours_tracked", "valid_snapshot_pct", "avg_score_when_valid",
                        "est_reward", "est_payable"])
            for a in self.acc.values():
                p = a.program
                w.writerow([p.id, p.ticker, f"{p.daily_reward:.2f}", f"{p.target_size:.0f}",
                            f"{p.discount_factor:.2f}", f"{a.seconds/3600:.2f}",
                            f"{100*a.valid/max(a.samples,1):.0f}",
                            f"{a.score_sum/max(a.valid,1):.4f}", f"{a.estimate:.2f}", f"{a.payable:.2f}"])
