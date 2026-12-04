"""Paper broker: resting quotes filled against the real Kalshi trade tape.

Fill rules (conservative):
  * only trades printed AFTER the quote was placed can fill it
  * a taker who sold YES (taker_outcome_side == "no") at price <= our bid fills our bid;
    a taker who bought YES at price >= our ask fills our ask
  * if we joined an existing price level, the size already displayed there is
    ahead of us in the queue and is consumed first
  * maker fees charged per fill (rounded up per order, as Kalshi does)
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .fees import maker_fee
from .kalshi import Book, Trade


@dataclass
class Resting:
    side: str        # "bid" (buy YES) or "ask" (sell YES)
    price_c: int
    size: int
    placed_ts: float
    queue_ahead: float


@dataclass
class Position:
    ticker: str
    inventory: int = 0        # net YES contracts (negative = short YES / long NO)
    cash: float = 0.0         # cash flow from fills and fees on this market
    fees: float = 0.0
    fills: int = 0
    contracts: int = 0
    settled: bool = False

    def mark(self, fair: float) -> float:
        return self.cash + self.inventory * fair

    def worst_case_loss(self) -> float:
        return -min(self.cash, self.cash + self.inventory)


class PaperBroker:
    def __init__(self, bankroll: float, maker_fee_designated: bool = True, log_path: str = "mm_fills.csv"):
        self.start = bankroll
        self.free_cash = bankroll
        self.positions: Dict[str, Position] = {}
        self.resting: Dict[str, Dict[str, Resting]] = {}
        self.fee_on = maker_fee_designated
        self.log_path = log_path
        self.realized = 0.0

    def pos(self, ticker: str) -> Position:
        return self.positions.setdefault(ticker, Position(ticker))

    def equity(self, fairs: Dict[str, float]) -> float:
        return self.start + self.realized + sum(p.mark(fairs.get(t, 0.5)) for t, p in self.positions.items()
                                                if not p.settled)

    def collateral_used(self) -> float:
        return sum(max(0.0, p.worst_case_loss()) for p in self.positions.values() if not p.settled)

    def place(self, ticker: str, side: str, price_c: Optional[int], size: int, book: Book, now: float):
        cur = self.resting.setdefault(ticker, {})
        if price_c is None or size <= 0:
            cur.pop(side, None)
            return
        old = cur.get(side)
        if old and old.price_c == price_c:
            old.size = size  # keep queue position when price is unchanged
            return
        ahead = book.qty_at(side, price_c / 100)
        cur[side] = Resting(side, price_c, size, now, ahead)

    def cancel_all(self, ticker: Optional[str] = None):
        if ticker:
            self.resting.pop(ticker, None)
        else:
            self.resting.clear()

    def on_trades(self, ticker: str, trades: List[Trade]):
        cur = self.resting.get(ticker, {})
        for t in trades:
            px_c = round(t.yes_price * 100)
            if t.taker_outcome_side == "no":      # taker sold YES -> hits bids
                r = cur.get("bid")
                if r and t.ts > r.placed_ts and px_c <= r.price_c:
                    self._consume(ticker, r, t, through=px_c < r.price_c, buy=True)
            elif t.taker_outcome_side == "yes":   # taker bought YES -> lifts asks
                r = cur.get("ask")
                if r and t.ts > r.placed_ts and px_c >= r.price_c:
                    self._consume(ticker, r, t, through=px_c > r.price_c, buy=False)
        for side in [s for s, r in cur.items() if r.size <= 0]:
            cur.pop(side)

    def _consume(self, ticker, r: Resting, t: Trade, through: bool, buy: bool):
        avail = t.count
        if not through:
            used = min(avail, r.queue_ahead)
            r.queue_ahead -= used
            avail -= used
        n = int(min(avail, r.size))
        if n <= 0:
            return
        r.size -= n
        p = self.pos(ticker)
        price = r.price_c / 100
        fee = maker_fee(n, price, self.fee_on)
        p.inventory += n if buy else -n
        p.cash += (-price * n if buy else price * n) - fee
        p.fees += fee; p.fills += 1; p.contracts += n
        self._log(t.ts, ticker, "BUY" if buy else "SELL", n, r.price_c, fee, p.inventory)

    def settle(self, ticker: str, result_yes: bool):
        p = self.positions.get(ticker)
        if not p or p.settled:
            return 0.0
        pnl = p.cash + (p.inventory if result_yes else 0)
        p.settled = True
        self.realized += pnl
        self.resting.pop(ticker, None)
        self._log(0, ticker, "SETTLE", p.inventory, 100 if result_yes else 0, 0, 0, pnl)
        return pnl

    def _log(self, ts, ticker, action, n, price_c, fee, inv, pnl=""):
        new = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["ts", "ticker", "action", "contracts", "price_c", "fee", "inventory_after", "pnl"])
            w.writerow([f"{ts:.0f}", ticker, action, n, price_c, f"{fee:.2f}", inv, pnl if pnl == "" else f"{pnl:.2f}"])
