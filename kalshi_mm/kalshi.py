"""Read-only Kalshi market data client (no auth needed for these endpoints).

Docs: https://docs.kalshi.com  (base URL from the market-data quick start)
  GET /markets?series_ticker=...&status=open
  GET /markets/{ticker}
  GET /markets/{ticker}/orderbook   -> orderbook_fp.yes_dollars / no_dollars: [[price, count], ...]
  GET /markets/trades?ticker=...&min_ts=...

The orderbook returns bids only. A NO bid at x is a YES ask at 1 - x.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

BASE = "https://external-api.kalshi.com/trade-api/v2"
DEMO_BASE = "https://external-api.demo.kalshi.co/trade-api/v2"

# Game-winner series to scan. Verify tickers on kalshi.com before relying on them.
DEFAULT_SERIES = ["KXNBAGAME", "KXNFLGAME", "KXNHLGAME", "KXNCAAFGAME", "KXNCAAMBGAME"]


def _f(x) -> float:
    return float(x) if x is not None and x != "" else 0.0


@dataclass
class Book:
    ticker: str
    yes_bids: List[Tuple[float, float]]   # (price_dollars, count), best first
    yes_asks: List[Tuple[float, float]]   # derived from NO bids, best (lowest) first

    @property
    def best_bid(self) -> Optional[float]:
        return self.yes_bids[0][0] if self.yes_bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.yes_asks[0][0] if self.yes_asks else None

    def qty_at(self, side: str, price: float) -> float:
        levels = self.yes_bids if side == "bid" else self.yes_asks
        return sum(c for p, c in levels if abs(p - price) < 1e-9)


@dataclass
class Trade:
    trade_id: str
    ticker: str
    count: float
    yes_price: float
    taker_outcome_side: str   # "yes": taker bought YES (lifted asks); "no": taker sold YES (hit bids)
    ts: float


def parse_orderbook(ticker: str, data: dict) -> Book:
    ob = data.get("orderbook_fp") or data.get("orderbook") or {}
    yes = ob.get("yes_dollars") or []
    no = ob.get("no_dollars") or []
    bids = sorted(((_f(p), _f(c)) for p, c in yes), key=lambda x: -x[0])
    asks = sorted(((round(1 - _f(p), 4), _f(c)) for p, c in no), key=lambda x: x[0])
    return Book(ticker, bids, asks)


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def parse_trades(data: dict) -> List[Trade]:
    out = []
    for t in data.get("trades", []):
        side = t.get("taker_outcome_side") or t.get("taker_side")
        out.append(Trade(t["trade_id"], t["ticker"], _f(t.get("count_fp") or t.get("count")),
                         _f(t.get("yes_price_dollars")), side, _ts(t["created_time"])))
    return out


class KalshiPublicClient:
    def __init__(self, base: str = BASE, timeout: float = 15):
        self.base, self.timeout = base, timeout

    def _get(self, path: str, **params):
        import requests
        r = requests.get(f"{self.base}{path}", params={k: v for k, v in params.items() if v is not None},
                         timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def markets(self, series_ticker: str, status: str = "open") -> List[dict]:
        out, cursor = [], None
        while True:
            d = self._get("/markets", series_ticker=series_ticker, status=status, limit=1000, cursor=cursor)
            out.extend(d.get("markets", []))
            cursor = d.get("cursor")
            if not cursor:
                return out

    def market(self, ticker: str) -> dict:
        return self._get(f"/markets/{ticker}").get("market", {})

    def incentive_programs(self, status: str = "active", type: str = "liquidity") -> list:
        """Public list of incentive programs (rewards per market). See rewards.parse_programs."""
        from .rewards import parse_programs
        out, cursor = [], None
        while True:
            d = self._get("/incentive_programs", status=status, type=type, limit=1000, cursor=cursor)
            out.extend(parse_programs(d))
            cursor = d.get("next_cursor") or d.get("cursor")
            if not cursor:
                return out

    def orderbook(self, ticker: str) -> Book:
        return parse_orderbook(ticker, self._get(f"/markets/{ticker}/orderbook"))

    def trades(self, ticker: str, min_ts: Optional[int] = None) -> List[Trade]:
        out, cursor = [], None
        while True:
            d = self._get("/markets/trades", ticker=ticker, min_ts=min_ts, limit=1000, cursor=cursor)
            out.extend(parse_trades(d))
            cursor = d.get("cursor")
            if not cursor:
                return sorted(out, key=lambda t: t.ts)
