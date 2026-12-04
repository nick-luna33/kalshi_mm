"""Odds sources.

OddsAPIProvider  - real prices from The Odds API (v4). Read-only.
MarketSimulator  - synthetic market with realistic microstructure: sharp books
                   that update fast with low vig, soft books that lag with
                   higher vig, and news jumps that open arb windows. It also
                   acts as the "venue" for paper execution and settlement.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterator, List, Optional

import numpy as np

from .models import MarketSnapshot, Quote


# --------------------------------------------------------------------------- real data
class OddsAPIProvider:
    BASE = "https://api.the-odds-api.com/v4"

    def __init__(self, api_key: Optional[str] = None, regions: str = "us,us2",
                 markets: str = "h2h,spreads,totals", bookmakers: Optional[str] = None):
        self.api_key = api_key or os.environ.get("ODDS_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ODDS_API_KEY (free key at the-odds-api.com)")
        self.regions, self.markets, self.bookmakers = regions, markets, bookmakers
        self.requests_remaining: Optional[str] = None

    def _get(self, path: str, **params):
        import requests
        params["apiKey"] = self.api_key
        r = requests.get(f"{self.BASE}{path}", params=params, timeout=20)
        r.raise_for_status()
        self.requests_remaining = r.headers.get("x-requests-remaining")
        return r.json()

    def sports(self) -> List[dict]:
        return self._get("/sports/")  # free: does not count against quota

    def snapshots(self, sport: str) -> List[MarketSnapshot]:
        params = dict(regions=self.regions, markets=self.markets, oddsFormat="decimal")
        if self.bookmakers:
            params["bookmakers"] = self.bookmakers
            params.pop("regions")
        data = self._get(f"/sports/{sport}/odds/", **params)
        return parse_odds_api(data, sport)


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def parse_odds_api(data: list, sport: str) -> List[MarketSnapshot]:
    """Convert a /v4/sports/{sport}/odds response into MarketSnapshots."""
    snaps = []
    for ev in data:
        commence = _ts(ev["commence_time"])
        by_market: Dict[str, List[Quote]] = {}
        names: Dict[str, List[str]] = {}
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                ts = _ts(mk.get("last_update") or bk.get("last_update"))
                for oc in mk.get("outcomes", []):
                    q = Quote(book=bk["key"], outcome=oc["name"], decimal=float(oc["price"]),
                              point=oc.get("point"), timestamp=ts,
                              max_stake=oc.get("bet_limit"))
                    by_market.setdefault(mk["key"], []).append(q)
                    lst = names.setdefault(mk["key"], [])
                    if oc["name"] not in lst:
                        lst.append(oc["name"])
        for mkey, quotes in by_market.items():
            outs = names[mkey]
            if mkey == "spreads":
                outs = [ev["home_team"], ev["away_team"]]
            elif mkey == "h2h" and "Draw" in outs:
                outs = [ev["home_team"], ev["away_team"], "Draw"]
            elif mkey == "h2h":
                outs = [ev["home_team"], ev["away_team"]]
            snaps.append(MarketSnapshot(ev["id"], sport, mkey, outs, quotes, commence))
    return snaps


# --------------------------------------------------------------------------- simulation
@dataclass
class BookProfile:
    name: str
    vig: float            # total overround above 1 (0.045 = 4.5%)
    update_prob: float    # chance per tick that the book re-prices
    bias_sd: float        # logit noise in the book's own view of the event
    base_limit: float     # max stake on a fresh account
    limits_winners: bool  # does this book restrict profitable accounts?
    reject_prob: float = 0.03
    commission: float = 0.0   # exchange commission on net winnings


# Calibrated so the simulated market roughly matches published arb behaviour:
# median raw arb ~0.9%, actionable (>=1%) arbs median ~1.8%, typical window
# life ~1-2 minutes, ~0.15 actionable arbs per event across 8 books.
DEFAULT_BOOKS = [
    BookProfile("SharpBook",  0.025, 0.90, 0.0045, 5000, False, 0.01),
    BookProfile("Exchange",   0.010, 0.80, 0.0067, 3000, False, 0.04, 0.03),  # thin liquidity, 3% commission
    BookProfile("SoftA",      0.045, 0.35, 0.0158,  750, True),
    BookProfile("SoftB",      0.048, 0.30, 0.0180,  500, True),
    BookProfile("SoftC",      0.050, 0.25, 0.0203,  500, True),
    BookProfile("SoftD",      0.055, 0.20, 0.0225,  300, True),
    BookProfile("SoftE",      0.060, 0.15, 0.0248,  250, True),
    BookProfile("Regional",   0.065, 0.10, 0.0270,  200, True),
]


@dataclass
class SimEvent:
    event_id: str
    outcomes: List[str]
    logits: np.ndarray
    start_tick: int
    bias: Dict[str, np.ndarray] = field(default_factory=dict)
    quotes: Dict[str, np.ndarray] = field(default_factory=dict)   # book -> decimal per outcome
    quote_tick: Dict[str, int] = field(default_factory=dict)

    def fair(self) -> np.ndarray:
        e = np.exp(self.logits - self.logits.max())
        return e / e.sum()


class MarketSimulator:
    TICK_S = 30.0

    def __init__(self, books: List[BookProfile] = None, seed: int = 0,
                 drift_sd: float = 0.004, jump_prob: float = 0.010, jump_sd: float = 0.07,
                 three_way_share: float = 0.3, window_ticks: int = 120):
        self.books = {b.name: b for b in (books or DEFAULT_BOOKS)}
        self.rng = np.random.default_rng(seed)
        self.drift_sd, self.jump_prob, self.jump_sd = drift_sd, jump_prob, jump_sd
        self.three_way_share, self.window_ticks = three_way_share, window_ticks
        self.tick = 0
        self.events: Dict[str, SimEvent] = {}
        self._n = 0

    @property
    def now(self) -> float:
        return self.tick * self.TICK_S

    # ---- pricing
    def _price(self, ev: SimEvent, book: BookProfile) -> np.ndarray:
        """Book's view = fair logits + its own bias; proportional vig on top."""
        lg = [a + b for a, b in zip(ev.logits.tolist(), ev.bias[book.name].tolist())]
        m = max(lg)
        e = [math.exp(x - m) for x in lg]
        tot = sum(e)
        out = []
        for x in e:
            dec = tot / (x * (1 + book.vig))   # 1 / (p * (1 + vig))
            if book.commission:
                # publish the price net of commission so every downstream calc is apples-to-apples
                dec = 1.0 + (dec - 1.0) * (1.0 - book.commission)
            out.append(math.floor(dec * 100) / 100)
        return np.array(out)

    def new_event(self) -> SimEvent:
        self._n += 1
        k = 3 if self.rng.random() < self.three_way_share else 2
        outs = ["Home", "Away", "Draw"][:k]
        logits = self.rng.normal(0, 0.6, k)
        if k == 3:
            logits[2] -= 0.3
        ev = SimEvent(f"EV{self._n:05d}", outs, logits, self.tick + self.window_ticks)
        for b in self.books.values():
            ev.bias[b.name] = self.rng.normal(0, b.bias_sd, k)
            ev.quotes[b.name] = self._price(ev, b)
            ev.quote_tick[b.name] = self.tick
        self.events[ev.event_id] = ev
        return ev

    def step(self):
        self.tick += 1
        for ev in self.events.values():
            if self.tick > ev.start_tick:
                continue
            ev.logits = ev.logits + self.rng.normal(0, self.drift_sd, len(ev.outcomes))
            news = self.rng.random() < self.jump_prob   # injury / lineup news
            if news:
                ev.logits = ev.logits + self.rng.normal(0, self.jump_sd, len(ev.outcomes))
            draws = self.rng.random(len(self.books))
            for b, u in zip(self.books.values(), draws):
                # on news most books pull and re-post fast; the laggards create the arbs
                p = min(0.97, 0.55 + b.update_prob) if news else b.update_prob
                if u < p:
                    ev.quotes[b.name] = self._price(ev, b)
                    ev.quote_tick[b.name] = self.tick

    def maybe_reprice(self, event_id: str, book: str, latency_s: float) -> bool:
        """During order latency the book may re-price. Returns True if it did."""
        ev, b = self.events[event_id], self.books[book]
        p = 1 - (1 - b.update_prob) ** (latency_s / self.TICK_S)
        if self.rng.random() < p:
            ev.quotes[book] = self._price(ev, b)
            ev.quote_tick[book] = self.tick
            return True
        return False

    def price(self, event_id: str, book: str, outcome: str) -> float:
        ev = self.events[event_id]
        return float(ev.quotes[book][ev.outcomes.index(outcome)])

    def snapshots(self) -> Iterator[MarketSnapshot]:
        for ev in self.events.values():
            if self.tick > ev.start_tick:
                continue
            quotes = []
            for bname, dec in ev.quotes.items():
                ts = self.now   # time the feed observed the price (not when it last changed)
                for i, out in enumerate(ev.outcomes):
                    quotes.append(Quote(bname, out, float(dec[i]), None, ts))
            yield MarketSnapshot(ev.event_id, "sim", "h2h", list(ev.outcomes), quotes,
                                 ev.start_tick * self.TICK_S)

    def settle_due(self) -> Dict[str, str]:
        """Resolve events that have started; returns event_id -> winning outcome."""
        done = {}
        for eid, ev in list(self.events.items()):
            if self.tick > ev.start_tick:
                done[eid] = str(self.rng.choice(ev.outcomes, p=ev.fair()))
                del self.events[eid]
        return done
