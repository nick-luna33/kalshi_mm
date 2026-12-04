"""Live paper-trading loop: real Kalshi books + real sportsbook odds, simulated fills.

Every `interval_s`:
  1. refresh sportsbook consensus (every `odds_refresh_s`, to save API quota)
  2. for each matched Kalshi market: read the book and new trades
  3. fill resting paper quotes against the new trades
  4. recompute quotes (fair, inventory skew, limits) and re-place them
  5. settle markets Kalshi reports as finalized
Kill switches: daily loss stop, stale odds feed, collateral cap.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from arb_engine.providers import OddsAPIProvider

from .fair import FairValue, consensus, match_markets
from .kalshi import DEFAULT_SERIES, KalshiPublicClient
from .paper import PaperBroker
from .quoter import QuoteParams, make_quotes
from .rewards import RewardTracker

SPORT_FOR_SERIES = {"KXNBAGAME": "basketball_nba", "KXNFLGAME": "americanfootball_nfl",
                    "KXNHLGAME": "icehockey_nhl", "KXNCAAFGAME": "americanfootball_ncaaf",
                    "KXNCAAMBGAME": "basketball_ncaab", "KXNCAAWBGAME": "basketball_wncaab"}


@dataclass
class LiveConfig:
    bankroll: float = 100.0
    series: tuple = tuple(DEFAULT_SERIES)
    interval_s: float = 20
    odds_refresh_s: float = 300           # free Odds API plan: 300s keeps a 4-6h night to ~60-80 credits
    odds_regions: str = "us"              # each region costs credits on every pull
    daily_loss_stop: float = 0.15           # stop quoting after losing 15% of start-of-day equity
    max_collateral_frac: float = 0.8
    maker_fee_designated: bool = True


class LivePaperMM:
    def __init__(self, cfg: LiveConfig = None, qp: QuoteParams = None,
                 kalshi: KalshiPublicClient = None, odds: OddsAPIProvider = None):
        self.cfg, self.qp = cfg or LiveConfig(), qp or QuoteParams()
        self.k = kalshi or KalshiPublicClient()
        self.odds = odds or OddsAPIProvider(markets="h2h", regions=self.cfg.odds_regions)
        # quotes stay up between odds pulls; staler odds = more risk of getting picked off
        self.qp.max_fair_age_s = max(self.qp.max_fair_age_s, self.cfg.odds_refresh_s + 30)
        self.broker = PaperBroker(self.cfg.bankroll, self.cfg.maker_fee_designated)
        self.rewards = RewardTracker()
        self.unquoted_rewards = []      # active reward programs on markets the bot isn't quoting
        self.fairs: Dict[str, FairValue] = {}
        self.matches = []
        self.commence: Dict[str, float] = {}
        self.last_trade_ts: Dict[str, float] = {}
        self._odds_at = 0.0
        self.day_start_equity = self.cfg.bankroll
        self._day = time.strftime("%Y-%m-%d")

    def refresh(self):
        snaps = []
        for s in self.cfg.series:
            sp = SPORT_FOR_SERIES.get(s)
            if sp:
                snaps += self.odds.snapshots(sp)
        self.fairs = {}
        for snap in snaps:
            fv = consensus(snap)
            if fv:
                self.fairs[snap.event_id] = fv
                self.commence[snap.event_id] = snap.commence_time
        markets = []
        for s in self.cfg.series:
            markets += self.k.markets(s, "open")
        self.matches = match_markets(markets, snaps)
        self._odds_at = time.time()
        try:
            progs = self.k.incentive_programs("active", "liquidity")
            self.rewards.load(progs, self._odds_at)
            quoted = {m.ticker for m in self.matches}
            self.unquoted_rewards = sorted((p for p in progs if p.ticker not in quoted),
                                           key=lambda p: -p.daily_reward)
        except Exception as e:        # rewards are a bonus: never let them stop the bot
            print(f"reward programs unavailable: {e}")

    def step(self):
        now = time.time()
        if now - self._odds_at > self.cfg.odds_refresh_s:
            self.refresh()
        fair_by_ticker = {m.ticker: self.fairs[m.event_id].probs[m.outcome]
                          for m in self.matches if m.event_id in self.fairs}
        eq = self.broker.equity(fair_by_ticker)
        today = time.strftime("%Y-%m-%d")
        if today != self._day:              # reset the daily loss stop each day
            self._day, self.day_start_equity = today, eq
        halted = eq < self.day_start_equity * (1 - self.cfg.daily_loss_stop)
        for m in self.matches:
            fv = self.fairs.get(m.event_id)
            book = self.k.orderbook(m.ticker)
            since = self.last_trade_ts.get(m.ticker, now - self.cfg.interval_s)
            trades = self.k.trades(m.ticker, min_ts=int(since))
            if trades:
                self.broker.on_trades(m.ticker, trades)
                self.last_trade_ts[m.ticker] = trades[-1].ts
            if halted or fv is None:
                self.broker.cancel_all(m.ticker)
                self.rewards.sample(m.ticker, book, None, 0, None, 0, now)
                continue
            inv = self.broker.pos(m.ticker).inventory
            bb = round(book.best_bid * 100) if book.best_bid is not None else None
            ba = round(book.best_ask * 100) if book.best_ask is not None else None
            q = make_quotes(fv.probs[m.outcome], bb, ba, inv, self.qp,
                            fair_age_s=now - self._odds_at, dispersion=fv.dispersion,
                            secs_to_start=self.commence.get(m.event_id, 1e12) - now)
            # collateral cap: don't add risk beyond what the bankroll can cover
            if self.broker.collateral_used() > self.cfg.max_collateral_frac * max(eq, 0):
                if inv >= 0: q.bid = None
                if inv <= 0: q.ask = None
            self.broker.place(m.ticker, "bid", q.bid, q.bid_size, book, now)
            self.broker.place(m.ticker, "ask", q.ask, q.ask_size, book, now)
            rest = self.broker.resting.get(m.ticker, {})
            rb, ra = rest.get("bid"), rest.get("ask")
            self.rewards.sample(m.ticker, book, rb.price_c if rb else None, rb.size if rb else 0,
                                ra.price_c if ra else None, ra.size if ra else 0, now)
        self._settle()
        self.rewards.write()
        est, payable = self.rewards.total()
        return {"equity": round(eq, 2), "est_rewards": round(est, 2), "rewards_payable": round(payable, 2),
                "markets": len(self.matches), "halted": halted,
                "collateral": round(self.broker.collateral_used(), 2)}

    def _settle(self):
        for t, p in list(self.broker.positions.items()):
            if p.settled:
                continue
            m = self.k.market(t)
            if m.get("status") in ("finalized", "settled") and m.get("result") in ("yes", "no"):
                self.broker.settle(t, m["result"] == "yes")

    def run(self, hours: Optional[float] = None):
        end = time.time() + hours * 3600 if hours else None
        while end is None or time.time() < end:
            try:
                print(json.dumps({"t": time.strftime("%H:%M:%S"), **self.step()}))
            except Exception as e:   # network hiccup: pull everything, wait, retry
                self.broker.cancel_all()
                print(f"error, quotes pulled: {e}")
            time.sleep(self.cfg.interval_s)
