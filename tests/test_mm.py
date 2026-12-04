import math

import numpy as np

from arb_engine.models import MarketSnapshot, Quote
from kalshi_mm.fair import consensus, devig, match_markets, team_score
from kalshi_mm.fees import maker_fee, taker_fee
from kalshi_mm.kalshi import Trade, parse_orderbook, parse_trades
from kalshi_mm.paper import PaperBroker
from kalshi_mm.quoter import QuoteParams, make_quotes


def test_fees_round_up_per_order():
    assert taker_fee(100, 0.5) == 1.75
    assert maker_fee(1, 0.5) == 0.01          # 0.4375c rounds up to a full cent
    assert maker_fee(100, 0.5) == 0.44
    assert maker_fee(100, 0.5, designated=False) == 0.0


def test_devig_sums_to_one_and_orders():
    p = devig([1.80, 2.10])
    assert math.isclose(sum(p), 1.0)
    assert p[0] > p[1]
    m = devig([1.80, 2.10], "multiplicative")
    assert math.isclose(m[0], (1 / 1.8) / (1 / 1.8 + 1 / 2.1))


def test_consensus_needs_books_and_weights_sharps():
    qs = []
    for b, (a, h) in {"pinnacle": (1.90, 1.95), "x": (1.80, 2.05), "y": (1.82, 2.02)}.items():
        qs += [Quote(b, "A", a, timestamp=1), Quote(b, "B", h, timestamp=1)]
    fv = consensus(MarketSnapshot("e", "s", "h2h", ["A", "B"], qs))
    assert fv and fv.n_books == 3 and math.isclose(sum(fv.probs.values()), 1.0)
    assert consensus(MarketSnapshot("e", "s", "h2h", ["A", "B"], qs[:2])) is None


def test_quotes_respect_edge_and_inventory():
    p = QuoteParams(half_edge_c=2, size=5, max_inventory=10)
    q = make_quotes(0.50, 44, 56, 0, p)
    assert q.bid == 45 and q.ask == 55            # improve by 1c, still >= 2c from fair
    q = make_quotes(0.50, 49, 51, 0, p)
    assert q.bid == 48 and q.ask == 52            # won't join a market tighter than our edge
    q = make_quotes(0.50, 44, 56, 10, p)
    assert q.bid is None and q.ask is not None    # full long: only offer
    assert make_quotes(0.50, 44, 56, 0, p, fair_age_s=500).bid is None
    assert make_quotes(0.97, 90, 99, 0, p).bid is None


def test_parse_orderbook_converts_no_bids_to_yes_asks():
    bk = parse_orderbook("T", {"orderbook_fp": {"yes_dollars": [["0.45", "100.00"], ["0.47", "20.00"]],
                                                "no_dollars": [["0.50", "30.00"]]}})
    assert bk.best_bid == 0.47 and bk.best_ask == 0.50
    assert bk.qty_at("bid", 0.45) == 100


def test_paper_fills_respect_queue_and_side(tmp_path):
    br = PaperBroker(100, log_path=str(tmp_path / "f.csv"))
    bk = parse_orderbook("T", {"orderbook_fp": {"yes_dollars": [["0.45", "10.00"]], "no_dollars": [["0.45", "10.00"]]}})
    br.place("T", "bid", 45, 5, bk, now=0)        # joins 10 contracts already resting at 45
    br.on_trades("T", [Trade("1", "T", 8, 0.45, "no", 1)])
    assert br.pos("T").inventory == 0             # queue ahead absorbed it
    br.on_trades("T", [Trade("2", "T", 6, 0.45, "no", 2)])
    assert br.pos("T").inventory == 4             # 2 left ahead, 4 to us
    br.on_trades("T", [Trade("3", "T", 50, 0.60, "yes", 3)])
    assert br.pos("T").inventory == 4             # nobody hit our bid; no ask resting
    pnl = br.settle("T", True)
    assert math.isclose(pnl, 4 * (1 - 0.45) - maker_fee(4, 0.45), abs_tol=1e-9)


def test_parse_trades():
    t = parse_trades({"trades": [{"trade_id": "a", "ticker": "T", "count_fp": "3.00", "yes_price_dollars": "0.41",
                                   "no_price_dollars": "0.59", "taker_outcome_side": "yes",
                                   "created_time": "2026-11-23T20:00:00Z"}]})[0]
    assert t.count == 3 and t.yes_price == 0.41 and t.taker_outcome_side == "yes"


def test_team_matching():
    assert team_score("Los Angeles L", "Los Angeles Lakers") > team_score("Los Angeles L", "Boston Celtics")
    snaps = [MarketSnapshot("ev1", "nba", "h2h", ["Boston Celtics", "Los Angeles Lakers"],
                            [Quote("x", "Boston Celtics", 1.8), Quote("x", "Los Angeles Lakers", 2.1)], 0)]
    ms = match_markets([{"ticker": "KX-LAL", "title": "Los Angeles L at Boston Winner?",
                         "yes_sub_title": "Los Angeles L"}], snaps)
    assert ms and ms[0].outcome == "Los Angeles Lakers"


def test_sim_vectorized_matches_quoter_rule():
    # the sim's inline quote formula should agree with make_quotes
    p = QuoteParams(half_edge_c=2, skew_c=3, size=4, max_inventory=16)
    for fair, bb, ba, inv in [(0.5, 44, 56, 0), (0.62, 60, 64, 8), (0.3, 25, 35, -10)]:
        q = make_quotes(fair, bb, ba, inv, p)
        r = fair * 100 - 3 * inv / 16
        bid = min(math.floor(r - 2), bb + 1); ask = max(math.ceil(r + 2), ba - 1)
        assert q.ask == ask and (q.bid == bid or q.bid is None)


def test_small_sim_runs():
    from kalshi_mm.sim import SimParams, simulate, summarize
    p = SimParams(runs=4, days=3, ticks=120)
    s = summarize(simulate(p), p)
    assert s["median_contracts"] >= 0 and len(s["median_path"]) == 3
