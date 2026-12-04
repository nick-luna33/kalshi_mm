import math

from kalshi_mm.kalshi import parse_orderbook
from kalshi_mm.rewards import Accrual, Program, RewardTracker, parse_programs, side_share, snapshot_score


def prog(target=100, df=0.5, reward=100.0, start=0, end=86400, cap=None):
    return Program("p1", "T", "liquidity", start, end, reward, df, target, cap)


def test_parse_programs_units():
    ps = parse_programs({"incentive_programs": [{
        "id": "x", "market_id": "m", "market_ticker": "KXNBAGAME-A", "incentive_type": "liquidity",
        "incentive_description": "d", "start_date": "2026-12-01T00:00:00Z", "end_date": "2026-12-02T00:00:00Z",
        "period_reward": 1000000, "paid_out": False, "discount_factor_bps": 5000, "target_size_fp": "300.00"},
        {"id": "v", "market_ticker": "Z", "incentive_type": "volume", "start_date": "2026-12-01T00:00:00Z",
         "end_date": "2026-12-02T00:00:00Z", "period_reward": 1}]})
    assert len(ps) == 1
    p = ps[0]
    assert p.period_reward == 100.0 and p.discount_factor == 0.5 and p.target_size == 300
    assert math.isclose(p.daily_reward, 100.0)


def test_side_excluded_when_depth_short():
    assert side_share([(0.45, 50)], (0.46, 10), target=100, discount=0.5) is None


def test_side_share_reference_and_discount():
    # others: 40 @45c, 100 @43c. target 100 -> reference = first level reaching 20 contracts
    # ours 10 @46c is alone on top (10 < 20), so reference falls to 45c
    share = side_share([(0.45, 40), (0.43, 100)], (0.46, 10), target=100, discount=0.5)
    # qualifying: ours 10 (x1), 40@45 (x1), 100@43 is 2 ticks below ref (x0.25) -> 25
    assert math.isclose(share, 10 / (10 + 40 + 25))


def test_orders_beyond_target_dont_count():
    share = side_share([(0.50, 100)], (0.40, 50), target=100, discount=1.0)
    assert share == 0.0


def test_snapshot_score_uses_no_side_for_asks():
    bk = parse_orderbook("T", {"orderbook_fp": {"yes_dollars": [["0.45", "200"]], "no_dollars": [["0.50", "200"]]}})
    p = prog(target=100, df=1.0)
    # book: YES bid 45c, NO bid 50c (= YES ask 50c). Our YES ask 49c = NO bid 51c, best on NO side
    s = snapshot_score(bk, (0.46, 50), (0.49, 50), p)
    assert math.isclose(s, 2 * 50 / 250)                   # ours 50 + others 200 qualify on each side
    # an ask worse than the book (54c YES = 46c NO bid) is behind 200 contracts that already fill the target
    assert math.isclose(snapshot_score(bk, (0.46, 50), (0.54, 50), p), 50 / 250)


def test_tracker_accrual_and_min_payout(tmp_path):
    bk = parse_orderbook("T", {"orderbook_fp": {"yes_dollars": [["0.45", "100"]], "no_dollars": [["0.50", "100"]]}})
    tr = RewardTracker(log_path=str(tmp_path / "r.csv"), max_gap_s=1e9)
    tr.load([prog(target=100, df=1.0, reward=100.0)], now=10)
    tr.sample("T", bk, 46, 100, 49, 100, now=0)
    tr.sample("T", bk, 46, 100, 49, 100, now=43200)       # half the period
    a = tr.acc["p1"]
    # our 100 contracts are best on both sides and alone fill the target -> share 1.0 each side
    assert math.isclose(a.estimate, 100.0 * (2.0 / 2) * 0.5)
    assert a.payable == 50.0
    small = Accrual(prog(), estimate=0.99)
    assert small.payable == 0.0                             # under the $1 minimum
    capped = Accrual(prog(cap=5.0), estimate=20.0)
    assert capped.payable == 5.0
    tr.write()
