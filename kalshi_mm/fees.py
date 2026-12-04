"""Kalshi fee formulas (general schedule; check kalshi.com/fee-schedule before trading).

taker: round_up(0.07   * C * P * (1-P))   to the next cent, per order
maker: round_up(0.0175 * C * P * (1-P))   only on series designated for maker fees

The per-order round-up matters a lot at small size: 1 contract at 50c owes
0.44c of maker fee but pays a full 1c.
"""
import math

TAKER_RATE = 0.07
MAKER_RATE = 0.0175


def _fee(rate: float, contracts: int, price: float) -> float:
    if contracts <= 0:
        return 0.0
    raw = rate * contracts * price * (1 - price)
    return math.ceil(round(raw * 100, 9)) / 100.0


def taker_fee(contracts: int, price: float) -> float:
    return _fee(TAKER_RATE, contracts, price)


def maker_fee(contracts: int, price: float, designated: bool = True) -> float:
    return _fee(MAKER_RATE, contracts, price) if designated else 0.0
