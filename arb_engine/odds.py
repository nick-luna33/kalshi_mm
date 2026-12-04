"""Odds conversions."""


def american_to_decimal(american: float) -> float:
    if american == 0:
        raise ValueError("American odds cannot be 0")
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_american(decimal: float) -> float:
    if decimal <= 1.0:
        raise ValueError("Decimal odds must be > 1.0")
    if decimal >= 2.0:
        return (decimal - 1.0) * 100.0
    return -100.0 / (decimal - 1.0)


def implied_prob(decimal: float) -> float:
    return 1.0 / decimal


def overround(decimals) -> float:
    """Sum of implied probabilities. < 1.0 means an arbitrage exists."""
    return sum(1.0 / d for d in decimals)
