"""Fair value from sportsbook consensus, and matching Kalshi markets to games.

Each book's prices include its vig. Remove it (power method by default: it
handles the favourite-longshot bias better than proportional scaling), then
take a weighted median across books, leaning on sharp books.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from arb_engine.models import MarketSnapshot

SHARP_WEIGHTS = {"pinnacle": 3.0, "betonlineag": 1.5, "lowvig": 1.5, "circasports": 2.0,
                 "betfair_ex_uk": 2.0, "betfair_ex_eu": 2.0, "matchbook": 1.5}


def devig(decimals: List[float], method: str = "power") -> List[float]:
    imp = [1 / d for d in decimals]
    if method == "multiplicative":
        s = sum(imp)
        return [x / s for x in imp]
    # power: find k so sum(imp_i ** k) == 1
    lo, hi = 0.5, 3.0
    for _ in range(60):
        k = (lo + hi) / 2
        s = sum(x ** k for x in imp)
        if s > 1:
            lo = k
        else:
            hi = k
    p = [x ** ((lo + hi) / 2) for x in imp]
    s = sum(p)
    return [x / s for x in p]


def _wmedian(vals, weights):
    pairs = sorted(zip(vals, weights))
    tot = sum(weights); acc = 0
    for v, w in pairs:
        acc += w
        if acc >= tot / 2:
            return v
    return pairs[-1][0]


@dataclass
class FairValue:
    event_id: str
    probs: Dict[str, float]      # outcome name -> fair probability
    n_books: int
    dispersion: float            # max-min across books for outcome 0 (uncertainty signal)
    as_of: float


def consensus(snap: MarketSnapshot, min_books: int = 3, method: str = "power") -> Optional[FairValue]:
    by_book: Dict[str, Dict[str, float]] = {}
    ts = 0.0
    for q in snap.quotes:
        by_book.setdefault(q.book, {})[q.outcome] = q.decimal
        ts = max(ts, q.timestamp)
    rows = []
    for book, prices in by_book.items():
        if set(prices) != set(snap.outcomes):
            continue
        p = devig([prices[o] for o in snap.outcomes], method)
        rows.append((book, p))
    if len(rows) < min_books:
        return None
    probs = {}
    for i, o in enumerate(snap.outcomes):
        vals = [p[i] for _, p in rows]
        w = [SHARP_WEIGHTS.get(b, 1.0) for b, _ in rows]
        probs[o] = _wmedian(vals, w)
    s = sum(probs.values())
    probs = {k: v / s for k, v in probs.items()}
    first = [p[0] for _, p in rows]
    return FairValue(snap.event_id, probs, len(rows), max(first) - min(first), ts)


# ------------------------------------------------------------------ market matching
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def team_score(kalshi_name: str, book_name: str) -> float:
    """Kalshi often abbreviates ('Los Angeles L'); compare tokens and sequences."""
    a, b = _norm(kalshi_name), _norm(book_name)
    if not a or not b:
        return 0.0
    ta, tb = set(a.split()), set(b.split())
    tok = len(ta & tb) / max(1, len(ta))
    seq = difflib.SequenceMatcher(None, a, b).ratio()
    prefix = 1.0 if any(w.startswith(x) or x.startswith(w) for x in ta for w in tb if len(x) >= 1) else 0
    return 0.5 * tok + 0.4 * seq + 0.1 * prefix


@dataclass
class Match:
    ticker: str
    event_id: str
    outcome: str      # the sportsbook outcome that Kalshi's YES side corresponds to
    score: float


def match_markets(kalshi_markets: List[dict], snaps: List[MarketSnapshot],
                  min_score: float = 0.55, max_time_gap_s: float = 36 * 3600) -> List[Match]:
    """Map each Kalshi game market (YES = one team wins) to an Odds API h2h outcome."""
    from datetime import datetime
    h2h = [s for s in snaps if s.market == "h2h" and len(s.outcomes) == 2]
    out = []
    for m in kalshi_markets:
        yes_name = m.get("yes_sub_title") or m.get("subtitle") or ""
        title = m.get("title") or ""
        exp = m.get("expected_expiration_time") or m.get("close_time")
        t_exp = datetime.fromisoformat(exp.replace("Z", "+00:00")).timestamp() if exp else None
        best = None
        for s in h2h:
            if t_exp and s.commence_time and abs(t_exp - s.commence_time) > max_time_gap_s:
                continue
            # both teams must appear in the Kalshi title, the YES team must match one side
            other_ok = max(team_score(w, s.outcomes[0]) for w in [title]) + \
                       max(team_score(w, s.outcomes[1]) for w in [title])
            for o in s.outcomes:
                sc = team_score(yes_name, o) * 0.7 + 0.15 * other_ok
                if best is None or sc > best.score:
                    best = Match(m["ticker"], s.event_id, o, sc)
        if best and best.score >= min_score:
            out.append(best)
    return out
