"""Summaries and Monte Carlo / sensitivity analysis."""
from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np

from .engine import SimEngine
from .executor import ExecConfig
from .ledger import LimitModel
from .providers import DEFAULT_BOOKS


def summarize(e: SimEngine) -> dict:
    d = e.days
    start = e.ledger.start_bankroll
    end = e.ledger.total()
    recs = [r for r in e.records if r.pnl is not None]
    by = lambda s: [r.pnl for r in recs if r.status == s]
    attempted = sum(x.attempted for x in d)
    acct = e.ledger.accounts
    soft_dead = [a.dead_at_day for a in acct.values() if a.limits_winners]
    first_cut = None
    return {
        "days": len(d),
        "start_bankroll": start,
        "end_bankroll": round(end, 2),
        "return_pct": round((end / start - 1) * 100, 2),
        "raw_arbs_seen": sum(x.detected for x in d),
        "attempted": attempted,
        "complete": sum(x.complete for x in d),
        "hedged": sum(x.hedged for x in d),
        "partial_unhedged": sum(x.partial for x in d),
        "aborted_no_exposure": sum(x.aborted for x in d),
        "turnover": round(sum(x.turnover for x in d), 0),
        "avg_pnl_complete": round(float(np.mean(by("complete"))), 2) if by("complete") else None,
        "avg_pnl_hedged": round(float(np.mean(by("hedged"))), 2) if by("hedged") else None,
        "pnl_first_30d": round(sum(x.pnl for x in d[:30]), 2),
        "pnl_last_30d": round(sum(x.pnl for x in d[-30:]), 2),
        "soft_books_dead": sum(1 for x in soft_dead if x >= 0),
        "soft_books_restricted": sum(1 for a in acct.values() if a.limits_winners and a.cuts > 0),
        "soft_books_total": len(soft_dead),
        "soft_book_dead_days": sorted(x for x in soft_dead if x >= 0),
        "daily_bankroll": [round(x.bankroll, 2) for x in d],
        "daily_attempts": [x.attempted for x in d],
    }


def _one(args):
    seed, days, kw = args
    e = SimEngine(seed=seed, **kw)
    e.run(days)
    return summarize(e)


def _run(runs, days, **kw) -> Dict[str, float]:
    import multiprocessing as mp
    with mp.Pool(mp.cpu_count()) as pool:
        results = pool.map(_one, [(s, days, copy.deepcopy(kw)) for s in range(runs)])
    rets, l30, dead, att, unhedged = [], [], [], [], []
    for r in results:
        rets.append(r["return_pct"]); l30.append(r["pnl_last_30d"])
        dead.append(r["soft_books_restricted"]); att.append(r["attempted"])
        unhedged.append(r["partial_unhedged"])
    rets = np.array(rets)
    return {
        "median_return_pct": round(float(np.median(rets)), 2),
        "p5_return_pct": round(float(np.percentile(rets, 5)), 2),
        "p95_return_pct": round(float(np.percentile(rets, 95)), 2),
        "prob_loss": round(float((rets < 0).mean()), 3),
        "median_pnl_last_30d": round(float(np.median(l30)), 2),
        "median_soft_books_restricted": float(np.median(dead)),
        "median_arbs_attempted": float(np.median(att)),
        "median_unhedged_events": float(np.median(unhedged)),
        "median_daily_bankroll": [round(float(x), 2) for x in
                                  np.median([r["daily_bankroll"] for r in results], axis=0)],
    }


def montecarlo(runs=100, days=90, log=print) -> dict:
    scen = {}
    scen["baseline"] = _run(runs, days)
    scen["no_account_limits"] = _run(runs, days, limit_model=LimitModel(base_hazard=0.0, hazard_growth=0.0))
    scen["harsh_limits_2x"] = _run(runs, days, limit_model=LimitModel(base_hazard=0.06, hazard_growth=0.10))
    scen["slow_human_execution_25s"] = _run(runs, days, exec_cfg=ExecConfig(latency_s=25))
    scen["fast_bot_execution_2s"] = _run(runs, days, exec_cfg=ExecConfig(latency_s=2))
    from .risk import RiskConfig
    scen["feed_5min_free_tier"] = _run(runs, days, poll_interval_s=300)
    scen["feed_realtime_30s"] = _run(runs, days, poll_interval_s=30)
    scen["min_margin_0.5pct"] = _run(runs, days, risk=RiskConfig(min_margin=0.005))
    scen["min_margin_2pct"] = _run(runs, days, risk=RiskConfig(min_margin=0.02))
    scen["bankroll_2500"] = _run(runs, days, bankroll=2500)
    scen["bankroll_50000"] = _run(runs, days, bankroll=50_000)
    return {"runs": runs, "days": days, "scenarios": scen}
