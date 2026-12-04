"""Scenario study: fixed sizing vs full compounding from $100, across competition regimes."""
from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from .sim import SimParams, simulate, summarize

REGIMES = {
    "soft":  dict(p_alone=0.2, p_tied=0.4, toxic_share=0.4),
    "base":  dict(),
    "hard":  dict(p_alone=0.05, p_tied=0.2, toxic_share=0.6, our_bias_sd=0.015),
}

SCENARIOS = {
    "base_fixed":                ("base", dict(compound=False)),
    "base_compound":             ("base", dict()),
    "soft_compound":             ("soft", dict()),
    "hard_compound":             ("hard", dict()),
    "hard_fixed":                ("hard", dict(compound=False)),
    "base_compound_no_maker_fee": ("base", dict(maker_fee_designated=False)),
    "base_compound_fast_feed":   ("base", dict(poll_ticks=2, lag_ticks=1)),
    "base_compound_slow_feed":   ("base", dict(poll_ticks=20, lag_ticks=4)),
    "base_compound_half_volume": ("base", dict(volume_mult=0.5)),
    "base_compound_2.5x_size":   ("base", dict(coll_frac_per_game=0.2)),
    "base_compound_capped_500":  ("base", dict(sizing_cap_equity=500)),
    "hard_compound_capped_500":  ("hard", dict(sizing_cap_equity=500)),
}


def _chunk(args):
    p = args
    r = simulate(p)
    return r


def run_scenario(base: SimParams, regime: str, over: dict, workers: int = 2) -> dict:
    p = replace(base, **REGIMES[regime], **over)
    per = p.runs // workers
    parts = [replace(p, runs=per, seed=p.seed + 97 * i) for i in range(workers)]
    with mp.Pool(workers) as pool:
        res = pool.map(_chunk, parts)
    merged = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    s = summarize(merged, replace(p, runs=per * workers))
    # capacity: average daily return by equity level (compounding runs)
    path = merged["path"]
    prev = np.concatenate([np.full((path.shape[0], 1), p.start_equity), path[:, :-1]], axis=1)
    ret = path / prev - 1
    bins = [0, 200, 500, 1000, 2000, 5000, 1e9]
    cap = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (prev >= lo) & (prev < hi)
        if m.sum() > 50:
            cap[f"${lo:,.0f}-{'' if hi == 1e9 else f'${hi:,.0f}'}"] = round(float(ret[m].mean() * 100), 3)
    s["avg_daily_return_pct_by_equity"] = cap
    return s


def main(runs=100, days=180, out="mm_results.json"):
    base = SimParams(runs=runs, days=days)
    results = {}
    for name, (reg, over) in SCENARIOS.items():
        results[name] = run_scenario(base, reg, over)
        s = results[name]
        print(f"{name:<28} final med ${s['median_final_equity']:>9,.0f}  p10 ${s['p10_final']:>8,.0f}  "
              f"p90 ${s['p90_final']:>9,.0f}  P(1k) {s['prob_reach_1000']:.2f}  days {s['median_days_to_1000']}  "
              f"P(loss) {s['prob_loss']:.2f}  c/ct {s['median_net_cents_per_contract']}  "
              f"DD {s['median_max_drawdown_pct']}%", flush=True)
    with open(out, "w") as f:
        json.dump({"runs": runs, "days": days, "results": results}, f, indent=1)
    return results


if __name__ == "__main__":
    main()
