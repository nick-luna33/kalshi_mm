"""Vectorized market-making simulator (many runs x many games at once).

Per game, each 15-second tick:
  true prob     logit random walk + news jumps
  competitors   professional makers quoting around fair as of ~15s ago, spread 1-6c
  our fair      sportsbook consensus: polled every `poll_ticks`, `lag_ticks` behind, small bias
  our quotes    same formula as quoter.make_quotes (improve by 1c while >= half_edge from fair)
  informed flow after news, takes any quote that's stale by more than its taker cost (all our size)
  noise flow    Poisson takers; we get it when we're best, half of it when tied
At the window end the game settles YES with the final true probability.

Sizing is set each day from equity, so `compound=True` reinvests every dollar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SimParams:
    runs: int = 200
    days: int = 180
    games_per_day: int = 10
    ticks: int = 720                 # 3 hours pre-game at 15s
    start_equity: float = 100.0
    compound: bool = True
    sizing_cap_equity: float = 1e12  # compound only up to this equity, then freeze size
    deposits: tuple = ()             # ((day, amount), ...) cash added at the start of that day
    games_per_dollar: float = 0.0    # >0: quote min(games_per_day, max(min_games, equity * this)) games a day
    min_games: int = 10
    maker_fee_share: float = 1.0     # share of quoted markets that charge maker fees
    # sizing (per $ of equity when compounding; the $100 values when fixed)
    coll_frac_per_game: float = 0.08   # max worst-case collateral per game, as share of equity
    size_frac_of_inv: float = 0.25     # quote size = 25% of the per-game inventory cap
    # quoting
    half_edge_c: float = 2.0
    skew_c: float = 3.0
    maker_fee_designated: bool = True
    # information
    poll_ticks: int = 8              # odds refresh every 2 min
    lag_ticks: int = 3               # sportsbook / feed lag ~45s
    comp_lag_ticks: int = 1
    our_bias_sd: float = 0.012
    comp_bias_sd: float = 0.008
    drift_sd: float = 0.003
    jump_prob: float = 0.005         # routine line moves
    jump_sd: float = 0.07
    big_news_prob: float = 0.0004    # injury / lineup bombs: ~0.3 per game window, ~8-10 pts
    big_news_sd: float = 0.35
    # market
    spread_choices: tuple = (1, 2, 3, 4, 6)
    spread_probs: tuple = (0.35, 0.25, 0.20, 0.12, 0.08)
    # pre-game taker volume per game (contracts) by competitor spread: wide spreads exist
    # because flow is thin. Tight 1c markets have volume but no room to improve.
    volume_by_spread: tuple = ((1, 40000), (2, 8000), (3, 3000), (4, 1500), (6, 600))
    volume_mult: float = 1.0
    taker_mean_size: float = 20.0
    # when we improve the market, pros respond (they are faster and were there first)
    p_alone: float = 0.1             # we stay alone at the best price this tick
    p_tied: float = 0.3              # they join us (they keep time priority)
    tied_share: float = 0.25         # our share at a shared level in a thin market (1,500 contracts)
                                     # scaled down by depth: deep 1c books leave us at the back of a long queue
    # (remaining prob: they step in front of us and we get nothing)
    toxic_share: float = 0.5         # share of 'noise' takers who trade in the direction of true value
    informed_prob: float = 0.6
    informed_threshold_c: float = 1.5
    seed: int = 0


def _sig(x):
    return 1 / (1 + np.exp(-x))


def simulate(p: SimParams) -> dict:
    rng = np.random.default_rng(p.seed)
    R, G, T = p.runs, p.games_per_day, p.ticks
    equity = np.full(R, p.start_equity)
    path = np.zeros((R, p.days))
    contracts = np.zeros(R); fees = np.zeros(R); informed_loss = np.zeros(R)
    comp_edge = np.zeros(R); comp_n = np.zeros(R)   # competitor P&L vs true value (calibration check)
    alive = np.ones(R, bool)

    dep = dict(p.deposits)
    for d in range(p.days):
        if d in dep:
            equity = equity + np.where(alive | (equity > 0), dep[d], 0)
            alive = alive | (equity > 1.0)
        if p.games_per_dollar > 0:
            active = np.clip(np.floor(equity * p.games_per_dollar), p.min_games, G)
        else:
            active = np.full(R, G)
        game_on = np.arange(G)[None, :] < active[:, None]
        fee_on = rng.random((R, G)) < p.maker_fee_share
        base_eq = np.minimum(equity, p.sizing_cap_equity) if p.compound else np.full(R, p.start_equity)
        maxinv = np.floor(np.maximum(base_eq, 0) * p.coll_frac_per_game / 0.5)
        maxinv = np.where(alive, maxinv, 0)
        size = np.maximum(1, np.floor(maxinv * p.size_frac_of_inv)) * (maxinv > 0)
        maxinv = maxinv[:, None]; size = size[:, None]

        spread = rng.choice(p.spread_choices, size=(R, G), p=p.spread_probs)
        vol = np.zeros((R, G))
        for sp, v in p.volume_by_spread:
            vol = np.where(spread == sp, v, vol)
        tshare = np.minimum(0.3, p.tied_share * 1500 / vol)
        lam = vol * p.volume_mult / (T * p.taker_mean_size) * rng.lognormal(-0.125, 0.5, (R, G))
        x = rng.normal(0, 0.6, (R, G))
        hist = np.zeros((T + 1, R, G)); hist[0] = x
        ob = rng.normal(0, p.our_bias_sd, (R, G))
        cb = rng.normal(0, p.comp_bias_sd, (R, G))
        inv = np.zeros((R, G)); cash = np.zeros((R, G))
        our_fair = _sig(x) + ob

        for t in range(1, T + 1):
            x = x + rng.normal(0, p.drift_sd, (R, G))
            jump = rng.random((R, G)) < p.jump_prob
            x = x + jump * rng.normal(0, p.jump_sd, (R, G))
            big = rng.random((R, G)) < p.big_news_prob
            x = x + big * rng.normal(0, p.big_news_sd, (R, G))
            hist[t] = x
            ptrue = _sig(x)
            if t % p.poll_ticks == 0:
                our_fair = np.clip(_sig(hist[max(0, t - p.lag_ticks)]) + ob, 0.01, 0.99)
            comp = np.clip(_sig(hist[max(0, t - p.comp_lag_ticks)]) + cb, 0.01, 0.99)
            cbid = np.floor(comp * 100 - spread / 2)
            cask = np.ceil(comp * 100 + spread / 2)
            cask = np.where(cask <= cbid, cbid + 1, cask)

            r = our_fair * 100 - p.skew_c * inv / np.maximum(1, maxinv)
            bid = np.minimum(np.floor(r - p.half_edge_c), cbid + 1)
            ask = np.maximum(np.ceil(r + p.half_edge_c), cask - 1)
            bid = np.clip(bid, 1, 98); ask = np.clip(ask, 2, 99)
            ok = (our_fair > 0.06) & (our_fair < 0.94) & (t < T - 20) & alive[:, None] & game_on
            bsz = np.where(ok, np.minimum(size, np.maximum(0, maxinv - inv)), 0)
            asz = np.where(ok, np.minimum(size, np.maximum(0, maxinv + inv)), 0)

            # informed takers pick off stale quotes
            tp = ptrue * 100
            inf_buy = (ask < tp - p.informed_threshold_c) & (rng.random((R, G)) < p.informed_prob) & (asz > 0)
            inf_sell = (bid > tp + p.informed_threshold_c) & (rng.random((R, G)) < p.informed_prob) & (bsz > 0)
            fill_a = np.where(inf_buy, asz, 0.0)
            fill_b = np.where(inf_sell, bsz, 0.0)
            informed_loss += ((fill_a * (tp - ask) + fill_b * (bid - tp)) / 100).sum(1) * (inf_buy | inf_sell).any(1)

            # other takers: mostly random, some lean toward true value (toxic flow)
            nb = rng.poisson(lam / 2); ns = rng.poisson(lam / 2)
            buy_sz = np.where(nb > 0, rng.gamma(np.maximum(nb, 1), p.taker_mean_size), 0)
            sell_sz = np.where(ns > 0, rng.gamma(np.maximum(ns, 1), p.taker_mean_size), 0)
            mid = (bid + ask) / 2
            lean = np.sign(tp - mid) * (np.abs(tp - mid) > 0.5)
            tox = (buy_sz + sell_sz) * p.toxic_share
            buy_sz = buy_sz * (1 - p.toxic_share) + tox * (lean > 0) + tox * 0.5 * (lean == 0)
            sell_sz = sell_sz * (1 - p.toxic_share) + tox * (lean < 0) + tox * 0.5 * (lean == 0)

            def share(ours_better, ours_equal):
                u = rng.random((R, G))
                improved = np.where(u < p.p_alone, 1.0, np.where(u < p.p_alone + p.p_tied, tshare, 0.0))
                return np.where(ours_better, improved, np.where(ours_equal, tshare, 0.0))
            share_a = share(ask < cask, ask == cask)
            share_b = share(bid > cbid, bid == cbid)
            fill_a = fill_a + np.minimum(asz - fill_a, np.floor(share_a * buy_sz))
            fill_b = fill_b + np.minimum(bsz - fill_b, np.floor(share_b * sell_sz))
            # what's left goes to competitors at their prices; informed takers also hit stale comps
            ca = np.maximum(0, buy_sz - fill_a) + (cask < tp - p.informed_threshold_c) * p.informed_prob * 50
            cbq = np.maximum(0, sell_sz - fill_b) + (cbid > tp + p.informed_threshold_c) * p.informed_prob * 50
            comp_edge += (ca * (cask - tp) + cbq * (tp - cbid)).sum(1)
            comp_n += (ca + cbq).sum(1)

            fee_a = np.where(fill_a > 0, np.ceil(np.round(0.0175 * fill_a * (ask / 100) * (1 - ask / 100) * 100, 9)) / 100, 0)
            fee_b = np.where(fill_b > 0, np.ceil(np.round(0.0175 * fill_b * (bid / 100) * (1 - bid / 100) * 100, 9)) / 100, 0)
            if not p.maker_fee_designated:
                fee_a = fee_a * 0; fee_b = fee_b * 0
            fee_a = fee_a * fee_on; fee_b = fee_b * fee_on
            inv += fill_b - fill_a
            cash += fill_a * ask / 100 - fill_b * bid / 100 - fee_a - fee_b
            contracts += (fill_a + fill_b).sum(1)
            fees += (fee_a + fee_b).sum(1)

        y = rng.random((R, G)) < _sig(x)
        day_pnl = (cash + inv * y).sum(1)
        equity = equity + np.where(alive, day_pnl, 0)
        alive &= equity > 1.0
        path[:, d] = equity

    hit = path >= 1000
    days_to_1k = np.where(hit.any(1), hit.argmax(1) + 1, -1)
    peak = np.maximum.accumulate(path, axis=1)
    mdd = ((peak - path) / peak).max(1)
    return {"path": path, "days_to_1k": days_to_1k, "contracts": contracts, "fees": fees,
            "informed_loss": informed_loss, "comp_cents_per_contract": comp_edge / np.maximum(comp_n, 1), "max_drawdown": mdd, "bust": ~alive}


def summarize(res: dict, p: SimParams) -> dict:
    path = res["path"]
    final = path[:, -1]
    d1k = res["days_to_1k"]
    pnl = final - p.start_equity
    per_c = np.where(res["contracts"] > 0, pnl / np.maximum(res["contracts"], 1) * 100, 0)
    reached = d1k > 0
    return {
        "median_equity_day30": round(float(np.median(path[:, min(29, p.days - 1)])), 2),
        "median_equity_day90": round(float(np.median(path[:, min(89, p.days - 1)])), 2),
        "median_final_equity": round(float(np.median(final)), 2),
        "p10_final": round(float(np.percentile(final, 10)), 2),
        "p90_final": round(float(np.percentile(final, 90)), 2),
        "prob_reach_1000": round(float(reached.mean()), 3),
        "median_days_to_1000": int(np.median(d1k[reached])) if reached.any() else None,
        "prob_bust": round(float(res["bust"].mean()), 3),
        "prob_loss": round(float((final < p.start_equity).mean()), 3),
        "median_net_cents_per_contract": round(float(np.median(per_c)), 2),
        "median_contracts": int(np.median(res["contracts"])),
        "median_fees": round(float(np.median(res["fees"])), 2),
        "median_picked_off_loss": round(float(np.median(res["informed_loss"])), 2),
        "competitor_gross_cents_per_contract": round(float(np.median(res["comp_cents_per_contract"])), 2),
        "median_max_drawdown_pct": round(float(np.median(res["max_drawdown"]) * 100), 1),
        "median_path": [round(float(v), 2) for v in np.median(path, axis=0)],
    }
