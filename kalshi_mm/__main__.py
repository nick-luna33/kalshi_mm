"""CLI.

  python -m kalshi_mm study                 # fixed vs compounding scenarios -> mm_results.json
  python -m kalshi_mm sim --days 90 --fixed # one scenario
  python -m kalshi_mm paper --hours 3       # live paper trading (needs ODDS_API_KEY)
  python -m kalshi_mm book KXNBAGAME        # print open Kalshi markets + best prices
  python -m kalshi_mm rewards --filter NBA  # active liquidity-reward programs, biggest first
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser(prog="kalshi_mm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim"); s.add_argument("--days", type=int, default=90)
    s.add_argument("--runs", type=int, default=50); s.add_argument("--fixed", action="store_true")
    st = sub.add_parser("study"); st.add_argument("--runs", type=int, default=100)
    st.add_argument("--days", type=int, default=180)
    p = sub.add_parser("paper"); p.add_argument("--hours", type=float, default=None)
    p.add_argument("--bankroll", type=float, default=100); p.add_argument("--series", default=None)
    p.add_argument("--odds-refresh", type=float, default=300, help="seconds between sportsbook odds pulls")
    b = sub.add_parser("book"); b.add_argument("series")
    rw = sub.add_parser("rewards"); rw.add_argument("--filter", default="")
    rw.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    if a.cmd == "sim":
        from .sim import SimParams, simulate, summarize
        prm = SimParams(runs=a.runs, days=a.days, compound=not a.fixed)
        r = summarize(simulate(prm), prm); r.pop("median_path")
        print(json.dumps(r, indent=2))
    elif a.cmd == "study":
        from .study import main as study
        study(a.runs, a.days)
    elif a.cmd == "paper":
        from .live import LiveConfig, LivePaperMM
        cfg = LiveConfig(bankroll=a.bankroll, odds_refresh_s=a.odds_refresh)
        if a.series:
            cfg.series = tuple(a.series.split(","))
        LivePaperMM(cfg).run(a.hours)
    elif a.cmd == "rewards":
        from .kalshi import KalshiPublicClient
        progs = KalshiPublicClient().incentive_programs("active", "liquidity")
        f = a.filter.upper()
        progs = [p for p in progs if f in p.ticker.upper() or f in p.description.upper()]
        progs.sort(key=lambda p: -p.daily_reward)
        print(f"{len(progs)} active liquidity programs")
        print(f"{'ticker':<42}{'$/day':>8}{'target':>8}{'discount':>9}  ends")
        for p in progs[:a.top]:
            import time as _t
            print(f"{p.ticker:<42}{p.daily_reward:>8.2f}{p.target_size:>8.0f}{p.discount_factor:>9.2f}  "
                  f"{_t.strftime('%Y-%m-%d', _t.localtime(p.end))}")
    elif a.cmd == "book":
        from .kalshi import KalshiPublicClient
        k = KalshiPublicClient()
        for m in k.markets(a.series)[:30]:
            bk = k.orderbook(m["ticker"])
            print(f"{m['ticker']:<40} {m.get('yes_sub_title',''):<22} bid {bk.best_bid}  ask {bk.best_ask}")


if __name__ == "__main__":
    main()
