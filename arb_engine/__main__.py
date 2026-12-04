"""CLI.

  python -m arb_engine simulate --days 90 --bankroll 10000
  python -m arb_engine montecarlo --runs 200 --days 90
  python -m arb_engine scan --sports basketball_nba,americanfootball_nfl --interval 300
  python -m arb_engine calc 2.10 2.10 --stake 1000
"""
import argparse
import json

from .odds import overround
from .staking import equal_payout_stakes
from .models import Quote


def main():
    ap = argparse.ArgumentParser(prog="arb_engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calc", help="stake split for decimal odds")
    c.add_argument("odds", nargs="+", type=float)
    c.add_argument("--stake", type=float, default=1000)

    s = sub.add_parser("simulate", help="one simulated run")
    s.add_argument("--days", type=int, default=90)
    s.add_argument("--bankroll", type=float, default=10_000)
    s.add_argument("--seed", type=int, default=0)

    m = sub.add_parser("montecarlo", help="many runs + sensitivity")
    m.add_argument("--runs", type=int, default=100)
    m.add_argument("--days", type=int, default=90)
    m.add_argument("--out", default="results.json")

    l = sub.add_parser("scan", help="live odds via The Odds API (paper only)")
    l.add_argument("--sports", default="basketball_nba,americanfootball_nfl,icehockey_nhl")
    l.add_argument("--interval", type=int, default=300)
    l.add_argument("--iterations", type=int, default=None)
    l.add_argument("--bookmakers", default=None)

    a = ap.parse_args()
    if a.cmd == "calc":
        o = overround(a.odds)
        best = {str(i): Quote("b", str(i), d) for i, d in enumerate(a.odds)}
        st = equal_payout_stakes(best, a.stake)
        print(f"overround {o:.4f} -> {'ARB' if o < 1 else 'no arb'}, margin {(1/o-1)*100:.2f}%")
        for i, d in enumerate(a.odds):
            print(f"  outcome {i}: odds {d:.3f} stake ${st[str(i)]:.2f} returns ${st[str(i)]*d:.2f}")
    elif a.cmd == "simulate":
        from .engine import SimEngine
        from .report import summarize
        e = SimEngine(bankroll=a.bankroll, seed=a.seed)
        e.run(a.days)
        print(json.dumps(summarize(e), indent=2))
    elif a.cmd == "montecarlo":
        from .report import montecarlo
        res = montecarlo(a.runs, a.days)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res["scenarios"], indent=2))
    elif a.cmd == "scan":
        from .engine import LiveScanner
        from .providers import OddsAPIProvider
        p = OddsAPIProvider(bookmakers=a.bookmakers)
        LiveScanner(a.sports.split(","), provider=p).run(a.interval, a.iterations)


if __name__ == "__main__":
    main()
