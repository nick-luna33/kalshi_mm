# kalshi_mm: paper-mode Kalshi market maker

The bot posts buy and sell orders on Kalshi game-winner markets, centered on a fair price taken from sportsbook odds. It manages its inventory and pulls orders when prices go stale or risk limits trip. **Everything is paper trading.** It reads real Kalshi order books and the real trade tape, and simulates your fills. It never places an order.

The folder also includes `arb_engine/` (the earlier arbitrage engine). This project uses its Odds API client.

## Setup

```bash
pip install numpy requests pytest
export ODDS_API_KEY=...                       # the-odds-api.com
python -m kalshi_mm book KXNBAGAME            # check series tickers and live prices
python -m kalshi_mm paper --bankroll 100      # live paper trading; logs mm_fills.csv
python -m kalshi_mm rewards --filter NBA      # active liquidity-reward programs, biggest first
python -m kalshi_mm study                     # fixed vs compounding scenarios -> mm_results.json
python -m pytest tests
```

The Kalshi and Odds API connections were not tested live; this build environment couldn't reach those sites. Parsing was written from Kalshi's docs and is covered by unit tests. Run `book` first, and fix the series tickers in `kalshi.py` if Kalshi names them differently.

## How it works

| File | Role |
|---|---|
| `kalshi.py` | Public market data: markets, order book (converts NO bids to YES asks), trades. No login needed |
| `fair.py` | Removes each sportsbook's cut (power method) and takes a weighted median, leaning on sharp books. Matches Kalshi markets to sportsbook games by team name |
| `quoter.py` | Leans prices against inventory. Steps 1¢ ahead of the best price only while staying ≥ `half_edge` from fair. Pulls quotes when the fair price is stale, the books disagree, the game is near start, or fair is close to 0 or 1 |
| `paper.py` | Fills paper orders against real trades. It respects queue position, counts only trades printed after the order was placed, and charges maker fees rounded up per order |
| `live.py` | The main loop. Includes a daily loss stop, a collateral cap, an automatic daily reset, and pulls all quotes on any error |
| `sim.py` / `study.py` | Simulator and scenario study, run across many simulated runs at once |
| `fees.py` | Kalshi's published taker (0.07) and maker (0.0175) fee formulas |

## Liquidity rewards (estimated)

Kalshi pays makers for keeping orders on the book, even if they don't fill. The bot pulls the active
programs from Kalshi's public `GET /incentive_programs` endpoint (reward, Target Size and Discount Factor
for each market). Each loop it inserts your paper orders into the real order book and scores them with
Kalshi's published formula:

- **Reference Price:** the first price level where depth reaches 1/5 of the Target Size.
- **Which orders count:** only orders that help reach the Target Size.
- **Discount:** orders behind the Reference Price are scaled by Discount Factor^ticks.
- **Score:** your share of the YES side plus your share of the NO side.
- **Payout:** $1 minimum per program, and any per-account cap applies.

| Output | What it shows |
|---|---|
| Console line | `est_rewards` (accrued) and `rewards_payable` (after the $1 minimum and caps) |
| `rewards_estimate.csv` | Per program: $/day on offer, hours tracked, % of time the book was valid, your average score, estimated reward |
| `python -m kalshi_mm rewards` | Reward markets you could quote, including ones the bot isn't quoting yet |

Limits of the estimate:
- **Sampling.** The bot samples one snapshot per loop (about every 20s), while Kalshi samples every second.
- **Paper orders aren't really in the book.** Other makers don't react to them.
- **Small size earns a small share.** The default 5-contract quotes earn little against Target Sizes of 100+.
- **The program can change.** The help page lists an end date of Jan 1, 2027, and Kalshi can change or extend it. Check `kalshi.com/regulatory/notices`.

## Simulator model

- **Pro market makers.** Spreads of 1–6¢, roughly 15 seconds behind the true price. When you step ahead of them, they re-join or jump in front most of the time.
- **Thin markets.** Wide spreads come with low volume: about 600 contracts before a game in a 6¢ market, up to 40,000 in a 1¢ market. In deep 1¢ books, you sit at the back of a long queue.
- **Informed and toxic flow.** News jumps happen, including big injury news (about 0.3 per game, around 8–10 points). Informed takers hit your whole size whenever your price is stale. Part of the "random" flow leans toward the true value.
- **Your feed.** Odds refresh every 2 minutes and run about 45 seconds behind, with 1–2 points of error.

## Results: $100 start, 180 days, 100 runs per scenario

| Scenario | Median at 180 days | 10th–90th pct | Reached $1,000 | Median days to $1,000 | Net ¢ per contract | Median worst drawdown |
|---|---|---|---|---|---|---|
| Fixed size (no reinvesting) | $1,296 | $1,093–1,508 | 96% | 135 | 1.32 | 11% |
| **Full compounding** | $1,324 | $553–3,051 | 89% | 97 | 0.77 | **54%** |
| **Compound to $500, then freeze size** | **$1,702** | **$914–2,571** | 89% | 96 | 1.16 | 38% |
| Compounding, 2.5x more aggressive sizing | $667 | $131–2,892 | 80% | 77 | 0.26 | 91% |
| Hard competition, fixed | $1,121 | $911–1,354 | 72% | 151 | 1.29 | 16% |
| Hard competition, compounding | $1,049 | $343–2,186 | 77% | 107 | 0.69 | 60% |
| Hard competition, capped at $500 | $1,342 | $540–2,218 | 83% | 109 | 1.05 | 47% |
| Brutal (slow, inaccurate, out-competed), fixed | $904 | $582–1,165 | 29% | – | 1.14 | 25% |
| Brutal, compounding | $582 | $192–1,640 | 51% | – | 0.49 | 70% |
| Compounding, no maker fee on the series | $2,229 | $868–4,201 | 97% | 70 | 1.12 | 50% |
| Compounding, half the market volume | $585 | $345–1,481 | 33% | 117 | 0.68 | 54% |
| Compounding, faster feed (30s, 15s lag) | $1,397 | $570–2,762 | 90% | 93 | 0.86 | 52% |

Average daily return by account size, with full compounding:

| Equity | $0–200 | $200–500 | $500–1k | $1k–2k | $2k–5k |
|---|---|---|---|---|---|
| Daily return | 4.7% | 2.5% | 1.4% | 0.7% | 0.3% |

## What reinvesting changes

1. **It helps early, then stops helping.** Below $500, larger quotes still get filled, so compounding speeds things up: about 97 days to $1,000 instead of 135. Above $1,000, the thin markets can't absorb more size, and daily returns fall from 4.7% to 0.3%.
2. **Bigger size gets picked off harder.** When news hits, informed traders take your whole quote. Noise flow is capped, but losses to news keep growing with size. Profit per contract fell from 1.32¢ to 0.77¢.
3. **The spread of outcomes widens and drawdowns get worse.** The median at 180 days barely moved ($1,296 → $1,324). The bad-case 10th percentile fell from $1,093 to $553, and the typical worst drawdown went from 11% to 54%.
4. **Best policy: compound to about $500, then freeze size.** That gave the highest median ($1,702) and the best bad case ($914). Any extra profit should go into new markets, not bigger quotes.
5. **Fees and volume matter more than speed.** Removing the maker fee added about $900 to the median. Halving volume cut the median by more than half. A faster feed added only about $70.

## Read this before trusting the numbers

The simulator **assumes the opportunity exists**: wide pre-game spreads with enough uninformed flow to earn from. Even the "brutal" scenario still has a small edge built in. Whether real Kalshi game markets look like this is exactly what the live paper mode measures. Run `paper` across a few hundred markets. In `mm_fills.csv`, compare your profit per contract and how often you get picked off against the table above. If the real profit per contract after fees is below about 0.5¢, don't go live.

Also unmodeled: Kalshi's legal status in your state can change, profits are taxable, and in-game trading (the bot stops before tip-off) would be far riskier.
