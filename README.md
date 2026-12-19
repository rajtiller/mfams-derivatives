# Do Kalshi's Bitcoin strike ladders agree with a lognormal model?

MFAMS Fall 2026 new member research project. Direction: *Derivatives, Sensitivities and Market Relationships*.

> **Short answer.** Not with one volatility. The market prices the time of day (on the weekday in
> the sample, 9 to 11 AM EST around the US stock open carried about twice the implied volatility
> of other hours; on the Sunday it did not), a smile across strikes and a fall in implied
> volatility into expiry. A model fed Bitcoin's recent volatility misses all three, but none of
> the gaps is a profit after the spread and Kalshi's fee. Evidence: 64 hourly contracts, Dec 12 to
> 17, 2026, including every hour of one Sunday and one Wednesday (section 6).

## 1. Question and why it matters

Kalshi lists hourly contracts that pay $1 if Bitcoin is above a strike at a set time, with strikes
every $100. Read across strikes, those prices are a whole probability curve for where Bitcoin will
be in an hour. This project asks whether that curve matches a simple lognormal (Black-Scholes)
model whose only input is Bitcoin's own recent volatility, and if not, where they differ: in the
tails, close to expiry, or on weekends, and whether any gap is big enough to trade after the
bid-ask spread and Kalshi's fee.

A strike ladder is a clean test because every strike in one event shares the same expiry, the same
settlement source and the same underlying price, so differences between strikes can only come
from the shape of the probability curve. The horizon is an hour, so interest rates and dividends
play no part, and each event gives several strikes to check against each other at once.

## 2. The contract

Series **KXBTCD** ("Bitcoin price above/below"), sourced from Kalshi's contract terms (BTC.pdf, no
date on the document), its fee schedule (effective July 7, 2026) and the market page:

- **Payoff:** YES pays $1.00 if Bitcoin's expiration value is at or above the strike, else $0.
  Each strike is a separate binary contract; strikes in one hourly event are $100 apart.
- **Underlying and source:** spot price of one Bitcoin in US dollars, from CF Benchmarks' Bitcoin
  Real Time Index (BRTI).
- **Expiration value:** the simple average of BRTI over the 60 seconds before the expiration time.
  If no data is available at expiration, the market resolves to No.
- **Timing:** several contracts a day, named by a time in Eastern time (for example "BTC price today
  at 12pm EST?"). Settlement is due no later than the day after expiration. Every contract in the
  saved data stops trading at the hour in its title (its 1-minute candles end there), and that
  time is used as expiry. One market page showed an expiration time 5 minutes later; the download
  scripts record Kalshi's `close_time` and `expected_expiration_time` so this can be checked.
- **Tick size:** $0.01. Prices in the API are dollar strings (for example "0.5600").
- **Fees:** taker fee = round up(M × 0.07 × C × P × (1 − P)); maker fee uses 0.0175. KXBTCD is not
  listed among the exceptions, so M = 1 is assumed for takers. The fee peaks at 1.75¢ per contract
  at P = 50¢.
- **Position accountability:** $25,000 per strike per member (a reporting level, not a hard limit).

The exact rules text Kalshi attaches to each market is saved to `data/clean/contract_rules_sample.txt`
when the cleaning script runs.

## 3. Theory

If Bitcoin's price is lognormal with volatility σ and zero drift over the next τ years, the fair
price of a YES on "at or above K" is the risk-neutral probability

    P(S_T ≥ K) = N(d2),   d2 = [ln(S/K) − σ²τ/2] / (σ√τ)

(`src/pricer.py`). Interest is set to zero because over a few hours it changes prices by far less
than one tick. τ is measured in 365-day years because Bitcoin trades around the clock.

What the model assumes: constant volatility over the hour, no jumps or fat tails, no trading
costs, and settlement on a single price rather than a 60-second average (averaging slightly lowers
the effective variance near expiry; noted as a limitation).

No-arbitrage rules any ladder must obey, model or not: YES prices fall as the strike rises, and stay
between 0 and 1. `src/compare.py` counts every minute where a higher strike's bid is above a lower
strike's ask, which would be a free trade (`data/clean/ladder_violations.csv`).

## 4. Data

**Where the numbers in section 6 come from.** Kalshi's and Coinbase's public API pages, read one
at a time and saved as text under `data/raw/kalshi/webfetch/` and `data/raw/btc/webfetch/`. No
account or API key is needed. The scripts in section 9 rebuild every result from these saved
copies with no network. The bulk download scripts (`src/fetch_kalshi.py`, `src/fetch_btc.py`,
then `src/clean.py` and `src/compare.py`) fetch the same kind of data directly; they are included
and tested on made-up data, but the results here do not use them.

| What | Source | Resolution | Coverage |
|---|---|---|---|
| Kalshi YES bid (closing, each minute) | `GET /markets/candlesticks` | 1 minute | 64 hourly contracts (below), 3 to 9 strikes each |
| Kalshi bid and ask | same | 1 minute | Dec 17 noon contract (9 strikes) and 3 overnight strikes |
| Contract list and strikes | `GET /markets?event_ticker=...` | per event | each event used |
| Bitcoin price | Coinbase Exchange BTC-USD candles | 1 minute | 8:55 AM to 1:01 PM EST each day Dec 12 to 17; all of Dec 13 and Dec 16 |
| Bitcoin price | same | 15 minutes | Dec 11 9 AM to Dec 17 1 PM EST (for prior-day volatility) |

The 64 contracts: hourly contracts expiring at 10 AM, 11 AM, noon and 1 PM EST on each day from
Sat Dec 12 to Thu Dec 17 (24, three strikes either side of the price at the open), plus every
other hour of Sun Dec 13 and Wed Dec 16 (40, three strikes each). Together that is 256 strike
series, about 15,000 strike-minutes.

**Lining up times.** Kalshi candles are labeled by the end of their minute (`end_period_ts`).
Coinbase candles are labeled by their start, so each Bitcoin minute is relabeled by its end before
the join. Volatility at a time uses only data from before the contract opens. Time to expiry is
the contract's close minus the candle's end.

**Outcomes and the settlement proxy.** Kalshi settles on CF Benchmarks' index (BRTI), which this
project does not have. Each strike's outcome is taken from Kalshi's own price in the final minute
(YES if the bid is 50 cents or more). Coinbase's price at the close agrees on 99% of strikes in the
six-day sample and on all of them in the full days; the one disagreement was $22 from the strike.

**What is dropped, and why** (every case is listed in `data/clean/ws_data_log.txt` and
`data/clean/fd_data_log.txt`):
- a strike series that does not have exactly 60 minutes, because a value is missing or repeated
  in the copy (8 series, all on Dec 12)
- a contract-minute where a higher strike bids 2 cents or more above a lower one, which no real
  ladder allows and so marks a copy error (0 in the six-day sample, 3 of 2,880 in the full days)
- one group of three strikes whose two reads disagreed (Dec 16, noon to 1 PM, upper strikes)
- for implied volatility only, prices outside 2 to 98 cents, which say little about volatility
- two Bitcoin minutes with obvious typos, replaced by the average of their neighbors, and two
  minutes where two reads disagreed, resolved by keeping the value closer to its neighbors

## 5. Method

1. **Volatility from Bitcoin only, fixed before the contract opens.** Realized volatility over the
   prior 24 hours and prior 6 hours from Coinbase 15-minute closes. As an alternative input, the
   market's own median implied volatility in the previous hour's contract, and in the same hour
   the day before.
2. **Model price.** Each strike at each minute is priced with N(d2) (section 3), using Bitcoin's
   price at that minute and the time left to the close.
3. **Implied volatility.** For each strike-minute, the volatility at which N(d2) equals the Kalshi
   midpoint (bid plus half a cent), found by bisection between 1% and 500%.
4. **Forecast scores.** Each model's probabilities and the market's midpoint are scored against
   the outcome with the Brier score and log loss. Minutes within a contract move together, so 95%
   intervals come from resampling whole contracts.
5. **Edge after costs.** Buy YES at the ask when the model's price exceeds the ask plus Kalshi's
   taker fee; sell YES at the bid when the bid exceeds the model's price plus the fee. The ask is
   taken as the bid plus one cent (checked in section 6).
6. **Time of day (full days).** For each hour, the median implied volatility of strikes within
   $150 of Bitcoin's price at that minute, compared with that hour's realized volatility from
   1-minute and 5-minute returns. Whether 9 to 11 AM stands out is tested against all 276 ways of
   picking two of the 24 hours.

## 6. Results

Three samples, all rebuilt from saved copies of public pages with no network needed.

**6.1 Wider sample: 24 contracts.** Kalshi's hourly contracts expiring at 10 AM, 11 AM, noon and
1 PM EST on each day from Sat Dec 12 to Thu Dec 17, 2026: 24 contracts, 8 of them on the weekend.
Each has three strikes below and three above the price at the open, $100 apart (Dec 12 has some
extra strikes, and the Dec 17 noon contract nine). That is 136 strike series and 8,024
strike-minutes, of which 6,333 have a price between 2 and 98 cents. Bitcoin fell from about
$48,000 to $42,800 over the week and ended near $45,800, so the sample has calm weekend hours and
fast weekday ones. Run `python3 -m src.wide_sample`; the headline numbers are in
`data/clean/ws_summary.json`, one row per contract in `data/clean/ws_contracts.csv`, and every
repair or exclusion in `data/clean/ws_data_log.txt`.

| Figure | What it shows |
|---|---|
| `figures/ws_vol_by_hour.png` | Weekday volatility by contract hour: trailing, implied and realized |
| `figures/ws_iv_vs_realized.png` | Each contract's implied vol against the prior day's realized vol |
| `figures/ws_forecast_scores.png` | Brier scores for the market and the model with each volatility |
| `figures/ws_iv_by_minutes_left.png` | Implied vol through the hour, weekday and weekend |
| `figures/ws_smile.png` | Implied vol by distance from spot, all contracts |
| `figures/ws_edge_pnl.png` | Cumulative after-fee P&L from trading the model's signals |

Three choices of volatility are tested, each known before the contract opens: realized over the
prior 24 hours and the prior 6 hours (Coinbase 15-minute closes), and the market's own median
implied volatility in the previous hour's contract that day. A fourth, the same hour's implied
volatility the day before, was added once the time-of-day pattern below showed up.

1. **The market prices the time of day, and trailing volatility does not.** On weekdays the
   median implied volatility is 94% for the contract covering 9 to 10 AM and 91% for 10 to 11 AM,
   against about 65% realized over the prior day. Bitcoin then moved at 110% and 94% in those
   hours. For 11 AM to noon and noon to 1 PM, implied (65%, 61%) sits near or below the prior day's
   68%. The 9:30 AM US stock market open is the likely reason, but this sample cannot prove it.
2. **The first look's "volatility gap" was that hour's, not a rule.** Across the 24 contracts the
   median ratio of implied to prior-day realized volatility is 1.04, and implied is lower in only
   11 of 24. On the weekend the ratio is 0.96 (37% against 40%); on weekdays it is 1.28 (74%
   against 68%), driven by the morning hours.
3. **The previous hour's implied volatility does not predict settlement better.** On the 18
   contracts that have a previous hour in the sample, the Brier score is 0.1049 for the market,
   0.1057 for the model with 24-hour realized volatility, 0.1073 with the previous hour's implied
   volatility and 0.1085 with 6-hour realized. The previous hour's implied beats 24-hour realized
   in 9 of 18 contracts, and the 95% interval for the difference (resampling whole contracts)
   runs from −0.0024 to +0.0038, so there is no detectable difference. It is a slightly better
   forecast of the hour's actual volatility (median error 8 points against 9), but it carries the
   9:30 jump into the calmer hour that follows.
4. **The same hour yesterday does a little better, but not clearly.** On the 20 contracts from
   Dec 13 on, its Brier score is 0.1214 against 0.1242 for 24-hour realized and 0.1222 for the
   market. It wins in 8 of 20 contracts, and the interval for the difference (−0.0121 to +0.0050)
   includes zero.
5. **The smile holds across contracts.** Implied volatility rises with distance from spot in 21
   of 24 contracts. Pooled, it is 0.82 times the contract's median at spot, 1.0 at $200 away and
   1.16 at $700 away. Keeping only prices between 10 and 90 cents gives the same shape (0.82 to
   1.10 at $500), so it is not only the one-cent minimum price at the far strikes.
6. **Implied volatility falls into expiry, weekday and weekend.** Relative to each contract's
   median it goes from 1.03 with 45 to 60 minutes left to 0.84 in the last five minutes on
   weekdays, and from 1.06 to 0.80 on the weekend.
7. **No after-fee edge survives with volatility chosen in advance.** Buying or selling at the
   assumed ask or bid whenever the model's edge beats the taker fee loses 0.2 cents a signal with
   24-hour realized volatility (3,350 signals over 18 contracts), 1.2 cents with the previous
   hour's implied and 3.0 cents with 6-hour realized. Trading once per strike at 30 minutes left
   loses 2 to 7 cents a trade. The same hour yesterday makes 3.2 cents a signal over 20
   contracts, but $118 of its $134 comes from one contract (Dec 17, 9 to 10 AM, when Bitcoin
   jumped in the last ten minutes), and the interval for its mean per contract includes zero.
8. **The market is the best single forecast, narrowly.** Its Brier score is lowest on the 18-
   contract set and second lowest on the 20-contract set, and the differences are within noise.

**6.2 Full days: every hour of a Sunday and a Wednesday.** The 9 to 10 AM result in 6.1 rested
on four hours a day. To test it, all 24 hourly contracts were collected for Sun Dec 13 and Wed
Dec 16, 2026: 48 contracts (the 10 AM to 1 PM ones from 6.1, plus 40 new), 165 strike series and
9,726 strike-minutes, with Coinbase 1-minute prices for both whole days. The new contracts have
three strikes each, around the price at the open ($250 apart for the 4 to 5 PM contracts, where
Kalshi listed no $100 strikes). To compare hours fairly, each contract's implied volatility is the
median over strikes within $150 of Bitcoin's price at that minute. Run `python3 -m src.full_day`;
numbers are in `data/clean/fd_summary.json`, one row per contract in `data/clean/fd_contracts.csv`,
and repairs in `data/clean/fd_data_log.txt`.

| Figure | What it shows |
|---|---|
| `figures/fd_vol_by_hour.png` | Implied and realized volatility for each hour of both days |
| `figures/fd_iv_vs_realized.png` | Each hour's implied volatility against that hour's realized |

1. **On the Wednesday, the market priced 9 to 11 AM as the most volatile hours of the day.**
   Implied volatility was 90% for both 9 to 10 and 10 to 11 AM, the two highest of the 24 hours,
   against a median of 48% for the rest of the day. Of the 276 ways to pick two hours, none gives
   a higher ratio (exact permutation p = 0.004). Implied stayed between 41% and 56% through the
   night and from 2 PM on, apart from 8 to 9 PM.
2. **On the Sunday, there was no morning premium.** The 9 to 10 AM hour ranks 6th of 24 (40%
   against a median of 35%), and 9 to 11 AM is not unusual (p = 0.27). Implied volatility was
   highest from 7 to 11 PM (44 to 53%) and lowest from 2 to 4 PM (25%), and Bitcoin's own moves
   peaked in the same evening hours.
3. **Whether Bitcoin itself moved most at the open depends on how it is measured.** From 1-minute
   returns, 9 to 10 AM on Wednesday was the most volatile hour (117%). From 5-minute returns it
   ranks 8th (73%). One-minute returns pick up more back-and-forth in the price when trading is
   busy, so the market's morning premium is clear, but one day cannot show that it was earned.
4. **Hour by hour, implied volatility tracks the hour's realized volatility.** Across the 48 hours
   the rank correlation is 0.87 with 1-minute realized and 0.77 with 5-minute realized, against
   0.69 for the previous hour's realized. On the Sunday, implied was within 16% of the hour's
   realized on average, against 24% for the prior 24 hours' realized. On the Wednesday the two do
   equally well (31% and 24%), because several evening and overnight jumps were not priced.
5. **Implied below realized is mostly a measurement effect.** Implied is below 1-minute realized
   in 41 of 48 hours (median ratio 0.80), but the median ratio to 5-minute realized is 0.93
   (1.09 on Sunday, 0.92 on Wednesday). Comparing implied with 1-minute realized overstates how
   much the market underprices moves.
6. **The forecast ranking from 6.1 holds.** On the 46 contracts that have a previous hour, the
   Brier score is 0.1188 for the market, 0.1199 for the model with the previous hour's implied
   volatility and 0.1210 with 24-hour realized. Both differences have 95% intervals that include
   zero (resampling whole contracts).
7. **Still no after-fee edge.** Trading the model's signals at the assumed bid or ask, by the same
   rule as 6.1, loses 1.0 cent a signal with 24-hour realized volatility (6,067 signals) and 0.4
   cents with the previous hour's implied (5,518 signals), and both 95% intervals per contract
   include zero.
8. **The one-cent spread held overnight.** For three strikes in quiet hours (2 to 3 AM Sunday,
   4 to 5 AM and 8 to 9 PM Wednesday) both bid and ask were read: the ask was one cent above the
   bid in all 123 minutes with a bid between 1 and 98 cents. Reading the same bids a second time
   matched the first read in 89% of minutes, with the rest one cent apart, which is a fair guide
   to the copy noise in the saved prices.

**6.3 First look: one contract.** The noon EST contract on Thu Dec 17, 2026 (`KXBTCD-26DEC1712`),
with 9 strikes and both bid and ask. It is now one of the 24 above. Run `python3 -m src.first_look`;
numbers are in `data/clean/first_look_summary.json` and figures in `figures/fl_*.png`.

- No higher strike ever bid above a lower strike's ask (0 violations in 531 strike-minutes), and
  the spread was one cent in 99% of strike-minutes.
- With 69% volatility the median gap between the Kalshi mid and the model is 2.8 cents. The
  median implied volatility is 59%, with a smile from about 54% near spot to 62 to 70% at $400 to
  $500 away, falling from 63% to 46% into expiry.
- Matching each Kalshi minute to the same Bitcoin minute fits best (median gap 1.3 cents at 59%);
  shifting Bitcoin one minute either way roughly doubles it.
- Apparent edge swings from a third of minutes to under a quarter when volatility moves from 69%
  to 59%, which is what first suggested that "edge" here measures disagreement about volatility.

## 7. Discussion

This section is interpretation. The evidence is in section 6.

**Theory.** A lognormal model with one volatility predicts a flat implied volatility across
strikes and through the hour. Three things in the theory would bend that: jumps or fat tails
(which raise implied volatility away from spot), a settlement on a 60-second average of an index
rather than a single price (which lowers the variance left in the last minute or two), and
volatility that changes predictably during the day (which a trailing estimate averages away).

**What the evidence supports.** The clearest result is the time of day: Kalshi traders price
higher volatility for the hours around the US stock market open and lower for midday. The full
days in 6.2 show this is a weekday effect: on the Wednesday 9 to 11 AM were the two highest-priced
hours of all 24, and on the Sunday they were ordinary and the evening was busiest. That points to
the 9:30 AM US open rather than to the morning as such, though two days cannot prove it. A trailing 24-hour estimate cannot see it. This is
why the model's apparent edges look large on some contracts and vanish over the sample: much of
the "mispricing" is the market knowing which hour it is. The steady smile fits fat tails or a
taste for long shots, and the data here cannot separate them. The fall in implied volatility into
expiry fits the 60-second averaging, though part of it may come from the one-cent price grid,
since prices near 0 or $1 carry little information about volatility.

Hour by hour, the market's implied volatility follows the volatility Bitcoin then shows more
closely than any trailing estimate does, so the market appears to know which hours will be busy.
It does miss sudden jumps, such as Wednesday's evening hours.

**What it does not support.** A trading rule. No volatility choice made before the open gives a
profit after fees that holds across contracts, and the one that comes closest depends on a single
hour. The market's price is at least as good a forecast as any version of the model.

## 8. Limits and next steps

- **Small sample.** 24 contracts over six days, four hours a day. Minutes within a contract are
  strongly linked, so the contract, not the minute, is the unit for every interval above.
- **Two full days.** The six-day sample has four hours a day. The full-day sample covers every
  hour, but only one weekday and one Sunday, so the time-of-day pattern is shown for one weekday
  and one weekend day, not established. The new contracts have three strikes each, so when
  Bitcoin moved far from the open some minutes had no strike within $150 (as few as 13 minutes
  on Sunday 9 to 10 PM).
- **Realized volatility within an hour is noisy.** It comes from 60 one-minute or 12 five-minute
  returns, and the two measures disagree on how busy the Wednesday morning was (6.2, point 3).
- **Bid only, ask assumed.** The six-day and full-day samples have the closing bid each minute and
  assume the ask is one cent higher. That held in 99% of minutes on the Dec 17 noon contract and
  in all 123 minutes checked on three overnight strikes, but those asks were also copied by hand.
- **Copied data.** Kalshi's prices were read from public pages through a text tool. Series that
  did not have exactly 60 minutes were dropped (8 on Dec 12), one group of three strikes was left
  out because two reads disagreed (Dec 16, 12 to 1 PM, upper strikes), two groups were read twice,
  and two Bitcoin minutes with obvious typos were replaced by their neighbors' average. Small
  copy errors of a cent or two may remain: a second read of three series matched the first in
  89% of minutes, with the rest one cent apart. In the full-day sample one strike was read twice
  after its first read repeated another strike's prices, and two Bitcoin minutes that disagreed
  between two reads were resolved by keeping the value closer to its neighbors. Rerunning `run_all.sh` with direct API downloads would
  remove this limit.
- **Settlement proxy.** Coinbase stands in for CF Benchmarks' BRTI. The outcome comes from
  Kalshi's own final price, and Coinbase agrees on 99% of strikes; the one disagreement was $22
  from the strike.
- **Model.** The model ignores the 60-second averaging at settlement and uses one volatility per
  contract.

Next steps, in order of value: replace copied prices with direct downloads so that more full days
can be added (a few more weekdays would show whether the 9:30 premium is a regular pattern);
then fit a model with an hour-of-day volatility (or the same hour's implied volatility from
previous days) and test it on days not used to fit it.

## 9. How to run it

Rebuild every result, table and figure in section 6 from the saved copies (no network needed):

    python3 -m pip install -r requirements.txt
    python3 -m src.first_look        # 6.3: one contract, bid and ask
    python3 -m src.wide_sample       # 6.1: 24 contracts, Dec 12 to 17
    python3 -m src.full_day          # 6.2: every hour of Sun Dec 13 and Wed Dec 16
    python3 -m tests.test_pipeline   # checks the pricer and pipeline on made-up data

`notebooks/analysis.ipynb` loads those results and shows the headline numbers and figures.
`bash run_all.sh` also runs the bulk download scripts first, which need internet access to Kalshi
and Coinbase; their window and strike band are set in `src/config.py`.

    data/raw/      saved copies of the public pages (webfetch/), plus bulk downloads if run
    data/clean/    results: per-contract CSVs, summaries (JSON) and data logs
    src/           pricer, volatility, the three analysis scripts, and the download pipeline
    notebooks/     analysis notebook
    figures/       figures used here (fl_, ws_ and fd_ for 6.3, 6.1 and 6.2)
    tests/         end-to-end test on made-up data
