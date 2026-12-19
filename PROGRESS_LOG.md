# Progress log

Baz suggested keeping a log of what was tried; it helps with the final presentation.

## Thu Dec 17
- Picked the question: Kalshi Bitcoin strike ladders vs a lognormal N(d2) model fit only to Bitcoin's own volatility.
- Read Kalshi's KXBTCD contract terms, market page and fee schedule; wrote the contract section.
- Set up the repo: fetch scripts (Kalshi, Coinbase, Binance), cleaning, pricer, volatility, comparison, first plot, notebook.
- Tested the whole pipeline on made-up data: the pricer matches a hand calculation, and a fake market priced by the model shows a median gap of about 0.1 cents.
- Real data not downloaded yet: run `bash run_all.sh` on a computer with normal internet access.
- Afternoon: the shell can't reach the data hosts, but the public Kalshi and Coinbase pages could be read one by one, so I saved one real contract (noon EST Dec 17, 9 strikes, 1-minute bid and ask) and the matching Bitcoin prices under `data/raw/*/webfetch/`. Two strikes' volume totals match Kalshi's own figures exactly, which checks the copy.
- Wrote `src/first_look.py`: prices every strike-minute, implied volatility, ladder check, fee-adjusted edge, Brier score, five figures. First findings are in README section 6.
- Main surprise: the market prices a narrower move than recent Bitcoin volatility (59% implied vs 69% realized), with a smile across strikes.
- Evening: widened the sample to 24 hourly contracts (10 AM to 1 PM EST expiries, Dec 12 to 17, weekend included), six strikes each, read from Kalshi's public candlestick pages three strikes at a time, plus Coinbase 1-minute and 15-minute prices. Copy problems are logged in `data/clean/ws_data_log.txt`; the bad groups were re-read or left out.
- Wrote `src/wide_sample.py`: tests the previous hour's implied vol against realized vol as a forecast, the vol gap and smile across contracts, near expiry and on weekends, and after-fee edge with vol chosen before the open. Six figures (`figures/ws_*.png`); results in README section 6.1.
- Main finding: the market prices the time of day. Implied vol is about 94% for the 9 to 10 AM contract on weekdays, far above the prior day's 65%, and Bitcoin then moved at about 110%. Midday implied vol is near or below realized. The first look's "market is calmer than realized" was that hour's, not a rule.
- No after-fee edge survives with vol chosen in advance; the market is at least as good a forecast as any version of the model.

## Fri Dec 18 (early)
- Collected every hourly contract for Sun Dec 13 and Wed Dec 16 (40 new contracts, three strikes each) and Coinbase 1-minute prices for both whole days. The 4 to 5 PM contracts used $250 strikes, so those were re-read with the right tickers; one Wednesday strike was re-read after its first copy repeated another strike's prices.
- Checked the ask on three overnight strikes: one cent above the bid in every minute. A second read of the same bids matched 89% of the time, the rest one cent apart.
- Wrote `src/full_day.py` (README 6.2, figures `figures/fd_*.png`).
- Main finding: on the Wednesday the market priced 9 to 11 AM as the two most volatile hours of the day (90% against 48% for the rest); on the Sunday there was no morning premium and the evening was busiest. Hour by hour implied vol tracks realized vol (rank correlation 0.87).
- Caution: whether Bitcoin really moved most at the Wednesday open depends on using 1-minute or 5-minute returns, and implied looks below realized mostly because 1-minute returns are noisy.

## Sat Dec 19
- Cleanup for submission: short answer at the top of the README, filled the two to-do notes, rewrote the data and method sections to describe the saved copies the results actually use, and rewrote the run steps.
- The full-day edge test now uses the same trading rule as the six-day sample (still no edge after fees).
- Rebuilt the notebook to load the saved results; every cell runs.
