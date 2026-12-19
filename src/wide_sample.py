"""Wider sample: 24 hourly Kalshi Bitcoin contracts (10 AM to 1 PM EST, Dec 12 to 17, 2026).

Asks four questions of the data:
  1. Does the market's own implied volatility from the previous hour predict settlement
     better than realized volatility?
  2. Does the gap between implied and realized volatility, and the smile, hold across
     contracts, near expiry and on the weekend?
  3. Does any after-fee edge survive when the model's volatility is chosen out of sample
     (only from information available before the contract opened)?
  4. How reliable are these answers, given the sample?

Inputs (all saved copies of public pages, no network needed):
  data/raw/kalshi/webfetch/plan.json          contract list: open time, spot at open, strikes
  data/raw/kalshi/webfetch/bids/dec12.txt     Dec 12 yes-bid closes, cents (line per series)
  data/raw/kalshi/webfetch/bids/dec13.txt     Dec 13 yes-bid closes, cents
  data/raw/kalshi/webfetch/bids/raw/*.txt     Dec 13 to 17, 10 values per line
  data/raw/kalshi/webfetch/KXBTCD-26DEC1712/  the first-look contract (full bid and ask)
  data/raw/btc/webfetch/1m/dNN.txt            Coinbase 1-minute closes, 13:55 to 18:00 UTC
  data/raw/btc/webfetch/15m/closes.txt        Coinbase 15-minute closes, Dec 11 14:00 to Dec 17 18:00 UTC
Outputs:
  data/clean/ws_strike_minutes.csv   one row per contract, strike and minute
  data/clean/ws_contracts.csv        one row per contract
  data/clean/ws_summary.json         headline numbers
  data/clean/ws_data_log.txt         every repair or exclusion, with the reason
  figures/ws_*.png                   five figures
Run:  python3 -m src.wide_sample
"""
from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_KALSHI, RAW_BTC, CLEAN, FIGURES
from pricer import prob_above, taker_fee, SECONDS_PER_YEAR

WF = RAW_KALSHI / "webfetch"
BLUE, ORANGE, GRAY, GREEN = "#257de0", "#f47230", "#666666", "#2e9e5b"
WEEKEND_DAYS = {"12", "13"}          # Dec 12 2026 is a Saturday, Dec 13 a Sunday
EXCLUDED_GROUPS = {"KXBTCD-26DEC1613_B": "two reads of this page disagree on two strikes"}
LADDER_TOL = 0.02                    # a higher strike bidding 2+ cents above a lower one = bad copy
HALF_SPREAD = 0.005                  # assume ask = bid + 1 cent (checked on the Dec 17 noon contract)
LOG: list[str] = []


# ---------------------------------------------------------------- loading
def strike_of(ticker: str) -> float:
    return float(ticker.rsplit("-T", 1)[1]) + 0.01


def parse_line_file(path: Path) -> dict[str, tuple[int, list[int]]]:
    """'TICKER FIRST_TS' line, then one line of values (dec12.txt, dec13.txt)."""
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    out = {}
    for head, vals in zip(lines[0::2], lines[1::2]):
        t, first = head.split()
        out[t] = (int(first), [int(v) for v in vals.split()])
    return out


def parse_block_file(path: Path) -> dict[str, tuple[int, list[int]]]:
    """'TICKER COUNT=n FIRST=ts' line, then rows of 10 values, then END."""
    out, cur = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line == "END":
            continue
        m = re.match(r"(?:MARKET\s+)?(\S*T\d+\.99)\s+COUNT=\d+\s+FIRST=(\d+)", line)
        if m:
            t = m.group(1)
            if not t.startswith("KXBTCD"):          # one copy dropped the event prefix
                t = f"{path.stem.split('_')[0]}-{t}"
            cur = t; out[t] = (int(m.group(2)), [])
            continue
        line = re.sub(r"^\[\d+-\d+\]:\s*", "", line)
        out[cur][1].extend(int(v) for v in line.split())
    return out


def load_bids(plan: dict) -> pd.DataFrame:
    series: dict[str, tuple[int, list[int]]] = {}
    for f in ("dec12.txt", "dec13.txt"):
        series.update(parse_line_file(WF / "bids" / f))
    for f in sorted((WF / "bids" / "raw").glob("*.txt")):
        if f.stem.endswith((".first", ".second")):
            continue
        if f.stem in EXCLUDED_GROUPS:
            LOG.append(f"excluded {f.name}: {EXCLUDED_GROUPS[f.stem]}")
            continue
        series.update(parse_block_file(f))
    # The first-look contract has full bid and ask CSVs.
    ev = "KXBTCD-26DEC1712"
    spread_ok = []
    for f in sorted((WF / ev).glob("T*.csv")):
        d = pd.read_csv(f).sort_values("end_period_ts")
        series[f"{ev}-{f.stem}"] = (int(d.end_period_ts.iloc[0]), list((d.bid_close * 100).round().astype(int)))
        spread_ok.append(((d.ask_close - d.bid_close).round(4) <= 0.01))
    spread_share = float(pd.concat(spread_ok).mean())
    rows = []
    for t, (first, vals) in series.items():
        ev = t.rsplit("-T", 1)[0]
        if ev not in plan:
            continue
        o = plan[ev]["open"]
        if len(vals) != 60 or first != o + 60:
            LOG.append(f"dropped {t}: {len(vals)} values, first={first} (need 60 from {o + 60})")
            continue
        for i, v in enumerate(vals):
            rows.append((ev, t, strike_of(t), o + 60 * (i + 1), v / 100))
    df = pd.DataFrame(rows, columns=["event", "ticker", "strike", "end_ts", "bid"])
    return df, spread_share


def load_btc_1m() -> pd.DataFrame:
    parts = []
    for f in sorted((RAW_BTC / "webfetch" / "1m").glob("d*.txt")):
        first, vals = f.read_text().split("\n", 1)
        v = np.array([float(x) for x in vals.split()])
        start = int(first) + 60 * np.arange(len(v))
        # Copy check: a one-minute jump of more than 1.5% that reverses the next minute is a typo.
        for i in range(1, len(v) - 1):
            a, b = np.log(v[i] / v[i - 1]), np.log(v[i + 1] / v[i])
            if abs(a) > 0.015 and abs(b) > 0.015 and np.sign(a) != np.sign(b):
                fixed = (v[i - 1] + v[i + 1]) / 2
                LOG.append(f"{f.name}: minute starting {start[i]} read {v[i]:.2f}, replaced by neighbor average {fixed:.2f}")
                v[i] = fixed
        parts.append(pd.DataFrame({"end_ts": start + 60, "spot": v}))  # Coinbase labels by start
    return pd.concat(parts, ignore_index=True).drop_duplicates("end_ts")


def load_btc_15m() -> pd.Series:
    first, vals = (RAW_BTC / "webfetch" / "15m" / "closes.txt").read_text().split("\n", 1)
    v = np.array([float(x) for x in vals.split()])
    start = int(first) + 900 * np.arange(len(v))
    return pd.Series(v, index=start + 900)        # indexed by candle end


def realized_vol(c15: pd.Series, until_ts: int, hours: int) -> float:
    w = c15[(c15.index <= until_ts) & (c15.index > until_ts - hours * 3600)]
    r = np.log(w).diff().dropna()
    return float(r.std() * np.sqrt(365 * 24 * 4))


def implied_vol(price, spot, strike, tau):
    lo, hi = 0.01, 5.0
    f = lambda s: float(prob_above(spot, strike, s, tau)) - price
    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        return np.nan
    for _ in range(50):
        mid = (lo + hi) / 2
        fm = f(mid)
        if np.sign(fm) == np.sign(flo):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- scoring helpers
def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def boot_ci(per_contract: np.ndarray, n=4000, seed=7):
    """95% interval for the mean of per-contract numbers, resampling whole contracts."""
    rng = np.random.default_rng(seed)
    x = np.asarray(per_contract, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return [np.nan, np.nan]
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


# ---------------------------------------------------------------- main
def main():
    CLEAN.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    plan = json.loads((WF / "plan.json").read_text())
    k, spread_share = load_bids(plan)
    btc = load_btc_1m()
    c15 = load_btc_15m()

    # Ladder check per contract-minute: drop minutes where a higher strike bids 2+ cents above a lower one.
    bad = set()
    for (ev, ts), g in k.groupby(["event", "end_ts"]):
        b = g.sort_values("strike").bid.values
        if np.any(np.diff(b) > LADDER_TOL):
            bad.add((ev, ts))
    n_before = k.groupby(["event", "end_ts"]).ngroups
    LOG.append(f"ladder check: dropped {len(bad)} of {n_before} contract-minutes where a higher strike bid 2+ cents above a lower one")
    k = k[[(e, t) not in bad for e, t in zip(k.event, k.end_ts)]].copy()

    k["close_ts"] = k.event.map(lambda e: plan[e]["open"] + 3600)
    k["day"] = k.event.str[-4:-2]
    k["hour_est"] = k.event.str[-2:].astype(int)
    k["weekend"] = k.day.isin(WEEKEND_DAYS)

    # Outcome: the last candle's bid (at the close) says how Kalshi settled; Coinbase at the close is a check.
    last = k[k.end_ts == k.close_ts].set_index("ticker").bid
    k = k[k.end_ts < k.close_ts].copy()
    k["yes_won"] = k.ticker.map(lambda t: int(last.get(t, np.nan) >= 0.5) if t in last.index else np.nan)
    spot_at = btc.set_index("end_ts").spot
    chk = []
    for t, b in last.items():
        ev = t.rsplit("-T", 1)[0]; c = plan[ev]["open"] + 3600
        s = spot_at.get(c, np.nan)
        chk.append((t, int(b >= 0.5), int(s >= strike_of(t)), abs(s - strike_of(t))))
    chk = pd.DataFrame(chk, columns=["ticker", "kalshi", "coinbase", "dist"])
    agree = float((chk.kalshi == chk.coinbase).mean())
    for _, r in chk[chk.kalshi != chk.coinbase].iterrows():
        LOG.append(f"outcome check: {r.ticker} Kalshi says {'YES' if r.kalshi else 'NO'}, Coinbase at close is ${r.dist:.0f} from strike the other way (kept Kalshi)")
    k = k.dropna(subset=["yes_won"])

    k = k.merge(btc, on="end_ts", how="inner")
    k["tau_min"] = (k.close_ts - k.end_ts) / 60
    k["tau"] = k.tau_min * 60 / SECONDS_PER_YEAR
    k["mid"] = k.bid + HALF_SPREAD
    k["ask"] = k.bid + 2 * HALF_SPREAD
    k["dist_usd"] = k.strike - k.spot
    k["informative"] = (k.bid > 0) & (k.bid < 0.99) & k.mid.between(0.02, 0.98)
    k["iv"] = [implied_vol(p, s, K, t) if ok else np.nan
               for p, s, K, t, ok in zip(k.mid, k.spot, k.strike, k.tau, k.informative)]

    # Per-contract volatility choices, all known before the contract opens.
    con = []
    for ev in sorted(k.event.unique()):
        o = plan[ev]["open"]
        g = k[k.event == ev]
        con.append(dict(event=ev, day=ev[-4:-2], hour_est=int(ev[-2:]), weekend=ev[-4:-2] in WEEKEND_DAYS,
                        open_ts=o, strikes=g.strike.nunique(), minutes=g.end_ts.nunique(),
                        rv24=realized_vol(c15, o, 24), rv6=realized_vol(c15, o, 6),
                        iv_median=float(g.iv.median()), iv_n=int(g.iv.notna().sum()),
                        realized_in_hour=float(np.log(btc[(btc.end_ts > o) & (btc.end_ts <= o + 3600)].spot).diff().std()
                                               * np.sqrt(365 * 24 * 60)),
                        move_usd=float(spot_at.get(o + 3600, np.nan) - spot_at.get(o, np.nan))))
    con = pd.DataFrame(con).set_index("event")
    # Previous hour's median implied vol, same day (the 10 AM contract has none in the sample).
    con["iv_prev"] = np.nan
    for ev in con.index:
        prev = ev[:-2] + f"{int(ev[-2:]) - 1:02d}"
        if prev in con.index:
            con.loc[ev, "iv_prev"] = con.loc[prev, "iv_median"]
    # Same hour the day before (Dec 13 onward): catches the time-of-day pattern the previous hour misses.
    con["iv_yday"] = np.nan
    for ev in con.index:
        yday = ev[:-4] + f"{int(ev[-4:-2]) - 1:02d}" + ev[-2:]
        if yday in con.index:
            con.loc[ev, "iv_yday"] = con.loc[yday, "iv_median"]
    con["iv_over_rv24"] = con.iv_median / con.rv24

    for name in ("rv24", "rv6", "iv_prev", "iv_yday"):
        sig = k.event.map(con[name])
        k[f"model_{name}"] = np.where(sig.notna(), prob_above(k.spot, k.strike, sig.fillna(0.5), k.tau), np.nan)
    k["iv_ratio"] = k.iv / k.event.map(con.iv_median)
    k.to_csv(CLEAN / "ws_strike_minutes.csv", index=False)
    con.to_csv(CLEAN / "ws_contracts.csv")

    # ---------------- Q1: forecasting settlement
    common = k[k.event.map(con.iv_prev).notna()]          # contracts with a previous hour
    snap = common[common.tau_min.isin([30])]
    def scores(d):
        return {name: {"brier": round(brier(d[col], d.yes_won), 4), "logloss": round(logloss(d[col], d.yes_won), 4)}
                for name, col in [("market", "mid"), ("model_rv24", "model_rv24"),
                                  ("model_rv6", "model_rv6"), ("model_iv_prev", "model_iv_prev")]}
    q1 = {"contracts": int(common.event.nunique()), "strike_minutes": len(common),
          "all_minutes": scores(common), "at_30_min_left": scores(snap), "at_30_min_left_n": len(snap)}
    per = common.groupby("event").apply(lambda g: pd.Series({
        "d_ivprev_vs_rv24": brier(g.model_iv_prev, g.yes_won) - brier(g.model_rv24, g.yes_won),
        "d_market_vs_ivprev": brier(g.mid, g.yes_won) - brier(g.model_iv_prev, g.yes_won)}), include_groups=False)
    q1["brier_ivprev_minus_rv24_mean"] = round(float(per.d_ivprev_vs_rv24.mean()), 4)
    q1["brier_ivprev_minus_rv24_ci95"] = [round(x, 4) for x in boot_ci(per.d_ivprev_vs_rv24.values)]
    q1["contracts_where_ivprev_beats_rv24"] = int((per.d_ivprev_vs_rv24 < 0).sum())
    q1["brier_market_minus_ivprev_mean"] = round(float(per.d_market_vs_ivprev.mean()), 4)
    q1["brier_market_minus_ivprev_ci95"] = [round(x, 4) for x in boot_ci(per.d_market_vs_ivprev.values)]
    # How well does each choice predict the volatility Bitcoin actually showed in the hour?
    c2 = con.dropna(subset=["iv_prev"])
    q1["vol_forecast_abs_error"] = {n: round(float((c2[n] - c2.realized_in_hour).abs().median()), 3)
                                    for n in ("rv24", "rv6", "iv_prev")}
    # Same hour yesterday, scored on the contracts where it exists, against 24h realized on the same set.
    yd = k[k.event.map(con.iv_yday).notna()]
    pery = yd.groupby("event").apply(lambda g: brier(g.model_iv_yday, g.yes_won) - brier(g.model_rv24, g.yes_won),
                                     include_groups=False)
    c3 = con.dropna(subset=["iv_yday"])
    q1["same_hour_yesterday"] = {
        "contracts": int(yd.event.nunique()), "strike_minutes": len(yd),
        "brier": {"market": round(brier(yd.mid, yd.yes_won), 4), "model_rv24": round(brier(yd.model_rv24, yd.yes_won), 4),
                  "model_iv_yday": round(brier(yd.model_iv_yday, yd.yes_won), 4)},
        "brier_iv_yday_minus_rv24_mean": round(float(pery.mean()), 4),
        "brier_iv_yday_minus_rv24_ci95": [round(x, 4) for x in boot_ci(pery.values)],
        "contracts_where_iv_yday_beats_rv24": f"{int((pery < 0).sum())} of {pery.size}",
        "vol_forecast_abs_error": {n: round(float((c3[n] - c3.realized_in_hour).abs().median()), 3)
                                   for n in ("rv24", "iv_yday")}}
    wkd = con[~con.weekend]
    q1["weekday_by_hour_est"] = {str(h): {"iv_median": round(float(g.iv_median.median()), 3),
                                          "realized_in_hour": round(float(g.realized_in_hour.median()), 3),
                                          "rv24": round(float(g.rv24.median()), 3)}
                                 for h, g in wkd.groupby("hour_est")}
    q1["iv_median_corr_with_realized_in_hour"] = round(float(con[["iv_median", "realized_in_hour"]].corr().iloc[0, 1]), 3)

    # ---------------- Q2: gap and smile across contracts
    inf = k[k.informative & k.iv.notna()]
    q2 = {"contracts": int(con.shape[0]),
          "median_iv_over_rv24": round(float(con.iv_over_rv24.median()), 3),
          "contracts_with_iv_below_rv24": int((con.iv_median < con.rv24).sum()),
          "median_iv_weekend": round(float(con[con.weekend].iv_median.median()), 3),
          "median_iv_weekday": round(float(con[~con.weekend].iv_median.median()), 3),
          "median_rv24_weekend": round(float(con[con.weekend].rv24.median()), 3),
          "median_rv24_weekday": round(float(con[~con.weekend].rv24.median()), 3),
          "median_iv_over_rv24_weekend": round(float(con[con.weekend].iv_over_rv24.median()), 3),
          "median_iv_over_rv24_weekday": round(float(con[~con.weekend].iv_over_rv24.median()), 3)}
    tb = [0, 5, 15, 30, 45, 60]
    inf = inf.assign(tau_bucket=pd.cut(inf.tau_min, tb), dist_bucket=(inf.dist_usd.abs() / 100).round() * 100)
    by_tau = inf.groupby(["weekend", "tau_bucket"], observed=True).iv_ratio.median().unstack(0)
    by_dist = inf.groupby("dist_bucket").agg(ratio=("iv_ratio", "median"), n=("iv_ratio", "size"),
                                             contracts=("event", "nunique"))
    by_dist = by_dist[(by_dist.n >= 30) & (by_dist.contracts >= 5)]
    q2["iv_ratio_by_minutes_left"] = {"weekday": {str(i): round(v, 3) for i, v in by_tau[False].items()},
                                      "weekend": {str(i): round(v, 3) for i, v in by_tau[True].items()}}
    q2["iv_ratio_by_distance_usd"] = {str(int(i)): round(r.ratio, 3) for i, r in by_dist.iterrows()}
    # Smile in each contract: slope of iv_ratio on |distance|, per $100.
    slopes = []
    for ev, g in inf.groupby("event"):
        if g.dist_usd.abs().nunique() > 5 and len(g) > 20:
            slopes.append(np.polyfit(g.dist_usd.abs() / 100, g.iv_ratio, 1)[0])
    mid_only = inf[inf.mid.between(0.10, 0.90)]
    bd2 = mid_only.groupby("dist_bucket").agg(ratio=("iv_ratio", "median"), n=("iv_ratio", "size"))
    q2["iv_ratio_by_distance_usd_prices_10_to_90c"] = {str(int(i)): round(r.ratio, 3) for i, r in bd2[bd2.n >= 30].iterrows()}
    q2["smile_slope_per_100usd_median"] = round(float(np.median(slopes)), 3)
    q2["contracts_with_upward_smile"] = f"{int(np.sum(np.array(slopes) > 0))} of {len(slopes)}"

    # ---------------- Q3: after-fee edge with out-of-sample volatility
    def trade(d, col, thresh=0.0):
        p = d[col]
        buy = (p - d.ask - taker_fee(d.ask)) > thresh                  # buy YES at the ask
        sell = (d.bid - p - taker_fee(d.bid)) > thresh                 # sell YES at the bid (buy NO)
        pnl = np.where(buy, d.yes_won - d.ask - taker_fee(d.ask), 0.0) + \
              np.where(sell, d.bid - d.yes_won - taker_fee(d.bid), 0.0)
        return pd.DataFrame({"event": d.event, "trade": buy | sell, "pnl": pnl})
    q3 = {}
    tradable = common[common.informative]
    tradable_y = yd[yd.informative]
    for col in ("model_rv24", "model_rv6", "model_iv_prev", "model_iv_yday"):
        base = tradable_y if col == "model_iv_yday" else tradable
        for label, d, th in [("every_minute", base, 0.0), ("every_minute_edge_over_3c", base, 0.03),
                             ("once_at_30_min_left", base[base.tau_min == 30], 0.0)]:
            t = trade(d, col, th)
            per_c = t.groupby("event").pnl.sum()
            nt = int(t.trade.sum())
            q3[f"{col}|{label}"] = {"trades": nt, "total_pnl_usd_per_contract_traded": round(float(t.pnl.sum()), 2),
                                    "pnl_per_trade_cents": round(100 * float(t.pnl.sum()) / max(nt, 1), 2),
                                    "contracts_positive": f"{int((per_c > 0).sum())} of {per_c.size}",
                                    "per_contract_mean_ci95": [round(x, 2) for x in boot_ci(per_c.values)]}

    pnl_tab = pd.DataFrame({c: trade(tradable_y if c == "model_iv_yday" else tradable, c).groupby("event").pnl.sum()
                            for c in ("model_rv24", "model_iv_prev", "model_iv_yday")})
    pnl_tab.round(2).to_csv(CLEAN / "ws_edge_by_contract.csv")
    summary = {"contracts_in_sample": int(con.shape[0]), "weekend_contracts": int(con.weekend.sum()),
               "strike_series": int(k.ticker.nunique()), "strike_minutes": len(k),
               "informative_strike_minutes": int(k.informative.sum()),
               "days": sorted(con.day.unique().tolist()),
               "ask_assumption_check_share_spread_1c_dec17_noon": round(spread_share, 3),
               "outcome_agreement_kalshi_vs_coinbase": round(agree, 3),
               "q1_forecasting": q1, "q2_gap_and_smile": q2, "q3_edge": q3}
    (CLEAN / "ws_summary.json").write_text(json.dumps(summary, indent=2))
    (CLEAN / "ws_data_log.txt").write_text("\n".join(LOG) + "\n")

    # ---------------- figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRAY, "axes.labelcolor": "#191919", "xtick.color": GRAY,
                         "ytick.color": GRAY, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    note = (f"{con.shape[0]} hourly KXBTCD contracts expiring 10 AM to 1 PM EST, Dec 12 to 17 2026.\n"
            "Spot = Coinbase BTC-USD, a stand-in for the CF Benchmarks index.")

    def finish(fig, name):
        fig.text(0.01, 0.005, note, fontsize=7, color=GRAY)
        fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIGURES / name, dpi=160); plt.close(fig)

    # 1. Implied vs realized, per contract
    fig, ax = plt.subplots(figsize=(5.8, 5))
    lim = [0, max(con.rv24.max(), con.iv_median.max()) * 1.1]
    ax.plot(lim, lim, color=GRAY, ls="--", lw=1, label="Implied = realized")
    for wk, c, lab in [(False, BLUE, "Weekday"), (True, ORANGE, "Weekend")]:
        d = con[con.weekend == wk]
        ax.scatter(d.rv24, d.iv_median, s=40, color=c, label=f"{lab} ({len(d)} contracts)")
    ax.set(xlim=lim, ylim=lim, xlabel="Realized vol, 24 hours before open", ylabel="Median implied vol in the hour",
           title="Implied vs realized volatility, each contract")
    ax.legend(frameon=False, loc="upper left"); finish(fig, "ws_iv_vs_realized.png")

    # 1b. Weekday time-of-day pattern
    fig, ax = plt.subplots(figsize=(7, 4))
    hrs = sorted(wkd.hour_est.unique()); x = np.arange(len(hrs)); w = 0.26
    g = wkd.groupby("hour_est")
    ax.bar(x - w, g.rv24.median(), w, color=ORANGE, label="Realized vol, 24h before open")
    ax.bar(x, g.iv_median.median(), w, color=BLUE, label="Market's implied vol in the hour")
    ax.bar(x + w, g.realized_in_hour.median(), w, color=GRAY, label="Realized vol in the hour")
    ax.set_xticks(x, [f"{h - 1}–{h} AM" if h < 12 else (f"11 AM–12 PM" if h == 12 else f"12–1 PM") for h in hrs])
    ax.set(ylabel="Annualized volatility (median of 4 weekdays)", xlabel="Contract hour, EST",
           title="Weekday volatility by hour: the market prices the 9:30 open")
    ax.legend(frameon=False); finish(fig, "ws_vol_by_hour.png")

    # 2. Implied vol (relative to the contract's median) by minutes left
    fig, ax = plt.subplots(figsize=(7, 4))
    x = [str(i) for i in by_tau.index]
    ax.plot(x, by_tau[False], marker="o", color=BLUE, lw=2, label="Weekday")
    ax.plot(x, by_tau[True], marker="o", color=ORANGE, lw=2, label="Weekend")
    ax.axhline(1, color=GRAY, lw=1)
    ax.set(xlabel="Minutes to expiry (bucket)", ylabel="Implied vol ÷ contract median",
           title="Implied volatility through the hour, pooled across contracts")
    ax.invert_xaxis(); ax.legend(frameon=False); finish(fig, "ws_iv_by_minutes_left.png")

    # 3. Smile
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(inf.dist_usd.abs(), inf.iv_ratio, s=5, color=BLUE, alpha=0.15)
    ax.plot(by_dist.index, by_dist.ratio, color=BLUE, lw=2.2, marker="o", label="Median per $100 bucket")
    ax.axhline(1, color=GRAY, lw=1)
    ax.set(xlabel="Distance of strike from spot (USD)", ylabel="Implied vol ÷ contract median",
           ylim=(0, min(3, inf.iv_ratio.quantile(0.98) * 1.1)), title="The smile across all contracts")
    ax.legend(frameon=False, loc="upper left"); finish(fig, "ws_smile.png")

    # 4. Forecast scores
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["market", "model_rv24", "model_rv6", "model_iv_prev"]
    labels = ["Market price", "Model, 24h realized vol", "Model, 6h realized vol", "Model, previous hour's implied vol"]
    vals = [q1["all_minutes"][n]["brier"] for n in names]
    ax.barh(labels, vals, color=[GRAY, ORANGE, ORANGE, BLUE])
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.4f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Brier score (lower is better)",
           title=f"Who predicts settlement best? {q1['contracts']} contracts, {q1['strike_minutes']:,} strike-minutes")
    finish(fig, "ws_forecast_scores.png")

    # 5. Edge: cumulative P&L, trading every minute where edge after fee > 0
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, c, lab in [("model_rv24", ORANGE, "24h realized vol"), ("model_rv6", GREEN, "6h realized vol"),
                        ("model_iv_prev", BLUE, "Previous hour's implied vol"),
                        ("model_iv_yday", GRAY, "Same hour yesterday's implied vol*")]:
        t = trade(tradable_y if col == "model_iv_yday" else tradable, col)
        cum = t.groupby("event").pnl.sum().sort_index().cumsum()
        ax.plot(range(1, len(cum) + 1), cum.values, marker="o", ms=3, color=c, lw=2, label=lab)
    ax.axhline(0, color=GRAY, lw=1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set(xlabel="Contract, in time order", ylabel="Cumulative P&L (USD, 1 contract per signal)",
           title="Trading the model's edge after fees, volatility chosen before the open")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.text(0.99, 0.02, "*20 contracts from Dec 13; its last jump is one contract (Dec 17, 9 to 10 AM)",
            transform=ax.transAxes, ha="right", fontsize=7, color=GRAY)
    finish(fig, "ws_edge_pnl.png")

    print(json.dumps(summary, indent=2))
    print("\n".join(LOG))
    print(con.round(3).to_string())


if __name__ == "__main__":
    main()
