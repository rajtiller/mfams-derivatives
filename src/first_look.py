"""First look at real data: one Kalshi hourly Bitcoin contract (noon EST, Dec 17, 2026).

Reads the small CSVs saved under data/raw/kalshi/webfetch/<EVENT>/ and data/raw/btc/webfetch/,
prices every strike-minute with the model, and writes:
  data/clean/first_look_<EVENT>.csv  one row per strike and minute
  data/clean/first_look_summary.json headline numbers
  figures/fl_*.png                   five figures
Run:  python3 src/first_look.py          (no network needed)

Labelled as a FIRST LOOK: one event, one hour, Coinbase as a stand-in for the CF Benchmarks index.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_KALSHI, RAW_BTC, CLEAN, FIGURES
from pricer import prob_above, taker_fee, norm_cdf, d2, SECONDS_PER_YEAR

EVENT = "KXBTCD-26DEC1712"
CLOSE_TS = 1797526800          # 17:00 UTC = 12:00 PM EST
SETTLE = 45698.03              # Kalshi's expiration_value for this event
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"


def load_kalshi() -> pd.DataFrame:
    rows = []
    for f in sorted((RAW_KALSHI / "webfetch" / EVENT).glob("T*.csv")):
        d = pd.read_csv(f)
        d["ticker"] = f"{EVENT}-{f.stem}"
        d["strike"] = float(f.stem[1:]) + 0.01   # T45599.99 means "above 45,599.99", i.e. >= 45,600
        rows.append(d)
    k = pd.concat(rows, ignore_index=True)
    k = k.rename(columns={"bid_close": "bid", "ask_close": "ask"})
    k["mid"] = (k.bid + k.ask) / 2
    return k


def load_btc():
    m = pd.read_csv(RAW_BTC / "webfetch" / "coinbase_1m_2026-12-17T1555_1700.csv").sort_values("time")
    m["end_ts"] = m.time + 60               # Coinbase labels a candle by its start; Kalshi by its end
    five = pd.read_csv(RAW_BTC / "webfetch" / "coinbase_5m_2026-12-16T16_17T16.csv").sort_values("time")
    r = np.log(five.close).diff().dropna()
    sigma_24h = float(r.std() * np.sqrt(365 * 24 * 12))
    sigma_6h = float(r.iloc[-72:].std() * np.sqrt(365 * 24 * 12))
    return m[["end_ts", "close"]].rename(columns={"close": "spot"}), sigma_24h, sigma_6h


def implied_vol(price, spot, strike, tau):
    """Volatility that makes the model match the market mid, by bisection. NaN if none fits."""
    lo, hi = 0.01, 5.0
    f = lambda s: float(prob_above(spot, strike, s, tau)) - price
    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        return np.nan
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.sign(f(mid)) == np.sign(flo):
            lo, flo = mid, f(mid)
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    CLEAN.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    k = load_kalshi()
    btc, sig24, sig6 = load_btc()
    df = k.merge(btc, left_on="end_period_ts", right_on="end_ts", how="inner")
    df = df[df.end_period_ts < CLOSE_TS].copy()                 # drop the settlement minute
    df["tau_min"] = (CLOSE_TS - df.end_period_ts) / 60
    tau = df.tau_min * 60 / SECONDS_PER_YEAR
    df["sigma"] = sig24
    df["model"] = prob_above(df.spot, df.strike, sig24, tau)
    df["model_6h"] = prob_above(df.spot, df.strike, sig6, tau)
    df["gap"] = df.mid - df.model
    df["dist_usd"] = df.strike - df.spot                       # > 0: strike above spot
    df["informative"] = (df.bid > 0) & (df.ask < 1) & (df.bid <= df.ask)
    df["edge_buy_yes"] = df.model - df.ask - taker_fee(df.ask)
    df["edge_sell_yes"] = df.bid - df.model - taker_fee(df.bid)
    df["iv"] = [implied_vol(p, s, K, t) if ok and 0.02 <= p <= 0.98 else np.nan
                for p, s, K, t, ok in zip(df.mid, df.spot, df.strike, tau, df.informative)]
    df["yes_won"] = (SETTLE > df.strike).astype(int)
    df.to_csv(CLEAN / f"first_look_{EVENT}.csv", index=False)

    inf = df[df.informative & df.mid.between(0.02, 0.98)]
    # Ladder check: a higher strike should never bid above a lower strike's ask.
    w = df.pivot_table(index="end_period_ts", columns="strike", values=["bid", "ask"])
    strikes = sorted(df.strike.unique())
    viol = sum(int((w["bid"][hi] > w["ask"][lo]).sum()) for lo, hi in zip(strikes, strikes[1:]))
    brier = lambda p: float(((p - df.yes_won) ** 2).mean())
    summary = {
        "event": EVENT, "settle": SETTLE, "strikes": len(strikes), "minutes": int(df.end_period_ts.nunique()),
        "sigma_24h": round(sig24, 3), "sigma_6h": round(sig6, 3),
        "median_iv": round(float(inf.iv.median()), 3),
        "median_abs_gap_informative": round(float(inf.gap.abs().median()), 4),
        "mean_gap_informative": round(float(inf.gap.mean()), 4),
        "share_buy_yes_edge_after_fee": round(float((df.edge_buy_yes > 0).mean()), 3),
        "share_sell_yes_edge_after_fee": round(float((df.edge_sell_yes > 0).mean()), 3),
        "ladder_violations": viol,
        "brier_market_mid": round(brier(df.mid), 4), "brier_model_24h": round(brier(df.model), 4),
        "spot_range": [float(btc.spot.min()), float(btc.spot.max())],
    }
    # Gap by distance from spot, in $100 buckets
    inf = inf.assign(dist_bucket=(inf.dist_usd / 100).round() * 100)
    by_dist = inf.groupby("dist_bucket").agg(gap=("gap", "mean"), n=("gap", "size"), iv=("iv", "median"))
    by_dist = by_dist[by_dist.n >= 5]
    tbins = [0, 5, 15, 30, 45, 60]
    inf = inf.assign(tau_bucket=pd.cut(inf.tau_min, tbins))
    by_tau = inf.groupby("tau_bucket", observed=True).agg(abs_gap=("gap", lambda g: g.abs().median()),
                                                          gap=("gap", "mean"), iv=("iv", "median"), n=("gap", "size"))
    summary["gap_by_distance"] = {str(int(i)): round(r.gap, 4) for i, r in by_dist.iterrows()}
    summary["iv_by_minutes_left"] = {str(i): round(r.iv, 3) for i, r in by_tau.iterrows()}
    summary["abs_gap_by_minutes_left"] = {str(i): round(r.abs_gap, 4) for i, r in by_tau.iterrows()}
    (CLEAN / "first_look_summary.json").write_text(json.dumps(summary, indent=2))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRAY, "axes.labelcolor": "#191919", "xtick.color": GRAY,
                         "ytick.color": GRAY, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    note = "First look: one contract (noon EST, Dec 17 2026). Spot = Coinbase BTC-USD, a stand-in for the CF Benchmarks index."

    # 1. Ladder at 30 minutes before close
    t30 = CLOSE_TS - 30 * 60
    snap = df[df.end_period_ts == t30].sort_values("strike")
    s0 = float(snap.spot.iloc[0])
    grid = np.linspace(snap.strike.min() - 150, snap.strike.max() + 150, 300)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(grid, prob_above(s0, grid, sig24, 30 * 60 / SECONDS_PER_YEAR), color=ORANGE, lw=2, label=f"Model (24h vol {sig24:.0%})")
    ax.scatter(snap.strike, snap.mid, color=BLUE, s=36, zorder=3, label="Kalshi mid (bid to ask is 1 cent)")
    ax.axvline(s0, color=GRAY, ls=":", lw=1); ax.text(s0, 1.02, f"spot {s0:,.0f}", ha="center", color=GRAY, fontsize=9)
    ax.set(xlabel="Strike (USD)", ylabel="Price of YES = probability BTC ends above strike", ylim=(-0.02, 1.08),
           title="Kalshi strike ladder vs model, 30 minutes before close")
    ax.legend(frameon=False, loc="lower left"); fig.text(0.01, 0.005, note, fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIGURES / f"fl_ladder_{EVENT}_30min.png", dpi=160); plt.close(fig)

    # 2. Implied (market) vs model probability, every informative strike-minute
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="Market = model")
    ax.scatter(inf.model, inf.mid, s=10, color=BLUE, alpha=0.5, label=f"{len(inf)} strike-minutes")
    ax.set(xlabel="Model probability", ylabel="Market probability (Kalshi mid)", xlim=(0, 1), ylim=(0, 1),
           title="Market vs model probability")
    ax.legend(frameon=False, loc="upper left"); fig.text(0.01, 0.005, "First look: one contract, Dec 17 2026.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIGURES / "fl_market_vs_model.png", dpi=160); plt.close(fig)

    # 3. Gap by distance from spot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(0, color=GRAY, lw=1)
    ax.bar(by_dist.index, by_dist.gap, width=70, color=BLUE)
    ax.set(xlabel="Strike minus spot (USD)", ylabel="Market minus model (dollars per $1 contract)",
           title="Where the market prices higher (+) or lower (−) than the model")
    fig.text(0.01, 0.005, note, fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIGURES / "fl_gap_by_distance.png", dpi=160); plt.close(fig)

    # 4. Implied vol by minutes left
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(inf.tau_min, inf.iv, s=10, color=BLUE, alpha=0.45, label="Implied vol, each strike-minute")
    ax.axhline(sig24, color=ORANGE, lw=2, label=f"Realized vol, prior 24h ({sig24:.0%})")
    ax.axhline(sig6, color=ORANGE, lw=1.2, ls="--", label=f"Realized vol, prior 6h ({sig6:.0%})")
    ax.set(xlabel="Minutes to expiry", ylabel="Annualized volatility", ylim=(0, min(3, inf.iv.quantile(0.98) * 1.2)),
           title="Volatility the market implies vs what Bitcoin actually did")
    ax.invert_xaxis(); ax.legend(frameon=False, loc="upper left"); fig.text(0.01, 0.005, note, fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIGURES / "fl_implied_vol_by_time.png", dpi=160); plt.close(fig)

    # 5. Smile: implied vol by distance from spot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(inf.dist_usd, inf.iv, s=10, color=BLUE, alpha=0.45)
    ax.plot(by_dist.index, by_dist.iv, color=BLUE, lw=2, label="Median per $100 bucket")
    ax.axhline(sig24, color=ORANGE, lw=2, label=f"Realized vol, prior 24h ({sig24:.0%})")
    ax.set(xlabel="Strike minus spot (USD)", ylabel="Implied volatility", ylim=(0, min(3, inf.iv.quantile(0.98) * 1.2)),
           title="Implied volatility rises away from spot (a 'smile')")
    ax.legend(frameon=False, loc="upper left"); fig.text(0.01, 0.005, note, fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIGURES / "fl_implied_vol_smile.png", dpi=160); plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(by_dist); print(by_tau)


if __name__ == "__main__":
    main()
