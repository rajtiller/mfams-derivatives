"""First figure: model vs market across the strike ladder for one event, at one time before expiry.

    python -m src.plot_sample_day                    # event with the most quoted strikes, 30 min out
    python -m src.plot_sample_day --event KXBTCD-... --minutes 60
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event")
    ap.add_argument("--minutes", type=float, default=30, help="time before expiry")
    args = ap.parse_args()

    df = pd.read_csv(C.CLEAN / "comparison.csv", parse_dates=["time", "close_time"])
    df = df[df["strike_type"].isin(["greater", "greater_or_equal"])]
    ev = args.event or df.groupby("event_ticker")["strike"].nunique().idxmax()
    d = df[df["event_ticker"] == ev]
    # The candle closest to the chosen time before expiry.
    t = d.iloc[(d["tau_min"] - args.minutes).abs().argsort()]["time"].iloc[0]
    s = d[d["time"] == t].sort_values("strike")
    spot = s["spot"].iloc[0]

    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.vlines(s["strike"], s["bid"], s["ask"], color="0.6", lw=3, label="Kalshi bid to ask")
    ax.plot(s["strike"], s["mid"], "o", ms=4, label="Kalshi mid")
    ax.plot(s["strike"], s["model"], "-", lw=2, label=f"Lognormal N(d2), vol {s['sigma'].iloc[0]:.0%}")
    ax.axvline(spot, ls=":", color="k", lw=1)
    ax.text(spot, 1.02, f" BTC ${spot:,.0f}", va="bottom", fontsize=9)
    ax.set_xlabel("Strike (USD)")
    ax.set_ylabel("Price of YES ($1 payout) = implied probability")
    ax.set_ylim(-0.02, 1.08)
    ax.set_title(f"{ev}: {s['tau_min'].iloc[0]:.0f} min before expiry ({t:%Y-%m-%d %H:%M} UTC)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    out = C.FIGURES / f"ladder_{ev}_{int(round(s['tau_min'].iloc[0]))}min.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
