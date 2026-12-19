"""Price every Kalshi quote with the lognormal model and measure the gap.

    python -m src.compare [--vol rolling|ewma] [--window 24h]

Reads data/clean/*.csv, writes data/clean/comparison.csv and data/clean/ladder_violations.csv.

Time alignment: a Kalshi candle ending at time t is matched with the Bitcoin 1-minute candle
that also ends at t (it starts at t - 1 minute), and with the volatility known before t.
Time to expiry is close_time - t.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config as C
from .pricer import SECONDS_PER_YEAR, prob_above, prob_between, taker_fee
from .vol import ewma_vol, rolling_vol


def model_prob(row_type, floor_k, cap_k, spot, sigma, tau):
    above = row_type.isin(["greater", "greater_or_equal"])
    below = row_type.isin(["less", "less_or_equal"])
    between = row_type.eq("between")
    p = pd.Series(np.nan, index=row_type.index)
    p[above] = prob_above(spot[above], floor_k[above], sigma[above], tau[above])
    p[below] = 1 - prob_above(spot[below], cap_k[below], sigma[below], tau[below])
    p[between] = prob_between(spot[between], floor_k[between], cap_k[between], sigma[between], tau[between])
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", choices=["rolling", "ewma"], default="rolling")
    ap.add_argument("--window", default="24h", help="rolling window, e.g. 6h, 24h, 7D")
    ap.add_argument("--halflife", type=float, default=360, help="EWMA half-life in minutes")
    args = ap.parse_args()

    m = pd.read_csv(C.CLEAN / "kalshi_markets.csv", parse_dates=["close_time"])
    c = pd.read_csv(C.CLEAN / "kalshi_candles.csv", parse_dates=["time"])
    b = pd.read_csv(C.CLEAN / "btc_1m.csv", parse_dates=["time"]).set_index("time")

    sigma = rolling_vol(b["close"], args.window) if args.vol == "rolling" else ewma_vol(b["close"], args.halflife)
    btc = pd.DataFrame({"spot": b["close"], "sigma": sigma})
    btc.index = btc.index + pd.Timedelta(minutes=1)  # label each minute by its end
    df = c.merge(m[["ticker", "event_ticker", "strike_type", "floor_strike", "cap_strike", "close_time",
                    "is_weekend", "weekday_et", "result"]], on="ticker", how="left")
    df = df.join(btc, on="time")
    n0 = len(df)
    df = df.dropna(subset=["spot", "sigma"])
    df["tau_min"] = (df["close_time"] - df["time"]).dt.total_seconds() / 60
    df = df[df["tau_min"] > 0]
    tau = df["tau_min"] * 60 / SECONDS_PER_YEAR
    df["model"] = model_prob(df["strike_type"], df["floor_strike"], df["cap_strike"], df["spot"], df["sigma"], tau)
    df["gap"] = df["mid"] - df["model"]  # positive: market pays more for YES than the model
    df["strike"] = df["floor_strike"].fillna(df["cap_strike"])
    df["moneyness_usd"] = df["strike"] - df["spot"]
    # Would a taker beat the model after the spread and the fee?
    df["edge_buy_yes"] = df["model"] - df["ask"] - taker_fee(df["ask"])
    df["edge_sell_yes"] = df["bid"] - df["model"] - taker_fee(df["bid"])
    df.to_csv(C.CLEAN / "comparison.csv", index=False)
    print(f"comparison rows: {len(df)} (dropped {n0 - len(df)} without Bitcoin price, vol or with tau <= 0)")

    # No-arbitrage on the ladder: for 'above' strikes, YES must get cheaper as the strike rises.
    up = df[df["strike_type"].isin(["greater", "greater_or_equal"])].sort_values(["event_ticker", "time", "strike"])
    up["next_bid"] = up.groupby(["event_ticker", "time"])["bid"].shift(-1)
    up["next_strike"] = up.groupby(["event_ticker", "time"])["strike"].shift(-1)
    v = up[up["next_bid"] > up["ask"]]  # higher strike bid above lower strike ask: tradeable
    v[["event_ticker", "time", "strike", "ask", "next_strike", "next_bid"]].to_csv(
        C.CLEAN / "ladder_violations.csv", index=False)
    print(f"tradeable ladder violations: {len(v)}")


if __name__ == "__main__":
    main()
