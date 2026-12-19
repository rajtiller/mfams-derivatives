"""Turn the raw downloads into tidy CSVs in data/clean/, and log everything that was dropped.

    python -m src.clean

Writes:
    kalshi_markets.csv   one row per contract (strike): type, strike, times, settled value, result
    kalshi_candles.csv   one row per contract per candle: bid, ask, mid, spread, last trade, volume
    btc_1m.csv           Bitcoin 1-minute closes (UTC, minute start) from Coinbase or Binance
    proxy_check.csv      Kalshi's settled value vs the same 60-second average from our Bitcoin data
    cleaning_log.json    counts of rows read, kept and dropped, with reasons, and date ranges
    contract_rules_sample.txt   Kalshi's own rules text for one contract, for the README
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ET = "America/New_York"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load_markets() -> pd.DataFrame:
    rows = []
    rules_sample = None
    for f in sorted((C.RAW_KALSHI / "markets").glob("*.json")):
        for m in json.loads(f.read_text()):
            rows.append({
                "ticker": m["ticker"],
                "event_ticker": m["event_ticker"],
                "strike_type": m.get("strike_type"),
                "floor_strike": _f(m.get("floor_strike")),
                "cap_strike": _f(m.get("cap_strike")),
                "open_time": m.get("open_time"),
                "close_time": m.get("close_time"),
                "expected_expiration_time": m.get("expected_expiration_time"),
                "expiration_value": _f(m.get("expiration_value")),
                "result": m.get("result"),
                "status": m.get("status"),
                "volume": _f(m.get("volume_fp")),
                "source": m.get("_source"),
            })
            if rules_sample is None and m.get("rules_primary"):
                rules_sample = (f"{m['ticker']}\n\nPRIMARY:\n{m.get('rules_primary','')}\n\n"
                                f"SECONDARY:\n{m.get('rules_secondary','')}\n")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ["open_time", "close_time", "expected_expiration_time"]:
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    et = df["close_time"].dt.tz_convert(ET)
    df["close_et"] = et.dt.strftime("%Y-%m-%d %H:%M")
    df["weekday_et"] = et.dt.day_name()
    df["is_weekend"] = et.dt.dayofweek >= 5
    if rules_sample:
        (C.CLEAN / "contract_rules_sample.txt").write_text(rules_sample)
    return df


def load_candles(log: dict) -> pd.DataFrame:
    rows, n_read = [], 0
    for f in sorted((C.RAW_KALSHI / "candles").glob("*/*.json")):
        d = json.loads(f.read_text())
        for c in d.get("candlesticks", []):
            n_read += 1
            bid, ask = c.get("yes_bid") or {}, c.get("yes_ask") or {}
            price = c.get("price") or {}
            rows.append({
                "ticker": d.get("ticker", f.stem),
                "end_ts": c["end_period_ts"],
                "bid": _f(bid.get("close_dollars")),
                "ask": _f(ask.get("close_dollars")),
                "last": _f(price.get("close_dollars")),
                "volume": _f(c.get("volume_fp")),
                "open_interest": _f(c.get("open_interest_fp")),
            })
    df = pd.DataFrame(rows)
    log["candles_read"] = n_read
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["end_ts"], unit="s", utc=True)
    # A one-sided or empty book shows as bid 0 or ask 1; such a mid is not a price.
    no_book = (df["bid"].isna() | df["ask"].isna() | (df["bid"] <= 0) | (df["ask"] >= 1))
    crossed = df["bid"] > df["ask"]
    log["candles_dropped_no_two_sided_quote"] = int(no_book.sum())
    log["candles_dropped_crossed_quote"] = int((crossed & ~no_book).sum())
    df = df[~no_book & ~crossed].copy()
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["spread"] = df["ask"] - df["bid"]
    log["candles_kept"] = len(df)
    return df


def load_btc(log: dict) -> pd.DataFrame:
    cb = sorted((C.RAW_BTC / "coinbase").glob("*.json"))
    bn = sorted((C.RAW_BTC / "binance").glob("*.csv"))
    if cb:
        rows = [r for f in cb for r in json.loads(f.read_text())]
        df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
        df["time"] = pd.to_datetime(df["t"], unit="s", utc=True)
        log["btc_source"] = "Coinbase Exchange BTC-USD 1-minute candles"
    elif bn:
        frames = [pd.read_csv(f, header=None) for f in bn]
        df = pd.concat(frames, ignore_index=True)
        df = df.iloc[:, :6]
        df.columns = ["t", "open", "high", "low", "close", "volume"]
        # Binance spot files from Jan 2025 on use microseconds; older ones use milliseconds.
        unit = "us" if df["t"].iloc[0] > 1e14 else "ms"
        df["time"] = pd.to_datetime(df["t"], unit=unit, utc=True)
        log["btc_source"] = f"Binance BTCUSDT 1-minute klines (timestamps in {unit})"
    else:
        return pd.DataFrame()
    df = df[["time", "open", "high", "low", "close", "volume"]].drop_duplicates("time").sort_values("time")
    full = pd.date_range(df["time"].min(), df["time"].max(), freq="1min")
    log["btc_minutes"] = len(df)
    log["btc_missing_minutes"] = int(len(full) - len(df))
    log["btc_range_utc"] = [str(df["time"].min()), str(df["time"].max())]
    return df.reset_index(drop=True)


def proxy_check(markets: pd.DataFrame, btc: pd.DataFrame) -> pd.DataFrame:
    """Kalshi settles on the 60-second average of CF Benchmarks' index before expiry.
    Recompute that average from our 1-minute closes and compare, one row per event."""
    s = btc.set_index("time")["close"]
    ev = markets.dropna(subset=["expiration_value"]).groupby("event_ticker").agg(
        close_time=("close_time", "first"), kalshi_value=("expiration_value", "first")).reset_index()
    vals = []
    for t in ev["close_time"]:
        # The minute that ends at close_time starts one minute earlier.
        vals.append(s.get(t - pd.Timedelta(minutes=1), np.nan))
    ev["our_value"] = vals
    ev["diff_usd"] = ev["our_value"] - ev["kalshi_value"]
    return ev


def main() -> None:
    C.CLEAN.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    markets = load_markets()
    log["markets"] = len(markets)
    if not markets.empty:
        log["events"] = int(markets["event_ticker"].nunique())
        log["kalshi_close_range_utc"] = [str(markets["close_time"].min()), str(markets["close_time"].max())]
        log["strike_types"] = markets["strike_type"].value_counts().to_dict()
        markets.to_csv(C.CLEAN / "kalshi_markets.csv", index=False)
    candles = load_candles(log)
    if not candles.empty:
        candles.to_csv(C.CLEAN / "kalshi_candles.csv", index=False)
    btc = load_btc(log)
    if not btc.empty:
        btc.to_csv(C.CLEAN / "btc_1m.csv", index=False)
    if not markets.empty and not btc.empty:
        pc = proxy_check(markets, btc)
        pc.to_csv(C.CLEAN / "proxy_check.csv", index=False)
        log["proxy_abs_diff_usd_median"] = float(pc["diff_usd"].abs().median())
    (C.CLEAN / "cleaning_log.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
