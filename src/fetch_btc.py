"""Download 1-minute Bitcoin prices into data/raw/btc/.

Default source is Coinbase Exchange's public candles (BTC-USD, no account). Binance's public
monthly/daily files (BTCUSDT) are the fallback. Safe to rerun: chunks already on disk are skipped.

    python -m src.fetch_btc                 # Coinbase, window from src/config.py plus lookback
    python -m src.fetch_btc --source binance

Kalshi settles on the CF Benchmarks Bitcoin Real Time Index, which is built from several
exchanges, so either source is a stand-in. src/clean.py measures how far off it is.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from datetime import datetime, timedelta, timezone

import requests

from . import config as C

S = requests.Session()
S.headers["User-Agent"] = C.USER_AGENT


def coinbase(start: datetime, end: datetime) -> None:
    """Coinbase returns at most 300 candles per call: [time, low, high, open, close, volume]."""
    out = C.RAW_BTC / "coinbase"
    out.mkdir(parents=True, exist_ok=True)
    step = timedelta(minutes=300)
    t = start
    while t < end:
        t2 = min(t + step, end)
        f = out / f"{int(t.timestamp())}.json"
        if not f.exists():
            for attempt in range(5):
                r = S.get("https://api.exchange.coinbase.com/products/BTC-USD/candles",
                          params={"granularity": 60, "start": t.isoformat(), "end": t2.isoformat()},
                          timeout=30)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                f.write_text(json.dumps(r.json()))
                break
            time.sleep(C.SLEEP_S * 3)
        t = t2
    print("coinbase chunks:", len(list(out.glob("*.json"))))


def binance(start: datetime, end: datetime) -> None:
    """Daily 1m kline files from data.binance.vision, one CSV per day."""
    out = C.RAW_BTC / "binance"
    out.mkdir(parents=True, exist_ok=True)
    d = start.date()
    while d <= end.date():
        f = out / f"BTCUSDT-1m-{d:%Y-%m-%d}.csv"
        if not f.exists():
            url = f"https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1m/BTCUSDT-1m-{d:%Y-%m-%d}.zip"
            r = S.get(url, timeout=60)
            if r.status_code == 404:
                print("not published yet:", d)
            else:
                r.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    f.write_bytes(z.read(z.namelist()[0]))
        d += timedelta(days=1)
    print("binance days:", len(list(out.glob("*.csv"))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["coinbase", "binance"], default="coinbase")
    args = ap.parse_args()
    start = C.START - C.VOL_LOOKBACK
    end = C.END + timedelta(hours=1)
    (coinbase if args.source == "coinbase" else binance)(start, end)


if __name__ == "__main__":
    main()
