"""Download Kalshi KXBTCD markets and their price candles into data/raw/kalshi/.

Public endpoints only, no account or key. Safe to rerun: files already on disk are skipped.

    python -m src.fetch_kalshi            # uses the window in src/config.py
    python -m src.fetch_kalshi --days 3   # quick test on the last 3 days

Layout written:
    data/raw/kalshi/cutoff.json                       historical cutoff timestamps
    data/raw/kalshi/markets/<EVENT>.json              every market (strike) in that event
    data/raw/kalshi/candles/<EVENT>/<TICKER>.json     candles for one market
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import requests

from . import config as C

S = requests.Session()
S.headers["User-Agent"] = C.USER_AGENT


def get(path: str, params: dict | None = None, retries: int = 5) -> dict:
    url = C.KALSHI_BASE + path
    for attempt in range(retries):
        r = S.get(url, params=params, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        time.sleep(C.SLEEP_S)
        return r.json()
    r.raise_for_status()
    return {}


def ts(dt: datetime) -> int:
    return int(dt.timestamp())


def parse_time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def fetch_cutoff() -> datetime | None:
    try:
        cut = get("/historical/cutoff")
    except requests.HTTPError as e:
        print("could not read historical cutoff:", e)
        return None
    (C.RAW_KALSHI / "cutoff.json").write_text(json.dumps(cut, indent=1))
    v = cut.get("market_settled_ts")
    return parse_time(v) if v else None


def list_markets(start: datetime, end: datetime) -> list[dict]:
    """All KXBTCD markets that closed inside [start, end], from the live and historical endpoints."""
    out: dict[str, dict] = {}
    # Live endpoint: markets settled after the historical cutoff.
    cursor = ""
    while True:
        params = {"series_ticker": C.SERIES, "min_close_ts": ts(start), "max_close_ts": ts(end),
                  "limit": 1000, "mve_filter": "exclude"}
        if cursor:
            params["cursor"] = cursor
        page = get("/markets", params)
        for m in page.get("markets", []):
            m["_source"] = "live"
            out[m["ticker"]] = m
        cursor = page.get("cursor") or ""
        if not cursor:
            break
    # Historical endpoint: markets settled before the cutoff. Its parameters are not documented,
    # so we pass the same filters and also filter by close_time ourselves.
    cursor = ""
    while True:
        params = {"series_ticker": C.SERIES, "min_close_ts": ts(start), "max_close_ts": ts(end), "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        try:
            page = get("/historical/markets", params)
        except requests.HTTPError as e:
            print("historical markets not available:", e)
            break
        for m in page.get("markets", []):
            ct = m.get("close_time")
            if ct and start <= parse_time(ct) <= end and m["ticker"] not in out:
                m["_source"] = "historical"
                out[m["ticker"]] = m
        cursor = page.get("cursor") or ""
        if not cursor:
            break
    return list(out.values())


def in_band(m: dict) -> bool:
    """Keep strikes near where Bitcoin settled, so downloads stay small."""
    try:
        settled = float(m.get("expiration_value") or "nan")
    except ValueError:
        return True
    k = m.get("floor_strike") if m.get("floor_strike") is not None else m.get("cap_strike")
    if k is None or settled != settled:
        return True
    return abs(float(k) - settled) <= C.STRIKE_BAND_USD


def fetch_candles(m: dict, period: int) -> dict:
    start = parse_time(m["open_time"])
    end = parse_time(m["close_time"])
    params = {"start_ts": ts(start), "end_ts": ts(end), "period_interval": period}
    if m.get("_source") == "historical":
        return get(f"/historical/markets/{m['ticker']}/candlesticks", params)
    return get(f"/series/{C.SERIES}/markets/{m['ticker']}/candlesticks", params)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, help="only the last N days before config.END")
    ap.add_argument("--period", type=int, default=C.KALSHI_PERIOD_MIN, choices=[1, 60, 1440])
    args = ap.parse_args()

    start = C.END - timedelta(days=args.days) if args.days else C.START
    (C.RAW_KALSHI / "markets").mkdir(parents=True, exist_ok=True)
    (C.RAW_KALSHI / "candles").mkdir(parents=True, exist_ok=True)

    cutoff = fetch_cutoff()
    print("historical cutoff:", cutoff)

    markets = list_markets(start, C.END)
    by_event: dict[str, list[dict]] = defaultdict(list)
    for m in markets:
        by_event[m["event_ticker"]].append(m)
    print(f"{len(markets)} markets in {len(by_event)} events, {start:%Y-%m-%d} to {C.END:%Y-%m-%d}")

    for ev, ms in sorted(by_event.items()):
        (C.RAW_KALSHI / "markets" / f"{ev}.json").write_text(json.dumps(ms, indent=1))
        cdir = C.RAW_KALSHI / "candles" / ev
        cdir.mkdir(exist_ok=True)
        keep = [m for m in ms if in_band(m)]
        for m in keep:
            f = cdir / f"{m['ticker']}.json"
            if f.exists():
                continue
            try:
                data = fetch_candles(m, args.period)
            except requests.HTTPError as e:
                print("  skip", m["ticker"], e)
                continue
            data["_period_min"] = args.period
            f.write_text(json.dumps(data))
        print(f"  {ev}: {len(keep)}/{len(ms)} strikes in band")


if __name__ == "__main__":
    main()
