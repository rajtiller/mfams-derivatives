"""Settings shared by every script. Change the dates here, then rerun run_all.sh."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Tests point this at a scratch folder so they never touch the real data.
DATA_ROOT = Path(os.environ.get("MFAMS_DATA_ROOT", ROOT))
RAW_KALSHI = DATA_ROOT / "data" / "raw" / "kalshi"
RAW_BTC = DATA_ROOT / "data" / "raw" / "btc"
CLEAN = DATA_ROOT / "data" / "clean"
FIGURES = DATA_ROOT / "figures"

# Kalshi public market data (no account needed). Docs: https://docs.kalshi.com
KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"
SERIES = "KXBTCD"  # "Bitcoin price above/below", hourly and daily expiries

# Study window (UTC). Two full weekends by default.
END = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
START = END - timedelta(days=14)
# Extra Bitcoin history before START so the volatility estimate has a lookback.
VOL_LOOKBACK = timedelta(days=7)

# Only keep strikes within this distance (USD) of the settled value, to keep downloads small.
STRIKE_BAND_USD = 3000

# Candle length for Kalshi prices, in minutes (1, 60 or 1440 are allowed by the API).
KALSHI_PERIOD_MIN = 1

# Seconds to wait between API calls, to stay well under public rate limits.
SLEEP_S = 0.12

USER_AGENT = "mfams-student-research/0.1"
