#!/usr/bin/env bash
# Rebuild everything from scratch: download, clean, compare, first figure.
# Usage: bash run_all.sh            (window and settings live in src/config.py)
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
python3 -m src.fetch_kalshi
python3 -m src.fetch_btc            # add --source binance to use Binance files instead
python3 -m src.clean
python3 -m src.compare
python3 -m src.plot_sample_day
python3 -m src.first_look        # one contract already saved under data/raw/*/webfetch
python3 -m src.wide_sample       # 24 contracts, Dec 12 to 17, from saved copies
python3 -m src.full_day         # every hour of Sun Dec 13 and Wed Dec 16, from saved copies
