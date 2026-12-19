"""End-to-end check on made-up data, so the code can be trusted before the real data arrives.

    python -m tests.test_pipeline

It writes fake raw files into a scratch folder (never into data/), runs clean, compare and the
plot, and checks two facts: the pricer matches a hand calculation, and when the fake market is
priced exactly by the model the measured gap is about zero.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def make_fake(root: Path) -> None:
    rng = np.random.default_rng(0)
    start = datetime(2026, 11, 26, tzinfo=timezone.utc)
    n = 21 * 1440 + 60
    sigma = 0.45
    rets = rng.normal(0, sigma / math.sqrt(525600), n)
    close = 47000 * np.exp(np.cumsum(rets))
    cb = root / "data/raw/btc/coinbase"
    cb.mkdir(parents=True)
    rows = [[int((start + timedelta(minutes=i)).timestamp()), c, c, c, c, 1.0] for i, c in enumerate(close)]
    (cb / "all.json").write_text(json.dumps(rows))

    sys.path.insert(0, str(ROOT))
    from src.pricer import prob_above
    mk = root / "data/raw/kalshi/markets"
    mk.mkdir(parents=True)
    # One hourly event on Dec 10 17:00 UTC with strikes every $100 around spot.
    close_t = datetime(2026, 12, 10, 17, tzinfo=timezone.utc)
    open_t = close_t - timedelta(hours=1)
    i_close = int((close_t - start).total_seconds() // 60)
    settle = float(close[i_close - 1])
    ev = "KXBTCD-FAKE"
    markets = []
    cd = root / "data/raw/kalshi/candles" / ev
    cd.mkdir(parents=True)
    for k in range(int(settle // 100 * 100) - 1000, int(settle // 100 * 100) + 1100, 100):
        tk = f"{ev}-T{k}"
        markets.append({"ticker": tk, "event_ticker": ev, "strike_type": "greater", "floor_strike": k,
                        "cap_strike": None, "open_time": open_t.isoformat(), "close_time": close_t.isoformat(),
                        "expiration_value": str(settle), "result": "yes" if settle > k else "no",
                        "status": "finalized", "volume_fp": "100.00", "_source": "live",
                        "rules_primary": "fake rules", "rules_secondary": ""})
        candles = []
        for j in range(1, 61):
            t = open_t + timedelta(minutes=j)
            i = int((t - start).total_seconds() // 60)
            tau = (close_t - t).total_seconds() / (365 * 24 * 3600)
            p = float(prob_above(close[i - 1], k, sigma, tau)) if tau > 0 else float(settle > k)
            bid, ask = max(p - 0.01, 0.01), min(p + 0.01, 0.99)
            candles.append({"end_period_ts": int(t.timestamp()),
                            "yes_bid": {"close_dollars": f"{bid:.4f}"}, "yes_ask": {"close_dollars": f"{ask:.4f}"},
                            "price": {"close_dollars": None}, "volume_fp": "0.00", "open_interest_fp": "0.00"})
        (cd / f"{tk}.json").write_text(json.dumps({"ticker": tk, "candlesticks": candles}))
    (mk / f"{ev}.json").write_text(json.dumps(markets))


def main() -> None:
    from src.pricer import prob_above
    # Hand check: S=K, sigma=0.5, tau=1 year -> N(-0.25) = 0.40129
    assert abs(float(prob_above(100, 100, 0.5, 1.0)) - 0.401294) < 1e-5

    tmp = Path(tempfile.mkdtemp(prefix="mfams-test-"))
    try:
        make_fake(tmp)
        env = dict(os.environ, MFAMS_DATA_ROOT=str(tmp))
        for mod in ["src.clean", "src.compare", "src.plot_sample_day"]:
            subprocess.run([sys.executable, "-m", mod], cwd=ROOT, env=env, check=True)
        import pandas as pd
        df = pd.read_csv(tmp / "data/clean/comparison.csv")
        near = df[(df["mid"] > 0.05) & (df["mid"] < 0.95)]
        med = near["gap"].abs().median()
        print(f"median |gap| on fake data priced by the model: {med:.4f}")
        assert med < 0.03, med
        assert list((tmp / "figures").glob("*.png")), "no figure"
        print("pipeline test passed")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
