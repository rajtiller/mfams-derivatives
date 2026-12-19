"""Full days: all 24 hourly Kalshi Bitcoin contracts on Sun Dec 13 and Wed Dec 16, 2026.

The wide sample (src/wide_sample.py) found that on weekdays the market prices the 9 to 10 AM
EST hour (the US stock open at 9:30) at a much higher implied volatility than midday. It only
had 10 AM to 1 PM. This script asks whether that holds against every other hour of the day:

  A. Is the 9 to 10 AM hour's implied volatility unusual among all 24 hours of a weekday,
     and does a Sunday show the same thing?
  B. Hour by hour, does the market's implied volatility track the volatility Bitcoin then
     shows better than a flat 24-hour realized volatility does?
  C. With 48 contracts instead of 24, does the settlement-forecast ranking
     (market, then realized vol, then last hour's implied vol) still hold?

To compare hours fairly, every contract is measured the same way: near-the-money implied
volatility, the median over minutes 1 to 59 of every strike that was within $150 of Bitcoin's
price at that minute (the wide sample showed far strikes carry higher implied vol, so mixing
strike sets would bias the comparison). The 10 AM to 1 PM contracts on these two days come from the wide sample's
saved pages; the other 40 from data/raw/kalshi/webfetch/bids/full_day/.

Inputs (saved copies of public pages, no network needed):
  data/raw/kalshi/webfetch/plan_full_day.json    the 40 new contracts: open, spot at open, strikes
  data/raw/kalshi/webfetch/bids/full_day/*.txt   their yes-bid closes, cents
  data/raw/kalshi/webfetch/spread_check/*.txt    bid and ask for three overnight strikes
  data/raw/btc/webfetch/1m_full/d13_*.txt, d16_*.txt   Coinbase 1-minute closes, both full days
  plus the wide sample's inputs (plan.json, bids/raw, 15-minute closes)
Outputs:
  data/clean/fd_contracts.csv, fd_strike_minutes.csv, fd_summary.json, fd_data_log.txt
  figures/fd_vol_by_hour.png, figures/fd_iv_vs_realized.png
Run:  python3 -m src.full_day     (after python3 -m src.wide_sample, whose outputs it does not need)
"""
from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_KALSHI, RAW_BTC, CLEAN, FIGURES
from pricer import prob_above, taker_fee, SECONDS_PER_YEAR
import wide_sample as ws

WF = RAW_KALSHI / "webfetch"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
DAYS = {"13": "Sun Dec 13", "16": "Wed Dec 16"}
NEAR_USD = 150
LOG: list[str] = []


# ---------------------------------------------------------------- loading
def parse_minute_file(path: Path) -> dict[int, float]:
    """'COUNT=n FIRST=ts LAST=ts', then lines 'label: v v v ...' (labels ignored), then END."""
    lines = path.read_text().splitlines()
    n, first, last = map(int, re.match(r"COUNT=(\d+) FIRST=(\d+) LAST=(\d+)", lines[0]).groups())
    vals = []
    for l in lines[1:]:
        if l.strip() == "END":
            break
        if ":" in l:
            vals += [float(x) for x in l.split(":", 1)[1].replace(",", " ").split()]
    assert len(vals) == n == (last - first) // 60 + 1, path
    return {first + 60 * i: v for i, v in enumerate(vals)}


def load_btc_full() -> pd.DataFrame:
    """Both full days. Where these minutes overlap the wide sample's 1m files and disagree, keep
    the value closer to its neighbors' average (a copy slip in one of the two reads)."""
    old = {}
    for f in sorted((RAW_BTC / "webfetch" / "1m").glob("d*.txt")):
        first, vals = f.read_text().split("\n", 1)
        for i, v in enumerate(vals.split()):
            old[int(first) + 60 * i] = float(v)
    d = {}
    for f in sorted((RAW_BTC / "webfetch" / "1m_full").glob("d*.txt")):
        d.update(parse_minute_file(f))
    for t in sorted(d):
        if t in old and abs(old[t] - d[t]) > 0.01 and t - 60 in d and t + 60 in d:
            nb = (d[t - 60] + d[t + 60]) / 2
            keep = old[t] if abs(old[t] - nb) < abs(d[t] - nb) else d[t]
            LOG.append(f"btc minute starting {t}: two reads {d[t]:.2f} and {old[t]:.2f}; kept {keep:.2f} (closer to neighbors)")
            d[t] = keep
    ts = np.array(sorted(d)); v = np.array([d[t] for t in ts])
    for i in range(1, len(v) - 1):
        a, b = np.log(v[i] / v[i - 1]), np.log(v[i + 1] / v[i])
        if abs(a) > 0.015 and abs(b) > 0.015 and np.sign(a) != np.sign(b):
            fixed = (v[i - 1] + v[i + 1]) / 2
            LOG.append(f"btc minute starting {ts[i]}: {v[i]:.2f} is a one-minute spike that reverses, replaced by {fixed:.2f}")
            v[i] = fixed
    return pd.DataFrame({"end_ts": ts + 60, "spot": v})        # Coinbase labels by start


def parse_bid_file(path: Path, open_ts: int) -> dict[str, list[int]]:
    out, cur, first = {}, None, {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line == "END":
            continue
        m = re.match(r"(?:MARKET\s+|TICKER[=\s]+)?(KXBTCD-\S+-T\d+\.99)\s+COUNT=(\d+)\s+FIRST=(\d+)", line)
        if m:
            cur = m.group(1); out[cur] = []; first[cur] = int(m.group(3))
            continue
        line = re.sub(r"^\[\d+-\d+\]:\s*", "", line)
        out[cur].extend(int(v) for v in line.replace(",", " ").split())
    good = {}
    for t, vals in out.items():
        if first[t] == open_ts and len(vals) == 61:          # some pages include the candle ending at the open
            vals, first[t] = vals[1:], open_ts + 60
        if len(vals) != 60 or first[t] != open_ts + 60:
            LOG.append(f"dropped {t}: {len(vals)} values, first={first[t]} (need 60 from {open_ts + 60})")
            continue
        good[t] = vals
    return good


def load_contract_minutes() -> tuple[pd.DataFrame, dict]:
    plan_new = {p["event"]: p for p in json.loads((WF / "plan_full_day.json").read_text())}
    rows = []
    for ev, p in plan_new.items():
        for t, vals in parse_bid_file(WF / "bids" / "full_day" / f"{ev}.txt", p["open"]).items():
            for i, v in enumerate(vals):
                rows.append((ev, t, ws.strike_of(t), p["open"] + 60 * (i + 1), v / 100))
    new = pd.DataFrame(rows, columns=["event", "ticker", "strike", "end_ts", "bid"])
    # 10 AM to 1 PM on these two days: reuse the wide sample's saved pages.
    plan_ws = json.loads((WF / "plan.json").read_text())
    old, _ = ws.load_bids(plan_ws)
    old = old[old.event.str[-4:-2].isin(DAYS)]
    LOG.extend(f"wide sample: {m}" for m in ws.LOG if any(f"26DEC{d}" in m for d in DAYS))
    opens = {ev: p["open"] for ev, p in plan_new.items()}
    opens.update({ev: p["open"] for ev, p in plan_ws.items() if ev[-4:-2] in DAYS})
    return pd.concat([new, old], ignore_index=True), opens


def spread_check(k: pd.DataFrame) -> dict:
    """Ask minus bid on three overnight strikes, and how closely a second read of the same page
    matches the first (a measure of copy noise)."""
    one_cent, n, diffs = 0, 0, []
    for f in sorted((WF / "spread_check").glob("*.txt")):
        txt = f.read_text().split("ASK")
        bid = [int(x) for x in re.sub(r"BID COUNT=\d+", "", txt[0]).split()]
        ask = [int(x) for x in re.sub(r"^ COUNT=\d+", "", txt[1]).split()]
        for b, a in zip(bid, ask):
            if 0 < b < 99:                                   # spread is only meaningful inside the range
                n += 1; one_cent += (a - b == 1)
        main = k[k.ticker == f.stem].sort_values("end_ts").bid.mul(100).round().astype(int).tolist()
        if len(main) == 60:
            diffs += [abs(x - y) for x, y in zip(bid, main)]
    diffs = np.array(diffs)
    return {"strike_minutes_inside_range": n, "share_one_cent_spread": round(one_cent / n, 3) if n else None,
            "reread_values_compared": int(len(diffs)), "reread_share_identical": round(float((diffs == 0).mean()), 3),
            "reread_mean_abs_diff_cents": round(float(diffs.mean()), 3)}


# ---------------------------------------------------------------- main
def main():
    CLEAN.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    k, opens = load_contract_minutes()
    btc = load_btc_full()
    c15 = ws.load_btc_15m()
    spread = spread_check(k)

    bad = set()
    for (ev, ts), g in k.groupby(["event", "end_ts"]):
        if np.any(np.diff(g.sort_values("strike").bid.values) > ws.LADDER_TOL):
            bad.add((ev, ts))
    LOG.append(f"ladder check: dropped {len(bad)} of {k.groupby(['event', 'end_ts']).ngroups} contract-minutes")
    k = k[[(e, t) not in bad for e, t in zip(k.event, k.end_ts)]].copy()

    k["open_ts"] = k.event.map(opens)
    k["close_ts"] = k.open_ts + 3600
    last = k[k.end_ts == k.close_ts].set_index("ticker").bid
    k = k[k.end_ts < k.close_ts].copy()
    k["yes_won"] = k.ticker.map(lambda t: int(last[t] >= 0.5) if t in last.index else np.nan)
    spot_at = btc.set_index("end_ts").spot
    agree = []
    for t, b in last.items():
        c = opens[t.rsplit("-T", 1)[0]] + 3600
        s = spot_at.get(c, np.nan)
        ok = int(b >= 0.5) == int(s >= ws.strike_of(t))
        agree.append(ok)
        if not ok:
            LOG.append(f"outcome check: {t} Kalshi {'YES' if b >= 0.5 else 'NO'}, Coinbase at close ${abs(s - ws.strike_of(t)):.0f} from strike the other way (kept Kalshi)")
    k = k.dropna(subset=["yes_won"]).merge(btc, on="end_ts", how="inner")
    k["tau_min"] = (k.close_ts - k.end_ts) / 60
    k["tau"] = k.tau_min * 60 / SECONDS_PER_YEAR
    k["mid"] = k.bid + ws.HALF_SPREAD
    k["ask"] = k.bid + 2 * ws.HALF_SPREAD
    k["spot_open"] = k.open_ts.map(lambda o: spot_at.get(o, np.nan))
    k["near"] = (k.strike - k.spot).abs() <= NEAR_USD          # near the money at that minute
    k["informative"] = (k.bid > 0) & (k.bid < 0.99) & k.mid.between(0.02, 0.98)
    k["iv"] = [ws.implied_vol(p, s, K, t) if ok else np.nan
               for p, s, K, t, ok in zip(k.mid, k.spot, k.strike, k.tau, k.informative)]

    con = []
    for ev in sorted(k.event.unique()):
        o = opens[ev]; g = k[k.event == ev]; gn = g[g.near]
        w = btc[(btc.end_ts > o) & (btc.end_ts <= o + 3600)].spot
        prev = btc[(btc.end_ts > o - 3600) & (btc.end_ts <= o)].spot
        con.append(dict(event=ev, day=ev[-4:-2], close_hour_est=int(ev[-2:]), start_hour_est=(int(ev[-2:]) - 1) % 24,
                        open_ts=o, near_strikes=gn.strike.nunique(), near_minutes=int(gn.end_ts.nunique()), iv_near=float(gn.iv.median()),
                        iv_near_n=int(gn.iv.notna().sum()), rv24=ws.realized_vol(c15, o, 24),
                        realized_in_hour=float(np.log(w).diff().std() * np.sqrt(365 * 24 * 60)),
                        # Same hour from 5-minute returns: less affected by minute-to-minute noise in the price.
                        realized_in_hour_5m=float(np.sqrt((np.log(w.values[4::5][1:] / w.values[4::5][:-1]) ** 2).sum()
                                                          * 12 / 11 * 365 * 24)),
                        realized_prev_hour=float(np.log(prev).diff().std() * np.sqrt(365 * 24 * 60)) if len(prev) > 30 else np.nan,
                        move_usd=float(spot_at.get(o + 3600, np.nan) - spot_at.get(o, np.nan))))
    con = pd.DataFrame(con).set_index("event")
    # KXBTCD-26DEC1300 closes at midnight, so it covers 11 PM to midnight of the day before.
    con["iv_prev"] = np.nan
    order = con.sort_values("open_ts")
    for a, b in zip(order.index[:-1], order.index[1:]):
        if con.loc[b, "open_ts"] - con.loc[a, "open_ts"] == 3600:
            con.loc[b, "iv_prev"] = con.loc[a, "iv_near"]
    con["iv_over_realized"] = con.iv_near / con.realized_in_hour
    con.to_csv(CLEAN / "fd_contracts.csv")

    # ---------------- A. is the 9 to 10 AM hour unusual?
    A = {}
    for d, name in DAYS.items():
        c = con[con.day == d].sort_values("start_hour_est")
        others = c[c.start_hour_est != 9]
        h9 = c[c.start_hour_est == 9].iloc[0]
        rank_iv = int((c.iv_near >= h9.iv_near).sum())          # 1 = highest of the day
        rank_rv = int((c.realized_in_hour >= h9.realized_in_hour).sum())
        # The two US-open hours (9 to 11 AM) against the rest. Exact permutation test: of all
        # 276 ways to pick 2 of the 24 hours, how many look at least this unusual?
        morning = c.start_hour_est.isin([9, 10]).values
        iv = c.iv_near.values
        obs = iv[morning].mean() / np.median(iv[~morning])
        ratios = []
        for i in range(len(iv)):
            for j in range(i + 1, len(iv)):
                pick = np.zeros(len(iv), bool); pick[[i, j]] = True
                ratios.append(iv[pick].mean() / np.median(iv[~pick]))
        perm_p = float(np.mean(np.array(ratios) >= obs - 1e-12))
        A[name] = {"hours": int(len(c)),
                   "iv_9to10": round(float(h9.iv_near), 3), "iv_median_other_hours": round(float(others.iv_near.median()), 3),
                   "iv_9to10_rank_of_24": rank_iv,
                   "realized_9to10": round(float(h9.realized_in_hour), 3),
                   "realized_median_other_hours": round(float(others.realized_in_hour.median()), 3),
                   "realized_9to10_rank_of_24": rank_rv,
                   "realized_5m_9to10": round(float(h9.realized_in_hour_5m), 3),
                   "realized_5m_9to10_rank_of_24": int((c.realized_in_hour_5m >= h9.realized_in_hour_5m).sum()),
                   "corr_iv_vs_realized_5m": round(float(c[["iv_near", "realized_in_hour_5m"]].corr(method="spearman").iloc[0, 1]), 3),
                   "iv_9to11_over_rest": round(float(obs), 3),
                   "iv_9to11_over_rest_perm_p": round(perm_p, 4),
                   "top3_iv_hours_start": [int(h) for h in c.sort_values("iv_near", ascending=False).start_hour_est[:3]],
                   "top3_realized_hours_start": [int(h) for h in c.sort_values("realized_in_hour", ascending=False).start_hour_est[:3]]}

    # ---------------- B. does implied vol track the hour's realized vol?
    def logerr(f, y):
        m = f.notna() & y.notna()
        return float(np.mean(np.abs(np.log(f[m] / y[m])))), int(m.sum())
    B = {}
    for label, c in [("both days", con)] + [(n, con[con.day == d]) for d, n in DAYS.items()]:
        e_iv, n = logerr(c.iv_near, c.realized_in_hour)
        e_rv, _ = logerr(c.rv24, c.realized_in_hour)
        e_pr, _ = logerr(c.realized_prev_hour, c.realized_in_hour)
        B[label] = {"contracts": n,
                    "corr_iv_vs_realized": round(float(c[["iv_near", "realized_in_hour"]].corr(method="spearman").iloc[0, 1]), 3),
                    "corr_prev_hour_realized_vs_realized": round(float(c[["realized_prev_hour", "realized_in_hour"]].corr(method="spearman").iloc[0, 1]), 3),
                    "mean_abs_log_error_iv": round(e_iv, 3), "mean_abs_log_error_rv24": round(e_rv, 3),
                    "mean_abs_log_error_prev_hour_realized": round(e_pr, 3),
                    "iv_over_realized_median": round(float(c.iv_over_realized.median()), 3),
                    "iv_over_realized_5m_median": round(float((c.iv_near / c.realized_in_hour_5m).median()), 3),
                    "hours_iv_below_realized": int((c.iv_near < c.realized_in_hour).sum())}
    per = (np.abs(np.log(con.iv_near / con.realized_in_hour)) - np.abs(np.log(con.rv24 / con.realized_in_hour))).dropna()
    B["iv_minus_rv24_abs_log_error_mean"] = round(float(per.mean()), 3)
    B["iv_minus_rv24_abs_log_error_ci95"] = [round(x, 3) for x in ws.boot_ci(per.values)]
    B["hours_where_iv_closer"] = int((per < 0).sum())

    # ---------------- C. settlement forecasts over 48 contracts
    for name, col in (("rv24", "rv24"), ("iv_prev", "iv_prev")):
        sig = k.event.map(con[col])
        k[f"model_{name}"] = np.where(sig.notna(), prob_above(k.spot, k.strike, sig.fillna(0.5), k.tau), np.nan)
    common = k[k.event.map(con.iv_prev).notna()]
    sc = {n: {"brier": round(ws.brier(common[c], common.yes_won), 4), "logloss": round(ws.logloss(common[c], common.yes_won), 4)}
          for n, c in [("market", "mid"), ("model_rv24", "model_rv24"), ("model_iv_prev", "model_iv_prev")]}
    perc = common.groupby("event").apply(lambda g: pd.Series({
        "ivprev_minus_rv24": ws.brier(g.model_iv_prev, g.yes_won) - ws.brier(g.model_rv24, g.yes_won),
        "market_minus_rv24": ws.brier(g.mid, g.yes_won) - ws.brier(g.model_rv24, g.yes_won)}), include_groups=False)
    C = {"contracts": int(common.event.nunique()), "strike_minutes": int(len(common)), "scores": sc,
         "brier_ivprev_minus_rv24_mean": round(float(perc.ivprev_minus_rv24.mean()), 4),
         "brier_ivprev_minus_rv24_ci95": [round(x, 4) for x in ws.boot_ci(perc.ivprev_minus_rv24.values)],
         "contracts_where_ivprev_beats_rv24": int((perc.ivprev_minus_rv24 < 0).sum()),
         "brier_market_minus_rv24_mean": round(float(perc.market_minus_rv24.mean()), 4),
         "brier_market_minus_rv24_ci95": [round(x, 4) for x in ws.boot_ci(perc.market_minus_rv24.values)]}
    # After-fee edge for the two model choices, same rule as the six-day sample: buy YES at the ask
    # when the model's price beats ask plus taker fee, sell YES at the bid when the bid beats it.
    edge = {}
    for name in ("rv24", "iv_prev"):
        m = common[f"model_{name}"]
        fa, fb = taker_fee(common.ask), taker_fee(common.bid)
        buy = (m - common.ask - fa) > 0
        sell = (common.bid - m - fb) > 0
        pnl = pd.Series(np.where(buy, common.yes_won - common.ask - fa, 0.0) +
                        np.where(sell, common.bid - common.yes_won - fb, 0.0), index=common.index)
        traded = buy | sell
        by = pnl.groupby(common.event).sum()
        edge[name] = {"signals": int(traded.sum()),
                      "mean_cents": round(float(pnl[traded].mean() * 100), 2) if traded.any() else None,
                      "total_dollars_per_contract_traded": round(float(pnl.sum()), 2),
                      "ci95_mean_per_contract_dollars": [round(x, 2) for x in ws.boot_ci(by.values)]}
    C["after_fee_edge"] = edge
    k.to_csv(CLEAN / "fd_strike_minutes.csv", index=False)

    summary = {"contracts": int(len(con)), "contracts_by_day": {DAYS[d]: int((con.day == d).sum()) for d in DAYS},
               "strike_minutes": int(len(k)), "near_money_usd": NEAR_USD,
               "outcome_agreement_with_coinbase": round(float(np.mean(agree)), 3),
               "spread_check": spread, "A_morning_hour": A, "B_tracks_realized": B, "C_forecasts": C}
    (CLEAN / "fd_summary.json").write_text(json.dumps(summary, indent=2))
    (CLEAN / "fd_data_log.txt").write_text("\n".join(LOG) + "\n")

    # ---------------- figures
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True)
    for ax, (d, name) in zip(axes, DAYS.items()):
        c = con[con.day == d].sort_values("start_hour_est")
        ax.axvspan(8.5, 10.5, color=BLUE, alpha=0.07, lw=0)
        ax.plot(c.start_hour_est, c.iv_near * 100, "-o", color=BLUE, ms=4, label="Market's implied vol, near-the-money strikes")
        ax.plot(c.start_hour_est, c.realized_in_hour * 100, "-o", color=ORANGE, ms=4, label="Bitcoin's realized vol in that hour")
        ax.plot(c.start_hour_est, c.rv24 * 100, "--", color=GRAY, label="Realized vol over the prior 24 hours")
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_ylabel("Annualized vol (%)")
        ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
        lo, hi = ax.get_ylim()
        ax.text(9.5, lo + 0.03 * (hi - lo), "9 to 11 AM", ha="center", va="bottom", fontsize=8, color=BLUE)
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].set_xticklabels([f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}" for h in range(0, 24, 2)])
    axes[1].set_xlabel("Hour the contract opens (EST); each contract settles one hour later")
    fig.suptitle("Implied and realized volatility for every hour of a Sunday and a Wednesday", fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Source: Kalshi KXBTCD public candlesticks (yes bids, ask assumed 1 cent higher), Coinbase BTC-USD 1-minute closes.\n"
             f"Implied vol is the median over minutes 1 to 59 of strikes within ${NEAR_USD} of the price at that minute.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(FIGURES / "fd_vol_by_hour.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for (d, name), col in zip(DAYS.items(), (ORANGE, BLUE)):
        c = con[con.day == d]
        ax.scatter(c.realized_in_hour * 100, c.iv_near * 100, color=col, s=28, label=name, alpha=0.85)
        for _, r in c[c.start_hour_est.isin([9, 10])].iterrows():
            ax.annotate(f"{r.start_hour_est}–{r.start_hour_est + 1} AM", (r.realized_in_hour * 100, r.iv_near * 100),
                        fontsize=7, xytext=(4, 3), textcoords="offset points", color=col)
    lim = [0, max(con.realized_in_hour.max(), con.iv_near.max()) * 105]
    ax.plot(lim, lim, color=GRAY, lw=0.8, ls=":"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Realized vol in the hour (%)"); ax.set_ylabel("Market's implied vol (%)")
    ax.set_title("Each dot is one hour; dotted line is implied = realized", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURES / "fd_iv_vs_realized.png", dpi=150); plt.close(fig)

    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
