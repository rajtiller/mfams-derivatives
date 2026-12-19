"""Model price of a Kalshi Bitcoin contract under a lognormal (Black-Scholes) model.

A YES on "Bitcoin at or above K at time T" pays $1, so its fair value is the risk-neutral
probability P(S_T >= K) = N(d2), with
    d2 = [ln(S/K) + (r - sigma^2/2) * tau] / (sigma * sqrt(tau)).
We set r = 0: over a few hours the interest rate moves the price by far less than one tick.
tau is in years of 365 days, because Bitcoin trades around the clock.
"""
from __future__ import annotations

import numpy as np

SECONDS_PER_YEAR = 365.0 * 24 * 3600


def norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))


def _erf(x):
    # numpy has no erf; use math.erf element by element (fast enough for this project).
    from math import erf
    return np.vectorize(erf, otypes=[float])(x)


def d2(spot, strike, sigma, tau_years, r=0.0):
    spot, strike, sigma, tau = map(lambda a: np.asarray(a, dtype=float), (spot, strike, sigma, tau_years))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.log(spot / strike) + (r - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))


def prob_above(spot, strike, sigma, tau_years, r=0.0):
    """Fair value of YES on 'at or above strike'. At tau = 0 it is 1 if spot >= strike, else 0."""
    tau = np.asarray(tau_years, dtype=float)
    p = norm_cdf(d2(spot, strike, sigma, np.maximum(tau, 1e-12), r))
    expired = tau <= 0
    if np.any(expired):
        p = np.where(expired, (np.asarray(spot) >= np.asarray(strike)).astype(float), p)
    return p


def prob_between(spot, low, high, sigma, tau_years, r=0.0):
    """Fair value of YES on 'between low and high' (Kalshi's range contracts)."""
    return prob_above(spot, low, sigma, tau_years, r) - prob_above(spot, high, sigma, tau_years, r)


def taker_fee(price, contracts=1, multiplier=1.0):
    """Kalshi's general taker fee, from its fee schedule (effective July 7, 2026):
    round up(M x 0.07 x C x P x (1-P)), rounded up to a centicent ($0.0001).
    The schedule does not list KXBTCD, so M = 1 (the default) is an assumption to check."""
    p = np.asarray(price, dtype=float)
    raw = multiplier * 0.07 * contracts * p * (1 - p)
    return np.ceil(raw * 10000 - 1e-9) / 10000
