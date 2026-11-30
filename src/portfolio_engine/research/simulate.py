"""Monte Carlo simulation of a portfolio with regular contributions (compounding).

Two engines:
  * gbm:       draws monthly returns from a multivariate normal fitted to history
  * bootstrap: resamples actual historical months in blocks, keeping fat tails
               and short-term autocorrelation that a normal distribution misses

Both rebalance to the target weights each month and add a fixed contribution
before that month's return, which is how a monthly auto-invest plan behaves.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SimResult:
    paths: np.ndarray            # n_paths × (months + 1) wealth
    contributed: np.ndarray      # (months + 1) cumulative money put in
    method: str

    def summary(self) -> dict:
        final = self.paths[:, -1]
        put_in = self.contributed[-1]
        peaks = np.maximum.accumulate(self.paths, axis=1)
        dd = (self.paths / np.where(peaks > 0, peaks, 1) - 1).min(axis=1)
        pct = {f"p{q}": float(np.percentile(final, q)) for q in (5, 25, 50, 75, 95)}
        return {**pct, "contributed": float(put_in),
                "prob_below_contributed": float((final < put_in).mean()),
                "median_max_drawdown": float(np.median(dd))}


def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.resample("ME").last().pct_change(fill_method=None).dropna(how="all").fillna(0.0)


def _accumulate(asset_rets: np.ndarray, w: np.ndarray, initial: float, monthly: float) -> np.ndarray:
    """asset_rets: n_paths × months × n_assets."""
    port = asset_rets @ w                               # rebalanced monthly to w
    n, m = port.shape
    wealth = np.empty((n, m + 1))
    wealth[:, 0] = initial
    for t in range(m):
        wealth[:, t + 1] = (wealth[:, t] + monthly) * (1 + port[:, t])
    return wealth


def simulate(prices: pd.DataFrame, weights: pd.Series, *, years: int = 20, initial: float = 1000.0,
             monthly: float = 100.0, n_paths: int = 5000, method: str = "bootstrap",
             block: int = 6, seed: int | None = 0) -> SimResult:
    rng = np.random.default_rng(seed)
    mr = monthly_returns(prices)[weights.index]
    w = weights.values / weights.values.sum()
    months = years * 12

    if method == "gbm":
        mu, cov = mr.mean().values, mr.cov().values
        draws = rng.multivariate_normal(mu, cov, size=(n_paths, months))
        draws = np.clip(draws, -0.99, None)
    elif method == "bootstrap":
        hist = mr.values
        n_blocks = int(np.ceil(months / block))
        starts = rng.integers(0, max(1, len(hist) - block + 1), size=(n_paths, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)).reshape(n_paths, -1)[:, :months]
        idx = np.minimum(idx, len(hist) - 1)
        draws = hist[idx]
    else:
        raise ValueError("method must be 'gbm' or 'bootstrap'")

    contributed = initial + monthly * np.arange(months + 1)
    return SimResult(_accumulate(draws, w, initial, monthly), contributed, method)
