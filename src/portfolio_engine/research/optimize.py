"""Portfolio construction: from (expected returns, covariance) to long-only weights.

Ordered roughly from "needs no forecasts" to "trusts forecasts most". The more
a method relies on expected returns, the more it amplifies estimation error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def _normalize(w: np.ndarray, index) -> pd.Series:
    w = np.clip(w, 0, None)
    s = w.sum()
    return pd.Series(w / s if s > 0 else np.full(len(w), 1 / len(w)), index=index)


def _solve(objective, n: int, max_weight: float, x0: np.ndarray | None = None) -> np.ndarray:
    max_weight = max(max_weight, 1.0 / n)   # otherwise infeasible
    res = minimize(objective, x0 if x0 is not None else np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0.0, max_weight)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 500, "ftol": 1e-12})
    return res.x


def equal_weight(cov: pd.DataFrame, **_) -> pd.Series:
    n = len(cov)
    return pd.Series(np.full(n, 1 / n), index=cov.index)


def inverse_vol(cov: pd.DataFrame, **_) -> pd.Series:
    return _normalize(1 / np.sqrt(np.diag(cov.values)), cov.index)


def min_variance(cov: pd.DataFrame, max_weight: float = 1.0, **_) -> pd.Series:
    c = cov.values
    return _normalize(_solve(lambda w: w @ c @ w, len(c), max_weight), cov.index)


def max_sharpe(cov: pd.DataFrame, mu: pd.Series, max_weight: float = 1.0, rf: float = 0.0, **_) -> pd.Series:
    c, m = cov.values, mu.reindex(cov.index).fillna(0).values - rf
    if np.all(m <= 0):
        return min_variance(cov, max_weight)
    def neg_sharpe(w):
        vol = np.sqrt(w @ c @ w)
        return -(w @ m) / vol if vol > 0 else 0.0
    return _normalize(_solve(neg_sharpe, len(c), max_weight), cov.index)


def mean_variance(cov: pd.DataFrame, mu: pd.Series, risk_aversion: float = 5.0,
                  max_weight: float = 1.0, **_) -> pd.Series:
    """Maximize  wᵀμ − (λ/2) wᵀΣw."""
    c, m = cov.values, mu.reindex(cov.index).fillna(0).values
    return _normalize(_solve(lambda w: -(w @ m) + 0.5 * risk_aversion * (w @ c @ w),
                             len(c), max_weight), cov.index)


def risk_parity(cov: pd.DataFrame, max_weight: float = 1.0, **_) -> pd.Series:
    """Equal risk contribution: every holding adds the same share of portfolio variance."""
    c = cov.values
    n = len(c)
    def objective(w):
        port_var = w @ c @ w
        rc = w * (c @ w)
        return np.sum((rc - port_var / n) ** 2) * 1e4
    x0 = inverse_vol(cov).values
    return _normalize(_solve(objective, n, max_weight, x0), cov.index)


def hrp(cov: pd.DataFrame, **_) -> pd.Series:
    """Hierarchical Risk Parity (López de Prado, 2016).

    Clusters assets by correlation, orders them so similar assets sit together,
    then splits capital top-down by inverse cluster variance. No matrix inversion,
    so it stays stable even when the covariance matrix is badly conditioned."""
    c = cov.values
    sd = np.sqrt(np.diag(c))
    corr = np.clip(c / np.outer(sd, sd), -1, 1)
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(dist, 0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), method="single")))

    def cluster_var(idx):
        sub = c[np.ix_(idx, idx)]
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return ivp @ sub @ ivp

    w = np.ones(len(c))
    stack = [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        half = len(items) // 2
        left, right = items[:half], items[half:]
        vl, vr = cluster_var(left), cluster_var(right)
        alpha = 1 - vl / (vl + vr)
        w[left] *= alpha
        w[right] *= 1 - alpha
        stack += [left, right]
    return _normalize(w, cov.index)


OPTIMIZERS = {
    "equal": equal_weight, "inverse_vol": inverse_vol, "min_var": min_variance,
    "risk_parity": risk_parity, "hrp": hrp, "max_sharpe": max_sharpe, "mean_variance": mean_variance,
}
NEEDS_MU = {"max_sharpe", "mean_variance"}
