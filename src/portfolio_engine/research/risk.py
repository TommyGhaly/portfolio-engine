"""Risk models and risk metrics.

All covariance functions take a returns DataFrame and return an annualized
covariance matrix as a DataFrame indexed by ticker.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import TRADING_DAYS


# ------------------------------------------------------------ covariance estimators

def sample_cov(rets: pd.DataFrame) -> pd.DataFrame:
    return rets.cov() * TRADING_DAYS


def ewma_cov(rets: pd.DataFrame, halflife: int = 63) -> pd.DataFrame:
    """Exponentially weighted: recent days count more, so it reacts to regime changes."""
    x = rets.dropna()
    lam = 0.5 ** (1 / halflife)
    w = lam ** np.arange(len(x))[::-1]
    w /= w.sum()
    dm = x - (w[:, None] * x.values).sum(axis=0)
    cov = (dm.values * w[:, None]).T @ dm.values
    return pd.DataFrame(cov * TRADING_DAYS, index=x.columns, columns=x.columns)


def ledoit_wolf_cov(rets: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Ledoit-Wolf shrinkage toward a scaled identity.

    The sample covariance is noisy when you have few observations per asset;
    shrinking toward a simple target trades a little bias for much less noise.
    Returns (annualized covariance, shrinkage intensity in [0, 1])."""
    x = rets.dropna().values
    n, p = x.shape
    x = x - x.mean(axis=0)
    s = x.T @ x / n
    mu = np.trace(s) / p
    target = mu * np.eye(p)
    d2 = np.sum((s - target) ** 2)
    b2_bar = sum(np.sum((np.outer(r, r) - s) ** 2) for r in x) / n**2
    b2 = min(b2_bar, d2)
    delta = 0.0 if d2 == 0 else b2 / d2
    shrunk = delta * target + (1 - delta) * s
    cols = rets.columns
    return pd.DataFrame(shrunk * TRADING_DAYS, index=cols, columns=cols), float(delta)


@dataclass
class FactorModel:
    """Statistical factor model: r = B f + e.

    Cov = B F Bᵀ + D, where F is factor covariance and D is diagonal specific risk.
    Estimating k factors instead of a full p×p matrix is what makes large
    universes tractable."""
    loadings: pd.DataFrame          # p × k
    factor_cov: pd.DataFrame        # k × k (annualized)
    specific_var: pd.Series         # p (annualized)
    explained: np.ndarray           # variance share per factor

    def cov(self) -> pd.DataFrame:
        b = self.loadings.values
        c = b @ self.factor_cov.values @ b.T + np.diag(self.specific_var.values)
        idx = self.loadings.index
        return pd.DataFrame(c, index=idx, columns=idx)

    def decompose(self, w: pd.Series) -> dict[str, float]:
        w = w.reindex(self.loadings.index).fillna(0).values
        exp = self.loadings.values.T @ w
        factor = float(exp @ self.factor_cov.values @ exp)
        specific = float((w**2) @ self.specific_var.values)
        return {"factor_var": factor, "specific_var": specific,
                "factor_share": factor / (factor + specific) if factor + specific else 0.0}


def pca_factor_model(rets: pd.DataFrame, k: int = 3) -> FactorModel:
    x = rets.dropna()
    xc = x - x.mean()
    cov = np.cov(xc.values, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = min(k, x.shape[1] - 1) if x.shape[1] > 1 else 1
    b = vecs[:, :k]
    f = xc.values @ b
    resid = xc.values - f @ b.T
    names = [f"PC{i+1}" for i in range(k)]
    return FactorModel(
        loadings=pd.DataFrame(b, index=x.columns, columns=names),
        factor_cov=pd.DataFrame(np.cov(f, rowvar=False).reshape(k, k) * TRADING_DAYS, index=names, columns=names),
        specific_var=pd.Series(resid.var(axis=0, ddof=1) * TRADING_DAYS, index=x.columns),
        explained=vals[:k] / vals.sum(),
    )


COV_MODELS = {
    "sample": sample_cov,
    "ewma": ewma_cov,
    "ledoit_wolf": lambda r: ledoit_wolf_cov(r)[0],
    "pca": lambda r: pca_factor_model(r).cov(),
}


# ------------------------------------------------------------ portfolio risk metrics

def portfolio_vol(w: pd.Series, cov: pd.DataFrame) -> float:
    w = w.reindex(cov.index).fillna(0).values
    return float(np.sqrt(w @ cov.values @ w))


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of total portfolio variance coming from each holding (sums to 1)."""
    wv = w.reindex(cov.index).fillna(0).values
    var = wv @ cov.values @ wv
    rc = wv * (cov.values @ wv) / var if var > 0 else np.zeros_like(wv)
    return pd.Series(rc, index=cov.index)


def historical_var(port_rets: pd.Series, level: float = 0.95) -> float:
    """Daily loss not exceeded on `level` of days (positive number = loss)."""
    return float(-np.quantile(port_rets.dropna(), 1 - level))


def historical_cvar(port_rets: pd.Series, level: float = 0.95) -> float:
    """Average loss on the worst (1 - level) of days. Also called expected shortfall."""
    r = port_rets.dropna()
    cutoff = np.quantile(r, 1 - level)
    return float(-r[r <= cutoff].mean())


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())
