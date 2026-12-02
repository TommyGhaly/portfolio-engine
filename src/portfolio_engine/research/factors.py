"""Factor exposure: which broad forces your holdings move with.

Factors are built from liquid ETFs so they can be downloaded like any price:

  Market       SPY                        the stock market as a whole
  Size         IWM − SPY                  small companies vs. large
  Value        IWD − IWF                  cheap "value" stocks vs. "growth" stocks
  Momentum     MTUM − SPY                 recent winners
  Quality      QUAL − SPY                 profitable, stable companies
  Rates        IEF                        bond prices (up when interest rates fall)
  Commodities  DBC                        oil, metals, crops
  Gold         GLD
  US dollar    UUP

Style spreads are first stripped of their own market sensitivity, so the Market
loading equals your beta and every other loading is a tilt *on top of* the market.
Low volatility and big-tech spreads were left out on purpose: they move ~0.8 with
Value, and overlapping factors give unstable, misleading loadings.

Returns-based style analysis (Sharpe, 1992) answers a second question: which mix
of sector funds would have tracked your returns most closely?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252

# name: (long leg, short leg or None, what a positive loading means, what a negative loading means)
FACTORS: dict[str, tuple[str, str | None, str, str]] = {
    "Market": ("SPY", None, "moves with the stock market", "moves against the stock market"),
    "Size": ("IWM", "SPY", "tilted toward small companies", "tilted toward large companies"),
    "Value": ("IWD", "IWF", "tilted toward cheap 'value' stocks", "tilted toward 'growth' stocks"),
    "Momentum": ("MTUM", "SPY", "tilted toward recent winners", "tilted away from recent winners"),
    "Quality": ("QUAL", "SPY", "tilted toward profitable, stable companies",
                "tilted away from profitable, stable companies"),
    "Rates": ("IEF", None, "gains when interest rates fall (like bonds)",
              "hurt when interest rates fall"),
    "Commodities": ("DBC", None, "moves with commodity prices", "moves against commodity prices"),
    "Gold": ("GLD", None, "moves with gold", "moves against gold"),
    "US dollar": ("UUP", None, "gains when the dollar strengthens", "gains when the dollar weakens"),
}
SECTORS = {
    "XLK": "Technology", "XLC": "Communication", "XLY": "Consumer discretionary",
    "XLP": "Consumer staples", "XLV": "Health care", "XLF": "Financials", "XLI": "Industrials",
    "XLE": "Energy", "XLB": "Materials", "XLU": "Utilities", "XLRE": "Real estate",
    "IEF": "Bonds (Treasuries)", "GLD": "Gold", "DBC": "Commodities",
}
# An exposure is "heavy" when it's statistically clear (|t| ≥ 2) AND it adds at least this
# much yearly swing (loading × the factor's own volatility). A big loading on a factor that
# barely moves matters less than a modest loading on one that swings a lot.
HEAVY_SWING = 0.025          # 2.5 percentage points of yearly volatility
MARKET_BAND = 0.10           # market loading more than 0.10 away from 1.0


def factor_tickers() -> list[str]:
    out = []
    for long, short, *_ in FACTORS.values():
        out += [long] + ([short] if short else [])
    return list(dict.fromkeys(out))


def factor_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily factor returns from ETF prices; style spreads made market-neutral."""
    r = prices.pct_change()
    f = {}
    for name, (long, short, *_) in FACTORS.items():
        if long in r and (short is None or short in r):
            f[name] = r[long] - (r[short] if short else 0.0)
    f = pd.DataFrame(f).dropna()
    m = f["Market"]
    for name in f.columns:
        if name != "Market" and FACTORS[name][1] is not None:       # spreads only
            beta = np.cov(f[name], m)[0, 1] / m.var()
            f[name] = f[name] - beta * m
    return f


def _ols(y: pd.Series, X: pd.DataFrame):
    Xc = np.column_stack([np.ones(len(X)), X.values])
    coef, *_ = np.linalg.lstsq(Xc, y.values, rcond=None)
    resid = y.values - Xc @ coef
    dof = max(1, len(y) - Xc.shape[1])
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(Xc.T @ Xc)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean())) if y.var() > 0 else 0.0
    return coef, se, resid, float(r2)


@dataclass
class FactorExposure:
    loadings: pd.DataFrame          # factor: loading, t-stat, risk share, heavy?, meaning
    by_holding: pd.DataFrame        # holding × factor loadings
    r2: float                       # share of daily variance the factors explain
    specific_share: float           # the rest: company-specific risk
    alpha_annual: float             # return not explained by the factors (noisy!)
    days: int
    alpha_t: float = float("nan")           # t-stat of that alpha (|t| < 2: indistinguishable from 0)
    residual_vol: float = float("nan")      # yearly volatility of what the factors don't explain
    appraisal_ratio: float = float("nan")   # alpha / residual vol: the factor-adjusted info ratio


def factor_exposure(port: pd.Series, holdings: pd.DataFrame, factors: pd.DataFrame) -> FactorExposure:
    """Regress daily portfolio (and each holding's) returns on the factors."""
    df = pd.concat([port.rename("_p"), factors], axis=1).dropna()
    y, X = df["_p"], df[factors.columns]
    coef, se, resid, r2 = _ols(y, X)
    b = pd.Series(coef[1:], index=X.columns)
    t = pd.Series(coef[1:] / np.where(se[1:] > 0, se[1:], np.nan), index=X.columns)

    cov_f = X.cov().values
    var_p = float(y.var())
    contrib = b.values * (cov_f @ b.values) / var_p if var_p > 0 else np.zeros(len(b))
    rows = []
    for name in X.columns:
        load = float(b[name])
        swing = load * float(X[name].std() * np.sqrt(TRADING_DAYS))
        if name == "Market":
            heavy = bool(abs(load - 1.0) >= MARKET_BAND or abs(swing) >= 0.10)
        else:
            heavy = bool(abs(t[name]) >= 2 and abs(swing) >= HEAVY_SWING)
        pos, neg = FACTORS[name][2], FACTORS[name][3]
        if name == "Market":
            meaning = (f"moves about {load:.2f}× the stock market"
                       + (" (amplified)" if load > 1.05 else " (dampened)" if load < 0.95 else ""))
        else:
            meaning = pos if load > 0 else neg
        rows.append({"factor": name, "loading": load, "t-stat": float(t[name]),
                     "yearly swing": swing,
                     "risk share": float(contrib[list(X.columns).index(name)]),
                     "heavy": heavy, "meaning": meaning})
    loadings = pd.DataFrame(rows)

    by = {}
    for col in holdings.columns:
        d = pd.concat([holdings[col].rename("_h"), factors], axis=1).dropna()
        if len(d) > 60:
            c, *_ = _ols(d["_h"], d[factors.columns])
            by[col] = pd.Series(c[1:], index=factors.columns)
    alpha = float(coef[0] * TRADING_DAYS)
    res_vol = float(np.std(resid, ddof=X.shape[1] + 1) * np.sqrt(TRADING_DAYS))
    return FactorExposure(loadings, pd.DataFrame(by).T, r2, 1 - r2, alpha, len(y),
                          alpha_t=float(coef[0] / se[0]) if se[0] > 0 else float("nan"),
                          residual_vol=res_vol,
                          appraisal_ratio=alpha / res_vol if res_vol > 0 else float("nan"))


def style_analysis(port: pd.Series, sector_returns: pd.DataFrame) -> tuple[pd.Series, float]:
    """Which long-only mix of sector funds (weights ≥ 0, summing to 1) best tracked `port`?
    Returns (weights, R²). Uses weekly returns to smooth out daily timing noise."""
    df = pd.concat([port.rename("_p"), sector_returns], axis=1).dropna()
    wk = (1 + df).resample("W-FRI").prod() - 1
    y, X = wk["_p"].values, wk[sector_returns.columns].values
    n = X.shape[1]

    def err(w):
        e = y - X @ w
        return e @ e

    res = minimize(err, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = pd.Series(np.clip(res.x, 0, None), index=sector_returns.columns)
    w = w / w.sum()
    fit = X @ w.values
    r2 = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum() if y.var() > 0 else 0.0
    return w.sort_values(ascending=False), float(r2)
