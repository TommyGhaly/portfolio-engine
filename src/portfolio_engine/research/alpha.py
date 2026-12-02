"""Alpha signals: cross-sectional scores where higher = expected to outperform.

Every signal at date t uses only prices up to and including t. The backtester
then trades on the NEXT bar, so there is no look-ahead.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

Signal = Callable[[pd.DataFrame], pd.DataFrame]


def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Classic 12-1 momentum: return over the last year excluding the most recent month."""
    return prices.shift(skip) / prices.shift(lookback) - 1


def reversal(prices: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
    """Short-term reversal: last month's losers tend to bounce."""
    return -(prices / prices.shift(lookback) - 1)


def low_volatility(prices: pd.DataFrame, lookback: int = 63) -> pd.DataFrame:
    """Lower realized volatility scores higher."""
    return -prices.pct_change(fill_method=None).rolling(lookback).std()


def trend(prices: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
    """Distance of the fast moving average above the slow one."""
    return prices.rolling(fast).mean() / prices.rolling(slow).mean() - 1


SIGNALS: dict[str, Signal] = {
    "momentum": momentum, "reversal": reversal, "low_vol": low_volatility, "trend": trend,
}


def zscore(scores: pd.DataFrame, winsor: float = 3.0) -> pd.DataFrame:
    """Cross-sectional z-score per date, clipped so one outlier can't dominate."""
    mu = scores.mean(axis=1)
    sd = scores.std(axis=1).replace(0, np.nan)
    return scores.sub(mu, axis=0).div(sd, axis=0).clip(-winsor, winsor)


def combine(prices: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Blend several z-scored signals into one composite alpha."""
    total = sum(abs(w) for w in weights.values()) or 1.0
    parts = [zscore(SIGNALS[name](prices)) * (w / total) for name, w in weights.items()]
    return sum(parts).where(sum(p.notna() for p in parts) > 0)


def information_coefficient(signal: pd.DataFrame, prices: pd.DataFrame, horizon: int = 21) -> pd.Series:
    """Spearman rank correlation between today's signal and the next `horizon` days' returns.

    The main way to judge whether a signal predicts anything, separate from how it's traded."""
    fwd = prices.shift(-horizon) / prices - 1
    ic = {}
    for dt in signal.index:
        s, f = signal.loc[dt], fwd.loc[dt]
        ok = s.notna() & f.notna()
        if ok.sum() >= 3:
            ic[dt] = s[ok].rank().corr(f[ok].rank())
    return pd.Series(ic, dtype=float)


def ic_summary(ic: pd.Series, overlap: int = 1) -> dict[str, float]:
    """Mean IC, IC IR (mean / std: how steady the IC is), hit rate and a t-stat.

    `overlap` is how many consecutive IC readings share the same forward days (e.g.
    weekly readings of a 4-week-ahead return overlap 4x). Overlapping readings aren't
    independent, so the t-stat uses n / overlap observations instead of n."""
    ic = ic.dropna()
    if ic.empty:
        return {"mean_ic": float("nan"), "ic_ir": float("nan"), "t_stat": float("nan"),
                "hit_rate": float("nan"), "n": 0}
    sd = ic.std()
    ic_ir = float(ic.mean() / sd) if sd else float("nan")
    return {"mean_ic": float(ic.mean()), "ic_ir": ic_ir,
            "t_stat": ic_ir * float(np.sqrt(len(ic) / max(1, overlap))),
            "hit_rate": float((ic > 0).mean()), "n": int(len(ic))}


def fundamental_law_ir(ic: float, n_assets: int, bets_per_year: float) -> float:
    """Grinold's fundamental law of active management: IR ≈ IC × √breadth.

    Breadth = independent bets per year = assets × rebalances per year. It's an upper
    bound: it assumes the bets are independent and the portfolio can act on every one
    (no long-only cap, no costs), so real IRs come in lower."""
    return float(ic * np.sqrt(max(0, n_assets) * max(0.0, bets_per_year)))


def expected_returns_from_alpha(alpha_row: pd.Series, vol: pd.Series, ic: float = 0.05) -> pd.Series:
    """Grinold's rule of thumb: E[r] ≈ IC × volatility × z-score.

    Turns a unitless score into a return forecast an optimizer can use, and keeps
    it small, which matches how weak real signals are."""
    return (ic * vol * alpha_row).fillna(0.0)
