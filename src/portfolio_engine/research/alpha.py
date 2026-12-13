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


def combine(prices: pd.DataFrame, weights: dict[str, float], winsor: float = 3.0) -> pd.DataFrame:
    """Blend several z-scored signals into one composite alpha."""
    total = sum(abs(w) for w in weights.values()) or 1.0
    parts = [zscore(SIGNALS[name](prices), winsor) * (w / total) for name, w in weights.items()]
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


# ------------------------------------------------------------------ forecasts for a whole universe

def measured_ic(prices: pd.DataFrame, weights: dict[str, float], horizon: int = 21,
                step: int = 5) -> dict[str, float]:
    """How well the composite signal has ranked THIS universe in the past.

    Sampled every `step` days for speed; the t-stat accounts for overlapping horizons."""
    sampled_idx = prices.index[::step]
    sig = combine(prices, weights).reindex(sampled_idx)
    h = max(1, horizon // step)
    ic = information_coefficient(sig, prices.reindex(sampled_idx), horizon=h)
    return ic_summary(ic, overlap=h)


def forecast_table(prices: pd.DataFrame, weights: dict[str, float], horizon: int = 21,
                   ic: float | None = None, min_history: int = 260) -> tuple[pd.DataFrame, dict]:
    """Rank every stock in `prices` on today's composite signal and turn the rank into a
    forecast of its return RELATIVE to the universe over the next `horizon` trading days.

    Forecast = IC × (volatility over the horizon) × z-score  (Grinold's rule).
    If `ic` is None it is measured from this universe's own history and floored at 0:
    a signal that hasn't worked here gets forecasts of ~0 instead of confident noise.

    Ranked by the capped score, ties broken by the uncapped `raw_score`.
    Returns (table, info). Stocks with less than `min_history` days of prices are left
    out, since 12-1 momentum and the 200-day trend need about a year to be defined."""
    enough = prices.notna().sum() >= min_history
    px = prices.loc[:, enough].ffill()
    info = {"universe": int(prices.shape[1]), "scored": 0, "dropped_short_history": int((~enough).sum()),
            "horizon": horizon, "asof": px.index[-1] if len(px) else None}
    if px.shape[1] < 3:
        return pd.DataFrame(), info

    if ic is None:
        q = measured_ic(px, weights, horizon)
        info.update({f"hist_{k}": v for k, v in q.items()})
        ic = max(0.0, q["mean_ic"]) if np.isfinite(q["mean_ic"]) else 0.0
    info["ic_used"] = float(ic)

    parts = {name: zscore(SIGNALS[name](px)).iloc[-1] for name in weights}
    z = combine(px, weights).iloc[-1]
    # Clipping at ±3 keeps one outlier from dominating the blend, but it also ties
    # every extreme stock at exactly +3 / -3. The unclipped blend breaks those ties.
    raw = combine(px, weights, winsor=np.inf).iloc[-1]
    daily_vol = px.pct_change(fill_method=None).iloc[-63:].std()
    horizon_vol = daily_vol * np.sqrt(horizon)

    out = pd.DataFrame({"score": z, "raw_score": raw, **{f"z_{k}": v for k, v in parts.items()},
                        "vol_ann": daily_vol * np.sqrt(252),
                        "forecast": (ic * horizon_vol * z)})
    out = out.dropna(subset=["score"]).sort_values(["score", "raw_score"], ascending=False)
    out.index.name = "symbol"
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.insert(1, "percentile", 1 - (out["rank"] - 1) / max(1, len(out) - 1))
    info["scored"] = int(len(out))
    return out, info
