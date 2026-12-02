"""Walk-forward backtester.

At each rebalance date t the strategy sees ONLY prices[:t] (a trailing window).
The new weights take effect from the next bar, holdings drift with the market
between rebalances, and every rebalance pays transaction costs on turnover.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import alpha as A
from .data import TRADING_DAYS, returns
from .optimize import NEEDS_MU, OPTIMIZERS
from .risk import COV_MODELS, historical_cvar, historical_var, max_drawdown

Strategy = Callable[[pd.DataFrame], pd.Series]   # price window -> target weights


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    stats: dict = field(default_factory=dict)


def relative_stats(r: pd.Series, bench: pd.Series) -> dict:
    """How a strategy did against a benchmark, from daily returns (risk-free rate taken as 0).

    - Beta: sensitivity to the benchmark (cov / var).
    - Alpha: Jensen's alpha, the yearly return left after beta x benchmark is taken out.
    - Active return: yearly average of (strategy - benchmark).
    - Tracking error: yearly volatility of that difference.
    - Info ratio: active return / tracking error, i.e. a Sharpe ratio measured relative
      to the benchmark instead of relative to cash."""
    df = pd.DataFrame({"r": r, "b": bench.reindex(r.index)}).dropna()
    if len(df) <= 20 or df["b"].var() <= 0:
        return {}
    beta = float(np.cov(df["r"], df["b"])[0, 1] / df["b"].var())
    active = df["r"] - df["b"]
    te = float(active.std() * np.sqrt(TRADING_DAYS))
    act = float(active.mean() * TRADING_DAYS)
    return {
        "Beta": beta,
        "Alpha": float((df["r"] - beta * df["b"]).mean() * TRADING_DAYS),
        "Active return": act,
        "Tracking error": te,
        "Info ratio": act / te if te > 0 else np.nan,
    }


def performance_stats(r: pd.Series, turnover: pd.Series | None = None,
                      benchmark: pd.Series | None = None) -> dict:
    """Absolute stats (Sharpe, Sortino, Calmar, ...) and, with `benchmark` daily returns,
    the relative ones from `relative_stats` (beta, alpha, tracking error, info ratio)."""
    r = r.dropna()
    if r.empty:
        return {}
    eq = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(TRADING_DAYS)
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    mdd = max_drawdown(eq)
    out = {
        "CAGR": cagr, "Vol": vol,
        "Sharpe": r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan,
        "Sortino": r.mean() * TRADING_DAYS / downside if downside > 0 else np.nan,
        "MaxDD": mdd, "Calmar": cagr / -mdd if mdd < 0 else np.nan,
        "VaR95": historical_var(r), "CVaR95": historical_cvar(r),
    }
    if turnover is not None and len(turnover):
        out["Turnover/yr"] = turnover.sum() / years if years > 0 else np.nan
    if benchmark is not None:
        out |= relative_stats(r, benchmark)
    return out


def rebalance_dates(index: pd.DatetimeIndex, freq: str, start_pos: int) -> set:
    idx = index[start_pos:]
    if freq == "D":
        return set(idx)
    period = {"W": "W", "M": "M", "Q": "Q"}[freq]
    s = pd.Series(idx, index=idx)
    return set(s.groupby(idx.to_period(period)).max())


def run_backtest(prices: pd.DataFrame, strategy: Strategy, *, name: str = "strategy",
                 lookback: int = 252, rebalance: str = "M", cost_bps: float = 5.0,
                 benchmark: str | None = None) -> BacktestResult:
    """`benchmark` names a column of `prices` (e.g. "SPY") to measure beta, alpha,
    tracking error and info ratio against; ignored if it isn't in the data."""
    prices = prices.dropna(how="all")
    rets = returns(prices).fillna(0.0)
    dates = rets.index
    rebal = rebalance_dates(dates, rebalance, lookback)

    w = pd.Series(0.0, index=prices.columns)
    port, wts, turns = [], {}, {}
    pending_cost = 0.0
    for i, dt in enumerate(dates):
        r_today = rets.loc[dt]
        if i >= lookback:
            pr = float((w * r_today).sum()) - pending_cost
            pending_cost = 0.0
            port.append((dt, pr))
            grown = w * (1 + r_today)                      # drift with the market
            w = grown / grown.sum() if grown.sum() > 0 else w
        if dt in rebal:
            window = prices.loc[:dt].iloc[-(lookback + 1):]   # data known at today's close
            target = strategy(window).reindex(prices.columns).fillna(0.0)
            if target.sum() > 0:
                target = target / target.sum()
                t = float((target - w).abs().sum())
                turns[dt] = t
                pending_cost = t * cost_bps / 1e4             # paid on the next bar
                w = target
                wts[dt] = target
    r = pd.Series(dict(port), dtype=float)
    turnover = pd.Series(turns, dtype=float)
    return BacktestResult(name, (1 + r).cumprod(), r, pd.DataFrame(wts).T, turnover,
                          performance_stats(r, turnover, _bench(rets, benchmark)))


def _bench(rets: pd.DataFrame, benchmark: str | None) -> pd.Series | None:
    return rets[benchmark] if benchmark and benchmark in rets.columns else None


# ------------------------------------------------------------ never-sell (buy-only) backtest

@dataclass
class BuyOnlyResult:
    name: str
    equity: pd.Series           # time-weighted growth of $1: performance with contributions stripped out
    daily_returns: pd.Series
    value: pd.Series            # account value in dollars, contributions included
    contributed: pd.Series      # cumulative dollars put in
    weights: pd.DataFrame       # actual holdings weights after each contribution
    drift: pd.Series            # biggest gap between actual and target weight after each contribution
    stats: dict = field(default_factory=dict)


def run_buy_only(prices: pd.DataFrame, strategy: Strategy, *, start_weights: pd.Series,
                 start_value: float, contribution: float, name: str = "strategy",
                 lookback: int = 252, every: str = "M", cost_bps: float = 5.0,
                 benchmark: str | None = None) -> BuyOnlyResult:
    """Never sell. Start from `start_weights` (e.g. what you hold today) worth `start_value`,
    then at the end of every period add `contribution`, sent to the holdings furthest
    below the strategy's target. Nothing is ever sold, so the mix only moves as fast as
    new money (and market drift) allows.

    The strategy sees only past prices at each contribution, same as run_backtest.
    Performance is time-weighted (so contributions don't count as returns); the dollar
    account value is reported separately."""
    prices = prices.dropna(how="all")
    rets = returns(prices).fillna(0.0)
    dates = rets.index
    cols = prices.columns
    contrib_days = rebalance_dates(dates, every, lookback)
    sw = start_weights.reindex(cols).fillna(0.0).clip(lower=0)
    sw = sw / sw.sum() if sw.sum() > 0 else pd.Series(1 / len(cols), index=cols)
    fee = cost_bps / 1e4

    vals = None
    put_in = 0.0
    twr, value, contributed, wts, drift = {}, {}, {}, {}, {}
    for i, dt in enumerate(dates):
        if i < lookback:
            continue
        if vals is None:                                   # day one: buy the starting mix
            vals = sw * start_value * (1 - fee)
            put_in = start_value
        else:
            before = vals.sum()
            vals = vals * (1 + rets.loc[dt])
            twr[dt] = vals.sum() / before - 1 if before > 0 else 0.0
        if dt in contrib_days and contribution > 0 and put_in > 0 and dt != dates[lookback]:
            window = prices.loc[:dt].iloc[-(lookback + 1):]
            target = strategy(window).reindex(cols).fillna(0.0).clip(lower=0)
            target = target / target.sum() if target.sum() > 0 else sw
            total = vals.sum() + contribution
            gap = (target * total - vals).clip(lower=0)
            # same rule as the live engine: each underweight gets a share in proportion to its gap
            buy = gap * min(1.0, contribution / gap.sum()) if gap.sum() > 0 else target * 0
            buy = buy + target * (contribution - buy.sum())     # any remainder follows the target
            vals = vals + buy * (1 - fee)
            put_in += contribution
            w_now = vals / vals.sum()
            wts[dt] = w_now
            drift[dt] = float((w_now - target).abs().max())
        value[dt] = float(vals.sum())
        contributed[dt] = put_in
    r = pd.Series(twr, dtype=float)
    return BuyOnlyResult(name, (1 + r).cumprod(), r, pd.Series(value), pd.Series(contributed),
                         pd.DataFrame(wts).T, pd.Series(drift, dtype=float),
                         performance_stats(r, benchmark=_bench(rets, benchmark)))


# ------------------------------------------------------------ ready-made strategies

def make_strategy(method: str = "hrp", cov_model: str = "ledoit_wolf", max_weight: float = 1.0,
                  alpha_weights: dict[str, float] | None = None, ic: float = 0.05) -> Strategy:
    """Build a window -> weights function from an optimizer + risk model (+ optional alpha)."""
    opt = OPTIMIZERS[method]
    cov_fn = COV_MODELS[cov_model]
    alpha_weights = alpha_weights or {"momentum": 1.0}

    def strategy(window: pd.DataFrame) -> pd.Series:
        live = window.columns[window.iloc[-1].notna() & (window.notna().mean() > 0.9)]
        win = window[live].ffill()
        r = returns(win).dropna()
        if len(r) < 20 or len(live) == 0:
            return pd.Series(dtype=float)
        cov = cov_fn(r)
        kwargs = {"max_weight": max_weight}
        if method in NEEDS_MU:
            z = A.combine(win, alpha_weights).iloc[-1]
            vol = pd.Series(np.sqrt(np.diag(cov.values)), index=cov.index)
            kwargs["mu"] = A.expected_returns_from_alpha(z.reindex(cov.index), vol, ic)
        return opt(cov, **kwargs)

    return strategy


def compare(prices: pd.DataFrame, methods: list[str], **kw) -> pd.DataFrame:
    """Run several optimizers on the same data and return a stats table."""
    rows = {}
    bt_kw = {k: kw.pop(k) for k in ("lookback", "rebalance", "cost_bps", "benchmark") if k in kw}
    for m in methods:
        res = run_backtest(prices, make_strategy(m, **kw), name=m, **bt_kw)
        rows[m] = res.stats
    return pd.DataFrame(rows).T
