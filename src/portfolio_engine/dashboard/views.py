"""Data for the dashboard, kept free of Streamlit so it can be unit-tested.

Every function here is read-only: it computes tables from prices, from a
broker snapshot over a read-only connection, or from the local ledger file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..engine import compute_drift, investable_cash, plan_trades
from ..guardrails import HALT_FILE, GuardrailError, check_orders
from ..ledger import Ledger
from ..models import Snapshot
from ..research import alpha as A
from ..research.backtest import make_strategy, run_backtest
from ..research.data import returns
from ..research.optimize import NEEDS_MU
from ..research.risk import (COV_MODELS, historical_cvar, historical_var, max_drawdown,
                             portfolio_vol, risk_contributions)
from ..research.simulate import simulate


# ------------------------------------------------------------------ research

@dataclass
class ResearchView:
    equity: pd.DataFrame            # date × method, growth of $1
    stats: pd.DataFrame             # method × metric
    weights: dict[str, pd.DataFrame]    # method -> rebalance date × ticker
    drawdown: pd.DataFrame          # date × method


def research_view(prices: pd.DataFrame, methods: list[str], *, cov_model: str = "ledoit_wolf",
                  max_weight: float = 1.0, lookback: int = 252, rebalance: str = "M",
                  cost_bps: float = 5.0, alpha_weights: dict[str, float] | None = None) -> ResearchView:
    eq, st, wt = {}, {}, {}
    for m in methods:
        res = run_backtest(prices, make_strategy(m, cov_model=cov_model, max_weight=max_weight,
                                                 alpha_weights=alpha_weights),
                           name=m, lookback=lookback, rebalance=rebalance, cost_bps=cost_bps)
        eq[m], st[m], wt[m] = res.equity, res.stats, res.weights
    equity = pd.DataFrame(eq)
    return ResearchView(equity, pd.DataFrame(st).T, wt, equity / equity.cummax() - 1)


def current_allocation(prices: pd.DataFrame, method: str, *, cov_model: str = "ledoit_wolf",
                       max_weight: float = 1.0, lookback: int = 756,
                       alpha_weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Weights the method would choose today, with each holding's share of risk."""
    window = prices.iloc[-(lookback + 1):]
    w = make_strategy(method, cov_model=cov_model, max_weight=max_weight,
                      alpha_weights=alpha_weights)(window)
    cov = COV_MODELS[cov_model](returns(window).dropna())
    out = pd.DataFrame({"weight": w, "risk_share": risk_contributions(w, cov)})
    out.attrs["vol"] = portfolio_vol(w, cov)
    out.attrs["uses_forecasts"] = method in NEEDS_MU
    return out


def simulation_bands(prices: pd.DataFrame, weights: pd.Series, *, years: int, initial: float,
                     monthly: float, n_paths: int, engine: str) -> tuple[pd.DataFrame, dict]:
    """Percentile bands of wealth by month, plus the summary numbers."""
    res = simulate(prices, weights, years=years, initial=initial, monthly=monthly,
                   n_paths=n_paths, method=engine)
    qs = {f"p{q}": np.percentile(res.paths, q, axis=0) for q in (5, 25, 50, 75, 95)}
    bands = pd.DataFrame(qs)
    bands["contributed"] = res.contributed
    bands.index.name = "month"
    return bands, res.summary()


def signal_quality(prices: pd.DataFrame, horizon: int = 21, window: int = 63,
                   step: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling information coefficient per signal, and a summary table.

    Sampled every `step` days to keep it fast; IC needs at least 3 assets."""
    sampled = prices.iloc[::step]
    roll, summ = {}, {}
    for name, fn in A.SIGNALS.items():
        sig = fn(prices).reindex(sampled.index)
        ic = A.information_coefficient(sig, prices.reindex(sampled.index).ffill(),
                                       horizon=max(1, horizon // step))
        roll[name] = ic.rolling(max(2, window // step)).mean()
        summ[name] = A.ic_summary(ic)
    return pd.DataFrame(roll), pd.DataFrame(summ).T


# ------------------------------------------------------------------ account

@dataclass
class AccountView:
    cash: float
    investable: float
    drift: pd.DataFrame             # per target: target %, current %, value, gap
    untargeted: pd.DataFrame        # holdings not in config
    next_orders: pd.DataFrame
    guardrail_msg: str              # "" when the next plan would pass
    halted: bool


def account_view(cfg: Config, snap: Snapshot, halt_file: Path = HALT_FILE) -> AccountView:
    inv = investable_cash(snap, cfg.cash_buffer_usd)
    rows = compute_drift(snap, cfg.targets, inv)
    base = sum(d.current_value for d in rows) + inv
    drift = pd.DataFrame([{
        "symbol": d.symbol, "target %": d.weight * 100,
        "current %": (d.current_value / base * 100) if base else 0.0,
        "value $": d.current_value, "target $": d.target_value, "gap $": d.gap,
    } for d in rows])

    targeted = {t.instrument.key for t in cfg.targets}
    untargeted = pd.DataFrame([{"symbol": p.instrument.symbol, "type": p.instrument.asset_type.value,
                                "quantity": p.quantity, "value $": p.value}
                               for k, p in snap.positions.items() if k not in targeted])

    orders = plan_trades(snap, cfg.targets, mode=cfg.mode, fractional=cfg.fractional,
                         min_trade_usd=cfg.min_trade_usd, cash_buffer_usd=cfg.cash_buffer_usd)
    next_orders = pd.DataFrame([{"side": o.side.value, "symbol": o.instrument.symbol,
                                 "type": o.instrument.asset_type.value, "quantity": o.quantity,
                                 "est price": o.est_price, "est $": o.est_value, "why": o.reason}
                                for o in orders])
    msg = ""
    if orders:
        try:
            check_orders(orders, cfg.guardrails)
        except GuardrailError as e:
            msg = str(e)
    return AccountView(snap.cash, inv, drift, untargeted, next_orders, msg, halt_file.exists())


def ledger_view(path: str | Path = "logs/ledger.jsonl") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(runs, fills) from the append-only ledger."""
    recs = Ledger(path).records() if Path(path).exists() else []
    runs = pd.DataFrame([{"time": r["ts"], "event": r["event"], "plan": r.get("fingerprint", ""),
                          "orders": len(r.get("orders", []))}
                         for r in recs if r["event"].startswith("run_")])
    fills = pd.DataFrame([{"time": r["ts"], "plan": r["fingerprint"], "order": r["order"],
                           "status": r["status"], "filled": r["filled"], "avg price": r["avg_price"]}
                          for r in recs if r["event"] == "order_result"])
    return runs, fills


# ------------------------------------------------------------------ holdings risk

MIN_HISTORY = 126          # ~6 months of daily returns before a holding's risk is trusted


@dataclass
class HoldingsRisk:
    total_value: float              # holdings + cash
    cash: float
    measured_value: float           # holdings that have price history
    table: pd.DataFrame             # per holding: value, weight, vol, beta, risk share, ...
    corr: pd.DataFrame              # correlation of daily returns
    stats: dict                     # portfolio-level numbers (see holdings_risk)
    excluded: pd.DataFrame          # holdings left out of the risk math, with the reason
    growth: pd.DataFrame            # growth of $1: today's mix vs the benchmark
    benchmark: str


def _price_symbol(inst) -> str:
    from ..brokers.manual import yahoo_symbol
    return yahoo_symbol(inst)


def holdings_symbols(snap: Snapshot) -> list[str]:
    return [_price_symbol(p.instrument) for p in snap.positions.values()]


def holdings_risk(snap: Snapshot, prices: pd.DataFrame, *, benchmark: str = "SPY",
                  lookback: int = 756, level: float = 0.95) -> HoldingsRisk:
    """Risk of the account as it stands today, holding today's weights fixed.

    `prices` holds daily closes for the holdings and the benchmark (columns are
    Yahoo symbols). Weights are each holding's dollar value over the measured
    holdings. Cash counts as a zero-risk asset in the "with cash" numbers."""
    if benchmark not in prices.columns:
        raise ValueError(f"no price history for benchmark {benchmark}")
    # Align on the benchmark's trading days; crypto's weekend closes are folded in by ffill.
    px = prices.loc[prices[benchmark].notna()].ffill().iloc[-(lookback + 1):]
    rets = px.pct_change().iloc[1:]

    rows, excluded = [], []
    for key, p in snap.positions.items():
        sym = _price_symbol(p.instrument)
        if p.value <= 0:
            excluded.append({"symbol": p.instrument.symbol, "value $": p.value, "reason": "no current price"})
        elif sym not in rets.columns or rets[sym].notna().sum() < MIN_HISTORY:
            n = 0 if sym not in rets.columns else int(rets[sym].notna().sum())
            excluded.append({"symbol": p.instrument.symbol, "value $": p.value,
                             "reason": "no public price history" if n == 0 else f"only {n} days of history"})
        else:
            rows.append((p.instrument.symbol, sym, p.value))
    if not rows:
        raise ValueError("none of the holdings has enough price history to measure")

    names = [r[0] for r in rows]
    r = rets[[r[1] for r in rows]].copy()
    r.columns = names
    r = r.dropna()
    b = rets[benchmark].loc[r.index]
    values = pd.Series([v for *_, v in rows], index=names)
    w = values / values.sum()

    # Plain sample covariance: with ~750 days and a handful of holdings it's well estimated,
    # and unlike shrinkage it leaves each holding's own volatility undistorted.
    cov = COV_MODELS["sample"](r)
    vol = portfolio_vol(w, cov)
    var_b = float(b.var() * 252)
    betas = pd.Series({n: float(np.cov(r[n], b)[0, 1] * 252 / var_b) for n in names})
    beta = float(w @ betas)
    port = r @ w
    systematic = min(1.0, beta**2 * var_b / vol**2) if vol > 0 else 0.0
    measured = float(values.sum())
    total = measured + snap.cash + sum(e["value $"] for e in excluded)
    # Cash is the only thing treated as riskless; unmeasured holdings are reported, not assumed safe.
    invested_share = measured / (measured + snap.cash) if measured + snap.cash else 0.0
    growth = pd.DataFrame({"Your holdings": (1 + port).cumprod(), benchmark: (1 + b).cumprod()})

    table = pd.DataFrame({
        "value $": values, "weight": w, "annual vol": np.sqrt(np.diag(cov.values)),
        f"beta to {benchmark}": betas, f"corr to {benchmark}": r.corrwith(b),
        "risk share": risk_contributions(w, cov),
    }).sort_values("risk share", ascending=False)
    table.index.name = "symbol"

    stats = {
        "annual vol": vol,
        "beta": beta,
        "benchmark vol": float(np.sqrt(var_b)),
        "corr to benchmark": float(port.corr(b)),
        "systematic share": systematic,          # share of variance explained by the market
        "var_1d": historical_var(port, level),   # fraction of measured holdings
        "cvar_1d": historical_cvar(port, level),
        "max drawdown": max_drawdown((1 + port).cumprod()),
        "benchmark max drawdown": max_drawdown((1 + b).cumprod()),
        "invested share": invested_share,
        "vol with cash": vol * invested_share,
        "beta with cash": beta * invested_share,
        "level": level,
        "start": r.index[0], "end": r.index[-1], "days": len(r),
    }
    return HoldingsRisk(total, snap.cash, measured, table.reset_index(), r.corr(), stats,
                        pd.DataFrame(excluded, columns=["symbol", "value $", "reason"]), growth, benchmark)


def fetch_holdings_prices(symbols: list[str], benchmark: str, start: str) -> tuple[pd.DataFrame, list[str]]:
    """Download what's available; symbols with no data (private companies, typos) are
    returned separately instead of failing the whole view."""
    import contextlib
    import io
    import logging

    from ..research.data import DataError, download
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # we report missing symbols ourselves
    wanted = list(dict.fromkeys([benchmark, *symbols]))
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())   # noqa: E731
    try:
        with quiet():
            return download(wanted, start=start), []
    except DataError:
        pass
    frames, missing = [], []
    for s in wanted:
        try:
            with quiet():
                frames.append(download([s], start=start, retries=1))
        except DataError:
            missing.append(s)
    if benchmark in missing:
        raise DataError(f"could not download the benchmark {benchmark}")
    return pd.concat(frames, axis=1), missing
