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
from ..research.backtest import make_strategy, performance_stats, run_backtest, run_buy_only
from ..research.data import returns
from ..research.optimize import NEEDS_MU
from ..research.risk import (COV_MODELS, historical_cvar, historical_var, max_drawdown,
                             portfolio_vol, risk_contributions)
from ..research.simulate import simulate


# ------------------------------------------------------------------ research

BENCHMARK = "SPY"       # beta, alpha, tracking error and info ratio are measured against this when present

@dataclass
class ResearchView:
    equity: pd.DataFrame            # date × method, growth of $1
    stats: pd.DataFrame             # method × metric
    weights: dict[str, pd.DataFrame]    # method -> rebalance date × ticker
    drawdown: pd.DataFrame          # date × method
    value: pd.DataFrame | None = None        # never-sell only: account $ (contributions included)
    contributed: pd.Series | None = None     # never-sell only: cumulative $ put in
    drift: pd.DataFrame | None = None        # never-sell only: max |actual − target| weight


def research_view(prices: pd.DataFrame, methods: list[str], *, cov_model: str = "ledoit_wolf",
                  max_weight: float = 1.0, lookback: int = 252, rebalance: str = "M",
                  cost_bps: float = 5.0, alpha_weights: dict[str, float] | None = None,
                  fixed: dict[str, pd.Series] | None = None) -> ResearchView:
    """`fixed` adds strategies that keep constant weights (e.g. your current mix),
    rebalanced on the same schedule, so they're comparable with the optimizers."""
    eq, st, wt = {}, {}, {}
    for name, w in (fixed or {}).items():
        fw = w.reindex(prices.columns).fillna(0.0)
        res = run_backtest(prices, lambda window, fw=fw: fw / fw.sum(), name=name,
                           lookback=lookback, rebalance=rebalance, cost_bps=cost_bps,
                           benchmark=BENCHMARK)
        eq[name], st[name], wt[name] = res.equity, res.stats, res.weights
    for m in methods:
        res = run_backtest(prices, make_strategy(m, cov_model=cov_model, max_weight=max_weight,
                                                 alpha_weights=alpha_weights),
                           name=m, lookback=lookback, rebalance=rebalance, cost_bps=cost_bps,
                           benchmark=BENCHMARK)
        eq[m], st[m], wt[m] = res.equity, res.stats, res.weights
    equity = pd.DataFrame(eq)
    return ResearchView(equity, pd.DataFrame(st).T, wt, equity / equity.cummax() - 1)


def never_sell_view(prices: pd.DataFrame, methods: list[str], *, start_weights: pd.Series,
                    start_value: float, contribution: float, cov_model: str = "ledoit_wolf",
                    max_weight: float = 1.0, lookback: int = 252, every: str = "M",
                    cost_bps: float = 5.0, alpha_weights: dict[str, float] | None = None,
                    fixed: dict[str, pd.Series] | None = None) -> ResearchView:
    """Every strategy run your way: start from `start_weights`, never sell, and steer only
    with `contribution` dollars each period. Same shape as research_view, plus dollars."""
    eq, st, wt, val, dr = {}, {}, {}, {}, {}
    contributed = None
    strategies = {name: (lambda window, fw=w.reindex(prices.columns).fillna(0.0): fw / fw.sum())
                  for name, w in (fixed or {}).items()}
    strategies |= {m: make_strategy(m, cov_model=cov_model, max_weight=max_weight,
                                    alpha_weights=alpha_weights) for m in methods}
    for name, strat in strategies.items():
        res = run_buy_only(prices, strat, start_weights=start_weights, start_value=start_value,
                           contribution=contribution, name=name, lookback=lookback, every=every,
                           cost_bps=cost_bps, benchmark=BENCHMARK)
        res.stats["Final value"] = float(res.value.iloc[-1])
        res.stats["Avg. drift"] = float(res.drift.mean()) if len(res.drift) else 0.0
        eq[name], st[name], wt[name] = res.equity, res.stats, res.weights
        val[name], dr[name] = res.value, res.drift
        contributed = res.contributed
    equity = pd.DataFrame(eq)
    return ResearchView(equity, pd.DataFrame(st).T, wt, equity / equity.cummax() - 1,
                        pd.DataFrame(val), contributed, pd.DataFrame(dr))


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


def growth_demo(prices: pd.DataFrame, asset: str | pd.Series, benchmark: str, *, initial: float,
                monthly: float) -> pd.DataFrame:
    """Month-by-month replay of investing in `asset` vs `benchmark`.

    `asset` is one ticker, or a Series of weights by ticker (e.g. your holdings' current
    mix). Each dollar put in is split by those weights and buys shares of each holding at
    that day's price; nothing is ever sold or rebalanced, so winners grow into a bigger
    share of the mix, the way an untouched brokerage account does.

    Regular investing (DCA): `initial` on the first month, then `monthly` at the start of
    every month after; gains compound because shares bought earlier keep growing. Lump
    sum: the same total that DCA puts in over the whole period, all invested on day one.
    Returns one row per month (first trading day) plus the last day: values in dollars,
    `*_price_chg` as % change since the start, and `chg:<ticker>` for each holding."""
    w = pd.Series({asset: 1.0}) if isinstance(asset, str) else asset[asset > 0].astype(float)
    if w.empty:
        raise ValueError("Nothing to invest in: every weight is zero.")
    w = w / w.sum()
    px = prices[list(dict.fromkeys([*w.index, benchmark]))].dropna()
    if len(px) < 2:
        raise ValueError("Not enough overlapping price history for these tickers.")
    buy_days = px.groupby(px.index.to_period("M")).head(1).index        # first trading day each month
    rows = buy_days.append(px.index[-1:]).unique()
    add = pd.Series(monthly, index=buy_days)
    add.iloc[0] = initial
    total = add.sum()

    def held(tickers_w: pd.Series) -> tuple[pd.Series, pd.Series]:
        """(DCA value, lump-sum value) of buying `tickers_w` and never selling."""
        dca = sum(((add * wt / px.loc[buy_days, t]).reindex(px.index, fill_value=0.0).cumsum() * px[t])
                  for t, wt in tickers_w.items())
        lump = sum(total * wt / px[t].iloc[0] * px[t] for t, wt in tickers_w.items())
        return dca, lump

    growth = px / px.iloc[0]
    asset_dca, asset_lump = held(w)
    bench_dca, bench_lump = held(pd.Series({benchmark: 1.0}))
    out = pd.DataFrame({
        "contributed": add.reindex(px.index, fill_value=0.0).cumsum(),
        "asset_dca": asset_dca, "bench_dca": bench_dca,
        "asset_lump": asset_lump, "bench_lump": bench_lump,
        "asset_price_chg": (growth[w.index] * w).sum(axis=1) - 1,      # $1 split by weights, held
        "bench_price_chg": growth[benchmark] - 1,
        **{f"chg:{t}": growth[t] - 1 for t in w.index},
    }).loc[rows]
    out.attrs.update(total=float(total), asset=asset if isinstance(asset, str) else "Your holdings",
                     benchmark=benchmark, weights=w)
    return out


@dataclass(frozen=True)
class TaxRates:
    """Marginal rates on realised gains. Short-term (held one year or less) is taxed like wages;
    long-term at the lower capital-gains rate; state tax applies to both. Up to `loss_offset`
    of net loss a year can be deducted against ordinary income, the rest carries forward."""
    ordinary: float = 0.24
    long_term: float = 0.15
    state: float = 0.05
    loss_offset: float = 3000.0

    @property
    def st(self) -> float:
        return self.ordinary + self.state

    @property
    def lt(self) -> float:
        return self.long_term + self.state


def dca_lots(px: pd.Series, *, initial: float, monthly: float) -> pd.DataFrame:
    """One tax lot per monthly buy, matching growth_demo's schedule: `initial` on the first
    trading day, then `monthly` on the first trading day of every month after."""
    px = px.dropna()
    buy_days = px.groupby(px.index.to_period("M")).head(1).index
    cost = pd.Series(monthly, index=buy_days, dtype=float)
    cost.iloc[0] = initial
    cost = cost[cost > 0]
    return pd.DataFrame({"bought": cost.index, "cost": cost.values,
                         "shares": (cost / px.loc[cost.index]).values})


def value_lots(lots: pd.DataFrame, price: float, as_of: pd.Timestamp, rates: TaxRates) -> pd.DataFrame:
    """Each lot's value, gain, holding term and the tax it would cost per dollar raised."""
    out = lots.copy()
    out["value"] = out["shares"] * price
    out["gain"] = out["value"] - out["cost"]
    long = as_of > out["bought"] + pd.DateOffset(years=1)          # held more than one year
    out["term"] = np.where(long, "long", "short")
    out["rate"] = np.where(long, rates.lt, rates.st)
    out["tax_per_dollar"] = np.where(out["value"] > 0, out["rate"] * out["gain"] / out["value"], 0.0)
    out["turns_long"] = out["bought"] + pd.DateOffset(years=1) + pd.Timedelta(days=1)
    return out


def capital_gains_tax(st_gain: float, lt_gain: float, rates: TaxRates) -> dict:
    """US-style netting: short- and long-term are netted within, then across. A net loss
    owes nothing now; up to `loss_offset` of it is deducted against other income (a refund
    at filing time) and the rest carries forward to future years."""
    if st_gain < 0 < lt_gain:
        lt_gain, st_gain = max(lt_gain + st_gain, 0.0), min(st_gain + lt_gain, 0.0)
    elif lt_gain < 0 < st_gain:
        st_gain, lt_gain = max(st_gain + lt_gain, 0.0), min(lt_gain + st_gain, 0.0)
    tax = max(st_gain, 0.0) * rates.st + max(lt_gain, 0.0) * rates.lt
    net_loss = -min(st_gain, 0.0) - min(lt_gain, 0.0)
    deduct = min(net_loss, rates.loss_offset)
    return {"tax": tax, "loss_deducted": deduct, "loss_carryforward": net_loss - deduct,
            "deduction_value": deduct * rates.st}


def sell_lots(lots: pd.DataFrame, amount: float, order: str, rates: TaxRates) -> dict:
    """Sell lots in the given order until `amount` of proceeds is raised (the last lot partly).
    order: "fifo" (oldest first, the usual broker default) or "tax" (lowest tax per dollar
    first: losses, then small long-term gains, short-term winners last)."""
    if order == "tax":
        ranked = lots.sort_values(["tax_per_dollar", "bought"])
    elif order == "fifo":
        ranked = lots.sort_values("bought")
    else:
        raise ValueError(f"unknown order {order!r}")
    left = min(amount, float(lots["value"].sum()))
    st = lt = sold = 0.0
    picked = []
    for i, lot in ranked.iterrows():
        if left <= 1e-9:
            break
        frac = 1.0 if lot["value"] <= left else left / lot["value"]
        g = lot["gain"] * frac
        st, lt = (st + g, lt) if lot["term"] == "short" else (st, lt + g)
        sold += lot["value"] * frac
        left -= lot["value"] * frac
        picked.append((i, frac))
    tax = capital_gains_tax(st, lt, rates)
    return {"proceeds": sold, "st_gain": st, "lt_gain": lt, **tax, "cash": sold - tax["tax"],
            "lots": picked}


def withdraw_analysis(px: pd.Series, *, initial: float, monthly: float, rates: TaxRates,
                      fraction: float, as_of: pd.Timestamp | None = None) -> dict:
    """Two ways to pull money out of the DCA account at `as_of` (default: the last day).

    emergency: sell every lot today, oldest first. Shows what actually lands in your hand.
    efficient: raise `fraction` of the account's value by picking the cheapest lots to sell
               (losses first to offset gains, long-term before short-term), leaving the
               lots that would cost the most tax still invested.
    Also returns a cash-on-hand curve for every withdrawal size under both orders, and how
    much short-term gain turns long-term within 90 days (waiting is the other tax lever)."""
    px = px.dropna()
    as_of = px.index[-1] if as_of is None else as_of
    lots = value_lots(dca_lots(px[:as_of], initial=initial, monthly=monthly),
                      float(px[:as_of].iloc[-1]), as_of, rates)
    total = float(lots["value"].sum())
    emergency = sell_lots(lots, total, "fifo", rates)
    efficient = sell_lots(lots, fraction * total, "tax", rates)
    fifo_same = sell_lots(lots, fraction * total, "fifo", rates)
    fracs = np.linspace(0, 1, 51)
    curve = pd.DataFrame([{"fraction": f,
                           "tax_aware": sell_lots(lots, f * total, "tax", rates)["tax"],
                           "fifo": sell_lots(lots, f * total, "fifo", rates)["tax"]} for f in fracs])
    soon = lots[(lots["term"] == "short") & (lots["gain"] > 0)
                & (lots["turns_long"] <= as_of + pd.Timedelta(days=90))]
    return {"as_of": as_of, "value": total, "basis": float(lots["cost"].sum()), "lots": lots,
            "emergency": emergency, "efficient": efficient, "fifo_same": fifo_same, "curve": curve,
            "soon_long_gain": float(soon["gain"].sum()),
            "soon_long_saving": float(soon["gain"].sum() * (rates.st - rates.lt))}


def signal_quality(prices: pd.DataFrame, horizon: int = 21, window: int = 63,
                   step: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling information coefficient per signal, and a summary table.

    Sampled every `step` days to keep it fast; IC needs at least 3 assets. The summary
    has mean IC, IC IR, an overlap-adjusted t-stat, the hit rate, and the info ratio the
    fundamental law (IC × √breadth) would allow if you traded the signal every `horizon` days."""
    sampled = prices.iloc[::step]
    h = max(1, horizon // step)
    roll, summ = {}, {}
    for name, fn in A.SIGNALS.items():
        sig = fn(prices).reindex(sampled.index)
        ic = A.information_coefficient(sig, prices.reindex(sampled.index).ffill(), horizon=h)
        roll[name] = ic.rolling(max(2, window // step)).mean()
        summ[name] = A.ic_summary(ic, overlap=h)
        summ[name]["implied_ir"] = A.fundamental_law_ir(summ[name]["mean_ic"], prices.shape[1],
                                                        252 / horizon)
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


CASH = "Cash"


def holdings_risk(snap: Snapshot, prices: pd.DataFrame, *, benchmark: str = "SPY",
                  lookback: int = 756, level: float = 0.95, include_cash: bool = True) -> HoldingsRisk:
    """Risk of the account as it stands today, holding today's weights fixed.

    `prices` holds daily closes for the holdings and the benchmark (columns are
    Yahoo symbols). Weights are each holding's dollar value. With `include_cash`
    (the default), cash is one more holding with zero return and zero risk, so
    every headline number describes the whole account; the invested-only figures
    are kept as "invested vol" / "invested beta"."""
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
    var_b = float(b.var() * 252)

    def measure(rr: pd.DataFrame, vals: pd.Series) -> dict:
        w = vals / vals.sum()
        # Plain sample covariance: with ~750 days and a handful of holdings it's well estimated,
        # and unlike shrinkage it leaves each holding's own volatility undistorted.
        cov = COV_MODELS["sample"](rr)
        vol = portfolio_vol(w, cov)
        betas = pd.Series({n: float(np.cov(rr[n], b)[0, 1] * 252 / var_b) for n in rr.columns})
        beta = float(w @ betas)
        port = rr @ w
        return dict(w=w, cov=cov, vol=vol, betas=betas, beta=beta, port=port)

    invested = measure(r, values)
    covered = invested
    cash_in = include_cash and snap.cash > 0
    if cash_in:
        # Cash is a holding with zero return and zero risk: it lowers volatility, beta and
        # drawdowns in proportion to its share. Unmeasured holdings are NOT treated this way.
        r_all = r.assign(**{CASH: 0.0})
        covered = measure(r_all, pd.concat([values, pd.Series({CASH: snap.cash})]))
    w, cov, port, betas = covered["w"], covered["cov"], covered["port"], covered["betas"]
    vol, beta = covered["vol"], covered["beta"]
    systematic = min(1.0, beta**2 * var_b / vol**2) if vol > 0 else 0.0
    measured = float(values.sum()) + (snap.cash if cash_in else 0.0)
    total = float(values.sum()) + snap.cash + sum(e["value $"] for e in excluded)
    invested_share = float(values.sum()) / (float(values.sum()) + snap.cash) if values.sum() + snap.cash else 0.0
    growth = pd.DataFrame({"Your holdings": (1 + port).cumprod(), benchmark: (1 + b).cumprod()})

    corr_b = (r.corrwith(b)).reindex(w.index)                 # cash has no correlation (no movement)
    table = pd.DataFrame({
        "value $": w * measured, "weight": w, "annual vol": np.sqrt(np.clip(np.diag(cov.values), 0, None)),
        f"beta to {benchmark}": betas, f"corr to {benchmark}": corr_b,
        "risk share": risk_contributions(w, cov),
    }).sort_values(["risk share", "value $"], ascending=False)
    table.index.name = "symbol"

    perf, bperf = performance_stats(port, benchmark=b), performance_stats(b)
    stats = {
        "annual return": perf.get("CAGR", np.nan),
        "sharpe": perf.get("Sharpe", np.nan),       # risk-free rate taken as 0
        "sortino": perf.get("Sortino", np.nan),
        "benchmark return": bperf.get("CAGR", np.nan),
        "benchmark sharpe": bperf.get("Sharpe", np.nan),
        "alpha": perf.get("Alpha", np.nan),
        "active return": perf.get("Active return", np.nan),
        "tracking error": perf.get("Tracking error", np.nan),
        "info ratio": perf.get("Info ratio", np.nan),
        "annual vol": vol,
        "beta": beta,
        "benchmark vol": float(np.sqrt(var_b)),
        "corr to benchmark": float(port.corr(b)),
        "systematic share": systematic,          # share of variance explained by the market
        "var_1d": historical_var(port, level),   # fraction of the covered dollars
        "cvar_1d": historical_cvar(port, level),
        "max drawdown": max_drawdown((1 + port).cumprod()),
        "benchmark max drawdown": max_drawdown((1 + b).cumprod()),
        "cash included": cash_in,
        "invested share": invested_share,
        "invested vol": invested["vol"],
        "invested beta": invested["beta"],
        "vol with cash": invested["vol"] * invested_share,
        "beta with cash": invested["beta"] * invested_share,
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


# ------------------------------------------------------------------ hypothetical holdings

SCENARIO_FILE = "holdings.scenarios.yaml"     # matches holdings*.yaml: git-ignored and blocked by the commit check
SCENARIO_TYPES = {"Stock / ETF": "STK", "Crypto": "CRYPTO", "Mutual fund": "FUND"}


def snapshot_rows(snap: Snapshot) -> list[dict]:
    """A snapshot as editable rows of shares per holding (largest dollar value first)."""
    from ..models import AssetType
    label = {AssetType(v): k for k, v in SCENARIO_TYPES.items()}
    held = sorted((p for p in snap.positions.values() if p.quantity > 0), key=lambda p: -p.value)
    return [{"symbol": p.instrument.symbol, "type": label.get(p.instrument.asset_type, "Stock / ETF"),
             "quantity": p.quantity} for p in held]


def scenario_snapshot(rows: list[dict], cash: float = 0.0, price_fn=None) -> Snapshot:
    """A hypothetical account from rows of {symbol, type, quantity}.

    `price_fn(instruments) -> {instrument key: price}` prices the shares (the
    dashboard passes live quotes; tests pass a dict lookup). A holding it can't
    price gets $0, which `holdings_risk` reports as "no current price". Blank or
    non-positive rows are skipped; a symbol listed twice is added together."""
    from ..models import AssetType, Instrument, Position
    positions: dict[str, Position] = {}
    for r in rows:
        sym = str(r.get("symbol") or "").strip().upper()
        qty = r.get("quantity")
        if not sym or qty is None or not np.isfinite(float(qty)) or float(qty) <= 0:
            continue
        inst = Instrument(sym, AssetType(SCENARIO_TYPES.get(r.get("type") or "", "STK")))
        if inst.key in positions:
            positions[inst.key].quantity += float(qty)
        else:
            positions[inst.key] = Position(inst, float(qty), 0.0)
    prices = price_fn([p.instrument for p in positions.values()]) if price_fn and positions else {}
    for k, p in positions.items():
        p.price = float(prices.get(k, 0.0))
    return Snapshot(cash=max(float(cash or 0), 0.0), positions=positions,
                    prices={k: p.price for k, p in positions.items() if p.price > 0})


def load_scenarios(path: str | Path = SCENARIO_FILE) -> dict[str, dict]:
    """{name: {"cash": float, "positions": [{symbol, type, quantity}]}}; empty if no file yet."""
    import yaml
    p = Path(path)
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text()) or {}
    out = {}
    for name, s in raw.items():
        s = s or {}
        out[str(name)] = {"cash": float(s.get("cash", 0) or 0),
                          "positions": [{"symbol": str(r.get("symbol", "")).upper(),
                                         "type": r.get("type", "Stock / ETF"),
                                         "quantity": float(r.get("quantity", 0) or 0)}
                                        for r in s.get("positions") or []]}
    return out


def save_scenarios(scenarios: dict[str, dict], path: str | Path = SCENARIO_FILE) -> None:
    import yaml
    body = {name: {"cash": round(float(s["cash"]), 2),
                   "positions": [{"symbol": r["symbol"], "type": r["type"], "quantity": round(float(r["quantity"]), 8)}
                                 for r in s["positions"]]}
            for name, s in scenarios.items()}
    Path(path).write_text("# Hypothetical holdings from the dashboard's What-if tab (git-ignored).\n"
                          + yaml.safe_dump(body, sort_keys=False))


@dataclass
class ScenarioComparison:
    risks: dict[str, HoldingsRisk]   # one per portfolio that could be measured
    failed: dict[str, str]           # portfolio -> why it couldn't be measured
    stats: pd.DataFrame              # portfolios x headline numbers
    growth: pd.DataFrame             # growth of $1 per portfolio, plus the benchmark
    weights: pd.DataFrame            # symbol x portfolio share of dollars (cash included when counted)
    limited_by: dict                 # portfolio -> (symbol, first date) of the holding that set its start


COMPARE_STATS = ["total value", "annual return", "annual vol", "sharpe", "sortino", "max drawdown",
                 "beta", "alpha", "tracking error", "var_1d", "effective bets"]


def compare_scenarios(snaps: dict[str, Snapshot], prices: pd.DataFrame, *, benchmark: str = "SPY",
                      lookback: int = 756, include_cash: bool = True) -> ScenarioComparison:
    """Measure several portfolios on the same price window so their numbers line up.

    Each is run through `holdings_risk`; then every growth curve is cut to the
    dates all of them share, so a portfolio holding a young stock doesn't get
    a different (shorter) history than the rest."""
    risks, failed = {}, {}
    for name, snap in snaps.items():
        try:
            risks[name] = holdings_risk(snap, prices, benchmark=benchmark, lookback=lookback,
                                        include_cash=include_cash)
        except ValueError as e:
            failed[name] = str(e)
    rows = {}
    for name, hr in risks.items():
        s = dict(hr.stats)
        s["total value"] = hr.total_value
        s["effective bets"] = effective_bets(hr.table.set_index("symbol")["risk share"])
        rows[name] = {k: s.get(k, np.nan) for k in COMPARE_STATS}
    stats = pd.DataFrame.from_dict(rows, orient="index", columns=COMPARE_STATS)

    growth = pd.DataFrame({n: hr.growth["Your holdings"] for n, hr in risks.items()})
    if risks:
        bench = next(iter(risks.values())).growth[benchmark]
        growth = growth.dropna()
        if not growth.empty:                                  # every line starts at $1 on the shared first day
            growth = growth / growth.iloc[0]
            growth[benchmark] = bench.loc[growth.index] / bench.loc[growth.index[0]]

    weights = pd.DataFrame({n: hr.table.set_index("symbol")["weight"] for n, hr in risks.items()}).fillna(0.0)
    if not weights.empty:
        weights = weights.loc[weights.max(axis=1).sort_values(ascending=False).index]
    # A holding with less history than the window shortens it for the whole portfolio (the
    # covariance needs every holding on every day). Name the one that set each start date.
    limited_by = {}
    for name, hr in risks.items():
        to_price = {p.instrument.symbol: _price_symbol(p.instrument) for p in snaps[name].positions.values()}
        held = [s for s in hr.table["symbol"] if s in to_price]
        firsts = {s: prices[to_price[s]].first_valid_index() for s in held}
        sym = max(firsts, key=firsts.get) if firsts else None
        if sym is not None and firsts[sym] >= hr.stats["start"] - pd.Timedelta(days=7):
            limited_by[name] = (sym, firsts[sym])
    return ScenarioComparison(risks, failed, stats, growth, weights, limited_by)


# ------------------------------------------------------------------ diversification what-ifs

# Broad, liquid building blocks from different asset classes and sectors. These are
# candidates to *test*, not recommendations; the analysis ranks them on your data.
DIVERSIFIERS = {
    "BND": "US investment-grade bonds", "IEF": "7–10y Treasuries", "TLT": "20y+ Treasuries",
    "TIP": "Inflation-protected Treasuries", "VXUS": "International stocks", "EEM": "Emerging markets",
    "IWM": "US small caps", "VNQ": "US real estate (REITs)", "GLD": "Gold", "DBC": "Commodities",
    "XLU": "Utilities sector", "XLP": "Consumer staples sector", "XLV": "Health care sector",
    "XLE": "Energy sector", "USMV": "US minimum-volatility stocks",
}


def effective_bets(risk_share: pd.Series) -> float:
    """1 / sum(share²): how many equally risky holdings your risk is really spread over."""
    rs = risk_share.clip(lower=0)
    rs = rs / rs.sum() if rs.sum() else rs
    return float(1 / (rs**2).sum()) if (rs**2).sum() else 0.0


def _mix_stats(values: pd.Series, rets: pd.DataFrame, bench: pd.Series) -> dict:
    w = values / values.sum()
    r = rets[w.index]
    cov = COV_MODELS["sample"](r)
    rc = risk_contributions(w, cov)
    port = r @ w
    beta = float(np.cov(port, bench)[0, 1] / bench.var())
    ret = float((1 + port).prod() ** (252 / len(port)) - 1) if len(port) else 0.0
    sd = float(port.std())
    return {"vol": portfolio_vol(w, cov), "beta": beta, "return": ret,
            "sharpe": float(port.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
            "max_dd": max_drawdown((1 + port).cumprod()),
            "top_risk": rc.idxmax(), "top_risk_share": float(rc.max()),
            "effective_bets": effective_bets(rc)}


@dataclass
class DiversifyView:
    current: dict                   # stats of today's measured holdings
    candidates: pd.DataFrame        # one row per tested addition, best risk reduction first
    rebalanced: pd.DataFrame        # same holdings: current vs risk-balanced weights
    amount: float


def diversification_view(hr: HoldingsRisk, prices: pd.DataFrame, amount: float,
                         candidates: dict[str, str] | None = None, lookback: int = 756) -> DiversifyView:
    """What happens to risk if `amount` new dollars go into one candidate?

    Each candidate is tested on the same daily-return window as the holdings
    risk view. Ranked by how much it lowers volatility; also reports beta,
    drawdown, correlation to your current mix and how concentrated risk stays."""
    candidates = candidates or DIVERSIFIERS
    b = hr.benchmark
    t = hr.table.set_index("symbol")
    px = prices.loc[prices[b].notna()].ffill().iloc[-(lookback + 1):]
    rets = px.pct_change().iloc[1:]
    held = [s for s in t.index if s in rets.columns]
    base_rets = rets[held + ([b] if b not in held else [])].dropna()
    bench = base_rets[b]
    values = t.loc[held, "value $"]
    current = _mix_stats(values, base_rets, bench)
    port = base_rets[held] @ (values / values.sum())

    rows = []
    for sym, label in candidates.items():
        if sym in t.index or sym not in rets.columns:
            continue
        r = rets[held + [sym] + ([b] if b not in held + [sym] else [])].dropna()
        if len(r) < MIN_HISTORY:
            continue
        v = values.copy()
        v[sym] = amount
        st = _mix_stats(v, r, r[b])
        # the candidate's window may be shorter than the holdings', so compare on the same days
        base = _mix_stats(values, r, r[b])
        d_beta = st["beta"] - base["beta"]
        d_ret = st["return"] - base["return"]
        rows.append({
            "symbol": sym, "what it is": label,
            "corr to your mix": float(r[sym].corr(port.reindex(r.index))),
            "fund's own return": float((1 + r[sym]).prod() ** (252 / len(r)) - 1),
            "return after": st["return"], "return change": d_ret,
            "beta after": st["beta"], "beta change": d_beta,
            # how much yearly return each 0.10 of beta removed cost (negative = return went up)
            "return cost per 0.1 beta": (-d_ret / -d_beta * 0.1) if d_beta < -1e-6 else np.nan,
            "vol after": st["vol"], "vol change": st["vol"] - base["vol"],
            "sharpe after": st["sharpe"], "sharpe change": st["sharpe"] - base["sharpe"],
            "max drawdown after": st["max_dd"],
            f"{current['top_risk']} risk share after": float(
                risk_contributions(v / v.sum(), COV_MODELS["sample"](r[v.index]))[current["top_risk"]]),
            "effective bets after": st["effective_bets"],
        })
    cand = pd.DataFrame(rows)
    if not cand.empty:
        cand = cand.sort_values("vol change").reset_index(drop=True)
    cand.attrs["sort options"] = {
        "beta change": "Removes the most market exposure",
        "return cost per 0.1 beta": "Gives up the least return per exposure removed",
        "vol change": "Lowers volatility the most",
        "sharpe change": "Improves return per risk (Sharpe) the most",
        "return change": "Adds the most return",
    }

    # Same holdings, different weights: what a risk-balanced version of your own mix looks like.
    from ..research.optimize import OPTIMIZERS
    cov = COV_MODELS["sample"](base_rets[held])
    w_now = values / values.sum()
    reb = {"current": w_now}
    for m in ("risk_parity", "min_var"):
        reb[m] = OPTIMIZERS[m](cov)
    rebalanced = pd.DataFrame(reb).reindex(held)
    rebalanced.attrs["vol"] = {k: portfolio_vol(w.reindex(held).fillna(0), cov) for k, w in reb.items()}
    return DiversifyView(current, cand, rebalanced, amount)


# ------------------------------------------------------------------ factor exposure

@dataclass
class ExposureView:
    factors: object                 # research.factors.FactorExposure
    sectors: pd.Series              # sector look-alike weights
    sector_r2: float
    covered: list[str]              # holdings measured
    excluded: list[str]             # holdings without enough history
    invested_share: float           # 1.0 when cash isn't counted
    start: pd.Timestamp
    end: pd.Timestamp


def exposure_tickers(snap: Snapshot) -> list[str]:
    from ..research import factors as F
    return list(dict.fromkeys(holdings_symbols(snap) + F.factor_tickers() + list(F.SECTORS)))


def _measured(snap: Snapshot, prices: pd.DataFrame, lookback: int, include_cash: bool):
    """Prices and returns on SPY's trading days, dollar value per measurable holding, the
    invested share of the account (1.0 when cash isn't counted), and what was left out."""
    px = prices.loc[prices["SPY"].notna()].ffill().iloc[-(lookback + 1):]
    r = px.pct_change().iloc[1:]
    vals = {}
    for p in snap.positions.values():
        if p.value > 0:
            vals[_price_symbol(p.instrument)] = vals.get(_price_symbol(p.instrument), 0) + p.value
    held = [s for s in vals if s in r.columns and r[s].notna().sum() >= MIN_HISTORY]
    if not held:
        raise ValueError("none of the holdings has enough price history to measure")
    w = pd.Series({s: vals[s] for s in held})
    invested = float(w.sum())
    share = invested / (invested + snap.cash) if include_cash and snap.cash > 0 else 1.0
    return px, r, w, share, [s for s in vals if s not in held]


def exposure_view(snap: Snapshot, prices: pd.DataFrame, *, lookback: int = 756,
                  include_cash: bool = True) -> ExposureView:
    """Factor loadings and sector look-alike for today's holdings, weights held fixed.
    With `include_cash`, cash is a zero-return holding, so every loading is scaled by
    the invested share (the whole account's exposure)."""
    from ..research import factors as F
    px, r, w, share, excluded = _measured(snap, prices, lookback, include_cash)
    invested = float(w.sum())
    held = list(w.index)
    rets = r[held].dropna()
    port = (rets @ (w / invested)) * share
    fx = F.factor_returns(px).reindex(rets.index).dropna()
    fe = F.factor_exposure(port, rets, fx)
    sectors = [c for c in F.SECTORS if c in r.columns and r[c].notna().sum() >= MIN_HISTORY]
    sw, r2 = F.style_analysis(port / share, r[sectors].dropna())      # look-alike of what's invested
    return ExposureView(fe, sw, r2, held, excluded, share, rets.index[0], rets.index[-1])


# ------------------------------------------------------------------ sector stress

@dataclass
class StressView:
    rets: pd.DataFrame              # daily returns of the measured holdings
    weights: pd.Series              # share of `value` in each holding (sums to the invested share)
    value: float                    # dollars the weights apply to (holdings, plus cash if counted)
    sectors: pd.DataFrame           # daily returns of the sector funds with enough history
    market: pd.Series               # SPY daily returns
    sensitivity: pd.DataFrame       # research.stress.sensitivity
    specific: pd.DataFrame          # research.stress.specific_risk
    excluded: list[str]
    invested_share: float
    start: pd.Timestamp
    end: pd.Timestamp


def stress_view(snap: Snapshot, prices: pd.DataFrame, *, lookback: int = 756,
                include_cash: bool = True) -> StressView:
    """Everything the stress tab needs that doesn't depend on the chosen scenario. Uses the
    same prices as the exposure tab (holdings + factor ETFs + sector funds)."""
    from ..research import factors as F
    from ..research import stress as S
    _, r, w, share, excluded = _measured(snap, prices, lookback, include_cash)
    invested = float(w.sum())
    rets = r[list(w.index)].dropna()
    secs = [c for c in F.SECTORS if c in r.columns and r[c].notna().sum() >= MIN_HISTORY]
    sectors = r[secs].reindex(rets.index)
    market = r["SPY"].reindex(rets.index)
    weights = w / invested * share
    port = rets @ weights
    return StressView(rets, weights, invested / share, sectors, market,
                      S.sensitivity(port, sectors, market), S.specific_risk(rets, sectors, market),
                      excluded, share, rets.index[0], rets.index[-1])


# ------------------------------------------------------------------ sell timing

@dataclass
class SellTimingView:
    hindsight: pd.DataFrame         # one row per holding: research.timing.best_exit
    rules: pd.DataFrame             # research.timing.rule_table, plus "vs never sell"
    prices: pd.DataFrame            # full history (includes warm-up before `start`)
    start: pd.Timestamp
    end: pd.Timestamp
    excluded: list[str]             # holdings with no price data or too little history


def sell_timing_view(prices: pd.DataFrame, symbols: list[str], *, years: int, rules,
                     cash_yield: float = 0.0, cost_bps: float = 0.0) -> SellTimingView:
    """Hindsight best exits and rule-based selling for each holding over the last `years`.
    A holding needs prices on (or within a week of) the window start to be included, so
    every row covers the same period."""
    from ..research import timing as T
    end = prices.index[-1]
    start = end - pd.DateOffset(years=years)
    keep, excluded = [], []
    for s in symbols:
        col = prices[s].dropna() if s in prices.columns else pd.Series(dtype=float)
        ok = not col.empty and col.index[0] <= start + pd.Timedelta(days=7) and col.loc[start:].size > 20
        (keep if ok else excluded).append(s)
    if not keep:
        raise ValueError(f"none of your holdings have {years} years of prices")
    px = prices[keep]
    start = px.loc[start:].index[0]
    hind = pd.DataFrame({s: T.best_exit(px[s].loc[start:]) for s in keep}).T
    hind.index.name = "symbol"
    tab = T.rule_table(px, list(rules), start, cash_yield=cash_yield, cost_bps=cost_bps)
    held = tab[tab.strategy == "Never sell"].set_index("symbol")["return"]
    tab["vs never sell"] = tab["return"] - tab["symbol"].map(held)
    return SellTimingView(hind.reset_index(), tab, px, start, end, excluded)


# ------------------------------------------------------------------ predictions

def prediction_rows(prices: pd.DataFrame, universe: pd.DataFrame, weights: dict[str, float],
                    horizon: int = 21) -> tuple[pd.DataFrame, dict]:
    """The forecast table for every stock with a year of history, labelled with each
    company's name and sector. `universe` has symbol / name / sector columns."""
    table, info = A.forecast_table(prices, weights, horizon=horizon)
    if table.empty:
        return table, info
    labels = universe.drop_duplicates("symbol").set_index("symbol")[["name", "sector"]]
    out = table.join(labels, how="left")
    out[["name", "sector"]] = out[["name", "sector"]].fillna("")
    out.index.name = "symbol"
    return out.reset_index(), info
