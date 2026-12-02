"""Research subcommands: backtest, simulate, optimize. Never connect to a broker."""
from __future__ import annotations

import argparse

import pandas as pd
import yaml

from .backtest import compare, make_strategy, run_backtest
from .data import DataError, download, load_csv, returns, synthetic_prices
from .optimize import NEEDS_MU, OPTIMIZERS
from .risk import COV_MODELS, pca_factor_model, portfolio_vol, risk_contributions
from .simulate import simulate


def _data_args(p: argparse.ArgumentParser) -> None:
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tickers", nargs="+", help="download adjusted closes (needs .[data] extra)")
    src.add_argument("--prices", help="CSV: date column + one price column per ticker")
    src.add_argument("--synthetic", type=int, metavar="N", help="N fake correlated assets (demo)")
    p.add_argument("--start", default="2012-01-01")
    p.add_argument("--method", default="hrp", choices=list(OPTIMIZERS))
    p.add_argument("--cov", default="ledoit_wolf", choices=list(COV_MODELS))
    p.add_argument("--max-weight", type=float, default=1.0)
    p.add_argument("--alpha", nargs="*", default=["momentum=1"],
                   help="signal=weight pairs for max_sharpe/mean_variance, e.g. momentum=1 low_vol=0.5")


def add_research_parsers(sub) -> None:
    b = sub.add_parser("backtest", help="walk-forward backtest (research only)")
    _data_args(b)
    b.add_argument("--lookback", type=int, default=252)
    b.add_argument("--rebalance", default="M", choices=["D", "W", "M", "Q"])
    b.add_argument("--cost-bps", type=float, default=5.0)
    b.add_argument("--compare", action="store_true", help="run every optimizer and compare")
    b.add_argument("--benchmark", default="SPY",
                   help="ticker in the data to measure beta, alpha, tracking error and info ratio against")

    s = sub.add_parser("simulate", help="Monte Carlo with monthly contributions (research only)")
    _data_args(s)
    s.add_argument("--years", type=int, default=20)
    s.add_argument("--initial", type=float, default=1000)
    s.add_argument("--monthly", type=float, default=100)
    s.add_argument("--paths", type=int, default=5000)
    s.add_argument("--engine", default="bootstrap", choices=["bootstrap", "gbm"])

    o = sub.add_parser("optimize", help="compute weights from history (research only)")
    _data_args(o)
    o.add_argument("--lookback", type=int, default=252 * 3)
    o.add_argument("--write-targets", metavar="FILE", help="write a targets: block for config.yaml")


def _prices(args) -> pd.DataFrame:
    if args.synthetic:
        return synthetic_prices(args.synthetic)
    if args.prices:
        return load_csv(args.prices)
    return download([t.upper() for t in args.tickers], start=args.start)


def _alpha(args) -> dict[str, float]:
    out = {}
    for pair in args.alpha or []:
        k, _, v = pair.partition("=")
        out[k] = float(v or 1)
    return out


def _fmt(df: pd.DataFrame) -> str:
    pct = {"CAGR", "Vol", "MaxDD", "VaR95", "CVaR95", "Alpha", "Active return", "Tracking error"}
    f = df.copy().astype(object)
    for c in df.columns:
        f[c] = df[c].map(lambda x, c=c: f"{x:.1%}" if c in pct else f"{x:.2f}")
    return f.to_string()


def dispatch(args) -> int:
    try:
        prices = _prices(args)
    except DataError as e:
        print(f"ERROR: {e}")
        return 2
    kw = dict(cov_model=args.cov, max_weight=args.max_weight, alpha_weights=_alpha(args))

    if args.cmd == "backtest":
        if args.compare:
            table = compare(prices, list(OPTIMIZERS), lookback=args.lookback,
                            rebalance=args.rebalance, cost_bps=args.cost_bps,
                            benchmark=args.benchmark, **kw)
            print(_fmt(table))
        else:
            res = run_backtest(prices, make_strategy(args.method, **kw), name=args.method,
                               lookback=args.lookback, rebalance=args.rebalance, cost_bps=args.cost_bps,
                               benchmark=args.benchmark)
            print(_fmt(pd.DataFrame({args.method: res.stats}).T))
            print("\nLatest weights:\n" + res.weights.iloc[-1].round(4).to_string())
        if args.benchmark not in prices.columns:
            print(f"\n(No {args.benchmark} in the data, so no alpha / tracking error / info ratio. "
                  f"Add it to --tickers or pass --benchmark.)")
        print("\nPast performance in a backtest does not predict future returns.")
        return 0

    weights = make_strategy(args.method, **kw)(prices.iloc[-(getattr(args, "lookback", 756) + 1):])

    if args.cmd == "optimize":
        r = returns(prices.iloc[-(args.lookback + 1):]).dropna()
        cov = COV_MODELS[args.cov](r)
        rc = risk_contributions(weights, cov)
        print(pd.DataFrame({"weight": weights, "risk_share": rc}).round(4).to_string())
        print(f"\nExpected annual vol: {portfolio_vol(weights, cov):.1%}")
        fm = pca_factor_model(r)
        print(f"Variance from top-3 statistical factors: {fm.decompose(weights)['factor_share']:.0%}")
        if args.method in NEEDS_MU:
            print("Note: this method relies on return forecasts, which are noisy.")
        if args.write_targets:
            block = {"targets": [{"symbol": s, "type": "STK", "weight": round(float(w), 4)}
                                 for s, w in weights.items() if w > 1e-4]}
            with open(args.write_targets, "w") as f:
                yaml.safe_dump(block, f, sort_keys=False)
            print(f"\nWrote {args.write_targets}. Review it, then paste into config.yaml.")
        return 0

    if args.cmd == "simulate":
        res = simulate(prices, weights, years=args.years, initial=args.initial,
                       monthly=args.monthly, n_paths=args.paths, method=args.engine)
        s = res.summary()
        print(f"{args.paths} paths, {args.years}y, ${args.initial:,.0f} start + ${args.monthly:,.0f}/mo "
              f"({args.engine}, {args.method} weights)\n")
        print(f"  Contributed:          ${s['contributed']:>14,.0f}")
        for q in ("p5", "p25", "p50", "p75", "p95"):
            print(f"  Final wealth {q:>4}:     ${s[q]:>14,.0f}")
        print(f"  P(end below contributed): {s['prob_below_contributed']:.1%}")
        print(f"  Median worst drawdown:    {s['median_max_drawdown']:.1%}")
        print("\nSimulations resample the past; they are not forecasts.")
        return 0
    return 1
