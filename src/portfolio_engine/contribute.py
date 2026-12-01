"""Contribution planning: how many dollars / shares of each holding to buy with a budget.

Reuses the engine's buy-only logic: each contribution goes to the holdings that are
furthest below their target weight, so repeating it steadily pulls the portfolio
toward the target without ever selling (no taxable sales).

Also a schedule test: on history, how did investing a lump sum compare with
spreading it out weekly or monthly?
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .engine import plan_trades
from .models import Instrument, Position, Side, Snapshot, Target

METHODS = {
    "current": "Keep today's mix",
    "equal": "Equal weight",
    "risk_parity": "Risk-balanced (risk parity)",
    "min_var": "Lowest volatility (min variance)",
    "targets": "My config.yaml targets",
}
FREQUENCIES = {"weekly": 52, "biweekly": 26, "monthly": 12}
DAYS_BETWEEN = {"weekly": 5, "biweekly": 10, "monthly": 21}       # trading days


def target_weights(snap: Snapshot, method: str, *, returns: pd.DataFrame | None = None,
                   symbol_of=lambda i: i.symbol, config_targets: list[Target] | None = None
                   ) -> tuple[dict[str, float], list[str]]:
    """Weights by instrument key, plus the symbols left out (and why it's needed).

    Risk-based methods need daily `returns` (columns = symbol_of(instrument)).
    Holdings without ~6 months of history keep their current share of the portfolio."""
    held = {k: p for k, p in snap.positions.items() if p.value > 0}
    if method == "targets":
        if not config_targets:
            raise ValueError("No targets in config.yaml")
        return {t.instrument.key: t.weight for t in config_targets}, []
    if method == "current":
        total = sum(p.value for p in held.values())
        return {k: p.value / total for k, p in held.items()}, []
    if method == "equal":
        return {k: 1 / len(held) for k in held}, []

    from .research.optimize import OPTIMIZERS
    from .research.risk import COV_MODELS
    if returns is None:
        raise ValueError(f"{method} needs price history")
    usable = {k: symbol_of(p.instrument) for k, p in held.items()
              if symbol_of(p.instrument) in returns.columns and returns[symbol_of(p.instrument)].notna().sum() >= 126}
    left_out = [p.instrument.symbol for k, p in held.items() if k not in usable]
    r = returns[list(usable.values())].dropna()
    w = OPTIMIZERS[method](COV_MODELS["sample"](r))
    # Holdings too new to measure keep today's share; the risk method splits the rest.
    total = sum(p.value for p in held.values())
    kept = {k: p.value / total for k, p in held.items() if k not in usable}
    rest = 1 - sum(kept.values())
    return {k: rest * float(w[s]) for k, s in usable.items()} | kept, left_out


@dataclass
class ContributionPlan:
    orders: pd.DataFrame        # one contribution: symbol, dollars, shares, price, why
    after: pd.DataFrame         # weights now / target / after N contributions, dollars added
    invested: float
    left_over: float


def _targets(snap: Snapshot, weights: dict[str, float]) -> list[Target]:
    inst = {k: p.instrument for k, p in snap.positions.items()}
    return [Target(inst[k], w) for k, w in weights.items() if k in inst and w > 0]


def plan_contribution(snap: Snapshot, weights: dict[str, float], budget: float, *,
                      repeats: int = 1, fractional: bool = True, min_trade_usd: float = 1.0
                      ) -> ContributionPlan:
    """Buy-only split of `budget` toward `weights`, and the effect of repeating it
    `repeats` times at today's prices. Robinhood's fractional minimum is $1."""
    targets = _targets(snap, weights)
    prices = {k: p.price for k, p in snap.positions.items()}
    positions = {k: replace(p) for k, p in snap.positions.items()}

    first: list = []
    added = {k: 0.0 for k in positions}
    spent = 0.0
    for i in range(max(1, repeats)):
        s = Snapshot(cash=budget, positions=positions, prices=prices)
        orders = plan_trades(s, targets, mode="buy_only", fractional=fractional,
                             min_trade_usd=min_trade_usd, cash_buffer_usd=0)
        if i == 0:
            first = orders
        for o in orders:
            if o.side != Side.BUY:
                continue
            k = o.instrument.key
            positions[k].quantity += o.quantity
            added[k] += o.est_value
            spent += o.est_value

    order_df = pd.DataFrame([{"symbol": o.instrument.symbol, "dollars": o.est_value,
                              "shares": o.quantity, "price": o.est_price} for o in first],
                            columns=["symbol", "dollars", "shares", "price"])
    if not order_df.empty:
        order_df = order_df.sort_values("dollars", ascending=False).reset_index(drop=True)

    def weights_of(pos):
        tot = sum(p.value for p in pos.values())
        return {k: p.value / tot for k, p in pos.items()} if tot else {}

    now, later = weights_of(snap.positions), weights_of(positions)
    after = pd.DataFrame([{
        "symbol": p.instrument.symbol, "weight now": now.get(k, 0.0), "target": weights.get(k, 0.0),
        f"after {repeats}": later.get(k, 0.0), "dollars added": added[k],
    } for k, p in snap.positions.items()])
    invested = float(order_df["dollars"].sum()) if not order_df.empty else 0.0
    return ContributionPlan(order_df, after, invested, budget - invested)


def schedule_test(port_returns: pd.Series, total: float, months: int) -> pd.DataFrame:
    """Invest `total` as a lump sum vs. spread weekly / biweekly / monthly over `months`,
    starting on every month of history; value measured at the end of the window.

    Returns one row per schedule: median and 5th-percentile gain, and how often the
    lump sum ended ahead of that schedule."""
    g = (1 + port_returns.dropna()).cumprod().values
    horizon = months * 21
    starts = range(0, len(g) - horizon - 1, 21)
    if len(starts) < 12:
        raise ValueError("Not enough history for this window")
    out = {"lump sum": []} | {f: [] for f in DAYS_BETWEEN}
    for s in starts:
        win = g[s:s + horizon + 1]
        end = win[-1]
        out["lump sum"].append(end / win[0])
        for f, step in DAYS_BETWEEN.items():
            out[f].append(float(np.mean(end / win[np.arange(0, horizon, step)])))
    res = {k: np.array(v) for k, v in out.items()}
    lump = res["lump sum"]
    rows = []
    for k, v in res.items():
        rows.append({"schedule": k, "contributions": 1 if k == "lump sum" else len(range(0, horizon, DAYS_BETWEEN[k])),
                     "median gain $": total * (np.median(v) - 1),
                     "bad case (5th pct) $": total * (np.percentile(v, 5) - 1),
                     "lump sum ahead": float(np.mean(lump > v)) if k != "lump sum" else np.nan})
    df = pd.DataFrame(rows)
    df.attrs["windows"] = len(starts)
    return df
