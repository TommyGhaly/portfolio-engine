"""Sell timing: would selling have beaten holding?

Two very different questions, kept apart on purpose:

1. Hindsight (`best_exit`): the best day to have sold, and the best buy-then-sell pair,
   in a window. It's computed with the whole window already known, so it is an upper
   bound on what timing could have earned, never something you could have done.
2. Rules (`rule_in_market`, `rule_table`): sell rules you could have followed at the
   time. Each one decides at the close using only prices up to that day and trades on
   the next bar (no look-ahead). Out of the market, money earns `cash_yield`. Each switch
   in or out costs `cost_bps`. Taxes on gains are not modelled, which flatters the rules.

Rules:
  - "ma":    hold while the price is above its N-day moving average, else sit in cash.
  - "trail": sell after a fall of `stop` from the highest price since buying; buy back
             after a `rebuy` bounce off the lowest price since selling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class Rule:
    kind: str                      # "ma" or "trail"
    window: int = 200              # moving-average length (ma)
    stop: float = 0.20             # fall from the high that triggers a sale (trail)
    rebuy: float = 0.10            # bounce off the low that triggers buying back (trail)

    @property
    def label(self) -> str:
        if self.kind == "ma":
            return f"Below {self.window}-day average"
        return f"{self.stop:.0%} drop from high"


def best_exit(s: pd.Series) -> dict:
    """Hindsight numbers for one price series (already cut to the window)."""
    s = s.dropna()
    if len(s) < 2:
        raise ValueError("need at least two prices")
    first, last = s.iloc[0], s.iloc[-1]
    peak = s.idxmax()
    gain = s / s.cummin() - 1                       # best gain from any earlier low to each day
    sell = gain.idxmax()
    buy = s.loc[:sell].idxmin()
    return {
        "held": last / first - 1,
        "peak date": peak,
        "sold at peak": s.max() / first - 1,
        "now vs peak": last / s.max() - 1,
        "left on table": s.max() / last - 1,         # extra growth selling at the peak would have kept
        "best buy": buy,
        "best sell": sell,
        "best round trip": float(gain.max()),
    }


def rule_in_market(s: pd.Series, rule: Rule, start: pd.Timestamp | None = None) -> pd.Series:
    """1.0 on days the position is held, 0.0 in cash. `s` may include history before
    `start` so a moving average is warmed up. The decision made at day t's close applies
    to day t+1's return, and the series starts invested."""
    s = s.dropna()
    if rule.kind == "ma":
        ma = s.rolling(rule.window, min_periods=rule.window).mean()
        want = (s > ma) | ma.isna()                 # no signal yet = keep holding
    elif rule.kind == "trail":
        start_i = 0 if start is None else int(s.index.searchsorted(start))
        vals = s.to_numpy()
        want_arr = np.ones(len(vals), dtype=bool)
        held, ref = True, vals[start_i] if len(vals) else np.nan
        for i in range(start_i, len(vals)):
            p = vals[i]
            if held:
                ref = max(ref, p)                   # highest since buying
                if p <= ref * (1 - rule.stop):
                    held, ref = False, p
            else:
                ref = min(ref, p)                   # lowest since selling
                if p >= ref * (1 + rule.rebuy):
                    held, ref = True, p
            want_arr[i] = held
        want = pd.Series(want_arr, index=s.index)
    else:
        raise ValueError(f"unknown rule {rule.kind!r}")
    pos = want.shift(1, fill_value=True).astype(float)   # act on the next bar
    if start is not None:
        pos = pos.loc[start:]
        pos.iloc[0] = 1.0                           # everyone starts the window invested
    return pos


def rule_returns(s: pd.Series, pos: pd.Series, *, cash_yield: float = 0.0,
                 cost_bps: float = 0.0) -> pd.Series:
    """Daily returns of following `pos` on `s` (aligned to pos's index)."""
    r = s.pct_change(fill_method=None).reindex(pos.index).fillna(0.0)
    r.iloc[0] = 0.0                                 # the window starts at the first close
    cash = (1 + cash_yield) ** (1 / TRADING_DAYS) - 1
    switches = pos.diff().abs().fillna(0.0)
    return pos * r + (1 - pos) * cash - switches * cost_bps / 1e4


def _stats(daily: pd.Series) -> dict:
    growth = (1 + daily).cumprod()
    years = max(len(daily) - 1, 1) / TRADING_DAYS
    return {"return": growth.iloc[-1] - 1,
            "yearly": growth.iloc[-1] ** (1 / years) - 1,
            "worst drop": float((growth / growth.cummax() - 1).min())}


def rule_table(prices: pd.DataFrame, rules: list[Rule], start: pd.Timestamp, *,
               cash_yield: float = 0.0, cost_bps: float = 0.0) -> pd.DataFrame:
    """One row per (symbol, strategy): holding plus each rule, measured from `start`."""
    rows = []
    for sym in prices.columns:
        s = prices[sym].dropna()
        if s.loc[start:].size < 2:
            continue
        hold = pd.Series(1.0, index=s.loc[start:].index)
        for label, pos in [("Never sell", hold)] + [(r.label, rule_in_market(s, r, start)) for r in rules]:
            d = rule_returns(s, pos, cash_yield=cash_yield, cost_bps=cost_bps)
            rows.append({"symbol": sym, "strategy": label, **_stats(d),
                         "trades": int(pos.diff().abs().sum()),
                         "time invested": float(pos.mean())})
    return pd.DataFrame(rows)
