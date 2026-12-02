"""Sector stress: what tends to happen to your holdings when one sector has a bad day.

Three views of the same question, all from daily return history with today's weights:

1. Scenario: "Technology falls 3% today." Each holding's expected move is its beta to
   that sector fund times the shock. There are two kinds:
     - "falls": the plain beta to the fund. A big tech day usually drags the whole market
       with it, and the plain beta includes that drag. This is E[r | sector = s].
     - "lags": the fund's move with the market's part taken out, with the market held
       flat. This is a rotation day: money leaves tech while the index barely moves.
   The ± band is the part of each move the sector does NOT explain: stock-specific risk.
2. Replay: today's weights applied to the sector's actual worst days in the window. It
   catches what a beta smooths over, like correlations jumping on crash days.
3. Sensitivity: every sector at once, giving your beta to it and your average day on its
   worst 5% of days.

`specific_risk` splits each holding's variance three ways: the market, its "home" sector
(the sector fund that explains the most of what the market doesn't), and the
company-specific rest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MODES = {"falls": "Whole sector falls (the market usually follows)",
         "lags": "Sector lags the market (the market stays flat)"}
HOME_MIN_GAIN = 0.01        # a home sector must explain at least 1% more variance than the market alone


def neutral(sector: pd.Series, market: pd.Series) -> pd.Series:
    """The sector's return with its market sensitivity removed (uncorrelated with the market
    on this sample by construction)."""
    beta = np.cov(sector, market)[0, 1] / market.var()
    return sector - beta * market


def _fit(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with an intercept. Returns (slopes, residuals)."""
    Xc = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    return coef[1:], y - Xc @ coef


def _align(*frames) -> pd.DataFrame:
    return pd.concat(frames, axis=1).dropna()


# ------------------------------------------------------------------ 1. scenario

@dataclass
class Scenario:
    sector: str
    shock: float                    # the sector fund's move (e.g. -0.03)
    mode: str                       # "falls" or "lags"
    market_move: float              # SPY move that typically comes with it (0 for "lags")
    expected: float                 # your expected return on such a day (fraction of `value`)
    band: float                     # 1 standard deviation around it: what the sector doesn't explain
    r2: float                       # share of your daily variance this sector explains
    table: pd.DataFrame             # per holding: weight, beta, expected, band, in % and $
    value: float
    days: int


def scenario(rets: pd.DataFrame, weights: pd.Series, sector: pd.Series, market: pd.Series,
             shock: float, *, mode: str = "falls", value: float = 1.0) -> Scenario:
    """Expected move of each holding and the whole portfolio when `sector` moves by `shock`.

    `weights` are shares of `value` (they may sum to less than 1 when the rest is cash)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    w = weights.reindex(rets.columns).fillna(0.0)
    df = _align(rets, (rets @ w).rename("_port"), sector.rename("_sec"), market.rename("_mkt"))
    if mode == "falls":
        X = df[["_sec"]].values
        market_move = float(np.cov(df["_mkt"], df["_sec"])[0, 1] / df["_sec"].var() * shock)
    else:
        X = np.column_stack([df["_mkt"], neutral(df["_sec"], df["_mkt"])])
        market_move = 0.0

    def one(col: str) -> tuple[float, float, float]:
        y = df[col].values
        b, e = _fit(y, X)
        r2 = 1 - e.var() / y.var() if y.var() > 0 else 0.0
        return float(b[-1]), float(e.std(ddof=X.shape[1] + 1)), float(r2)

    rows = []
    for c in rets.columns:
        beta, sd, r2 = one(c)
        rows.append({"holding": c, "weight": float(w[c]), "beta": beta, "fit": r2,
                     "expected": beta * shock, "band": sd,
                     "expected $": beta * shock * w[c] * value, "band $": sd * w[c] * value})
    pb, psd, pr2 = one("_port")
    table = pd.DataFrame(rows).sort_values("expected $").reset_index(drop=True)
    return Scenario(sector.name, shock, mode, market_move, pb * shock, psd, pr2, table, value, len(df))


# ------------------------------------------------------------------ 2. replay

def replay(rets: pd.DataFrame, weights: pd.Series, sector: pd.Series, market: pd.Series, *,
           n: int = 10, value: float = 1.0) -> pd.DataFrame:
    """Today's weights on the sector's `n` worst actual days. "predicted" is what the plain
    beta would have said; a big gap between it and "you" means the day hit harder (or
    softer) than a normal relationship suggests."""
    w = weights.reindex(rets.columns).fillna(0.0)
    port = (rets @ w).rename("_port")
    df = _align(rets, port, sector.rename("_sec"), market.rename("_mkt"))
    b, _ = _fit(df["_port"].values, df[["_sec"]].values)
    rows = []
    for day in df["_sec"].nsmallest(n).index:
        h = df.loc[day, rets.columns] * w
        worst = h.idxmin()
        rows.append({"date": day, "sector": df.at[day, "_sec"], "market": df.at[day, "_mkt"],
                     "you": df.at[day, "_port"], "you $": df.at[day, "_port"] * value,
                     "predicted": float(b[0] * df.at[day, "_sec"]),
                     "hit hardest": worst, "its move": float(df.at[day, worst])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. every sector at once

def sensitivity(port: pd.Series, sectors: pd.DataFrame, market: pd.Series, *,
                tail: float = 0.05) -> pd.DataFrame:
    """Per sector: your plain beta to it, your beta to its market-neutral part, and your
    average day on its worst `tail` share of days next to the sector's and the market's."""
    rows = []
    for s in sectors.columns:
        df = _align(port.rename("_p"), sectors[s].rename("_s"), market.rename("_m"))
        if len(df) < 60:
            continue
        beta = float(np.cov(df["_p"], df["_s"])[0, 1] / df["_s"].var())
        lag, _ = _fit(df["_p"].values, np.column_stack([df["_m"], neutral(df["_s"], df["_m"])]))
        bad = df[df["_s"] <= df["_s"].quantile(tail)]
        rows.append({"sector": s, "beta": beta, "corr": float(df["_p"].corr(df["_s"])),
                     "lag beta": float(lag[1]), "bad days": len(bad),
                     "sector on bad days": float(bad["_s"].mean()),
                     "market on bad days": float(bad["_m"].mean()),
                     "you on bad days": float(bad["_p"].mean())})
    return pd.DataFrame(rows).sort_values("you on bad days").reset_index(drop=True)


# ------------------------------------------------------------------ stock-specific risk

def specific_risk(rets: pd.DataFrame, sectors: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Each holding's yearly variance split into market, home sector and company-specific.

    The sector term uses the market-neutral sector return, which is uncorrelated with the
    market on the sample, so the three shares add up to 1."""
    rows = []
    for h in rets.columns:
        df = _align(rets[h].rename("_y"), sectors, market.rename("_m"))
        y, m = df["_y"].values, df["_m"].values
        var = y.var()
        bm, e0 = _fit(y, m[:, None])
        base = 1 - e0.var() / var if var > 0 else 0.0
        best = (None, base, 0.0, e0)
        for s in sectors.columns:
            if s == h:                                   # a sector fund held directly is its own home
                continue
            ns = neutral(df[s], df["_m"]).values
            b, e = _fit(y, np.column_stack([m, ns]))
            r2 = 1 - e.var() / var if var > 0 else 0.0
            if r2 > best[1]:
                best = (s, r2, float(b[1]), e)
        home, r2, bs, e = best
        if home is not None and r2 - base < HOME_MIN_GAIN:
            home, r2, bs, e = None, base, 0.0, e0
        mkt_share = float(bm[0] ** 2 * m.var() / var) if var > 0 else 0.0
        rows.append({"holding": h, "annual vol": float(np.sqrt(var * TRADING_DAYS)),
                     "market beta": float(bm[0]), "home sector": home, "sector beta": bs,
                     "market share": mkt_share, "sector share": max(0.0, r2 - mkt_share),
                     "specific share": 1 - r2,
                     "specific vol": float(np.sqrt(e.var() * TRADING_DAYS))})
    return pd.DataFrame(rows).sort_values("specific share", ascending=False).reset_index(drop=True)
