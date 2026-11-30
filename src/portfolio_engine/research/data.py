from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252
CACHE = Path("data/cache")


def load_csv(path: str | Path) -> pd.DataFrame:
    """CSV with a date column first and one adjusted-close column per ticker."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index().dropna(how="all")


def download(tickers: list[str], start: str = "2010-01-01", end: str | None = None,
             cache: bool = True) -> pd.DataFrame:
    """Adjusted closes from Yahoo Finance (needs the optional `yfinance` extra)."""
    key = CACHE / f"{'_'.join(sorted(tickers))}_{start}_{end or 'latest'}.csv"
    if cache and key.exists():
        return load_csv(key)
    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError("pip install -e '.[data]' to download prices, or pass --prices a CSV") from e
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    px = px.dropna(how="all")
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        px.to_csv(key)
    return px


def returns(prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    r = np.log(prices / prices.shift(1)) if log else prices.pct_change(fill_method=None)
    return r.iloc[1:]


def synthetic_prices(n_assets: int = 8, n_days: int = 252 * 6, seed: int = 0,
                     start: str = "2015-01-01") -> pd.DataFrame:
    """Correlated geometric-Brownian prices with one market factor. For tests and demos."""
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.0003, 0.010, n_days)
    betas = rng.uniform(0.5, 1.5, n_assets)
    drift = rng.normal(0.0002, 0.0002, n_assets)
    idio = rng.normal(0, 0.012, (n_days, n_assets))
    r = drift + np.outer(mkt, betas) + idio
    idx = pd.bdate_range(start, periods=n_days)
    cols = [f"A{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)
