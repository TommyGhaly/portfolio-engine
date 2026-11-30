from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252
CACHE = Path("data/cache")


def load_csv(path: str | Path) -> pd.DataFrame:
    """CSV with a date column first and one adjusted-close column per ticker."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index().dropna(how="all")


class DataError(RuntimeError):
    pass


def _missing(px: pd.DataFrame, tickers: list[str]) -> list[str]:
    return [t for t in tickers if t not in px.columns or px[t].notna().sum() == 0]


def _fetch(yf, tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    # threads=False: yfinance's parallel downloads collide on its internal
    # SQLite cache ("database is locked") and silently drop tickers.
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        return raw["Close"]
    return raw[["Close"]].rename(columns={"Close": tickers[0]})


def download(tickers: list[str], start: str = "2010-01-01", end: str | None = None,
             cache: bool = True, retries: int = 3) -> pd.DataFrame:
    """Adjusted closes from Yahoo Finance (needs the optional `yfinance` extra).

    Fails loudly if any ticker can't be fetched, and only caches complete data,
    so a partial download can never quietly shrink your universe."""
    tickers = list(dict.fromkeys(tickers))
    stamp = end or date.today().isoformat()          # open-ended pulls refresh daily
    key = CACHE / f"{'_'.join(sorted(tickers))}_{start}_{stamp}.csv"
    if cache and key.exists():
        cached = load_csv(key)
        if not _missing(cached, tickers):
            return cached[tickers]
    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError("pip install -e '.[data]' to download prices, or pass --prices a CSV") from e

    px = _fetch(yf, tickers, start, end)
    for attempt in range(retries):
        missing = _missing(px, tickers)
        if not missing:
            break
        time.sleep(1 + attempt)
        for t in missing:                              # retry stragglers one at a time
            got = _fetch(yf, [t], start, end)
            if t in got.columns and got[t].notna().any():
                px = got[[t]] if px.empty else px.drop(columns=t, errors="ignore").join(got[[t]], how="outer")
    missing = _missing(px, tickers)
    if missing:
        raise DataError(f"Could not download prices for {', '.join(missing)} after {retries} retries. "
                        "Check the symbols, or try again in a minute.")

    px = px[tickers].sort_index().dropna(how="all")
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
