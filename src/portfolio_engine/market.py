"""Market overview data: indices, the 11 S&P 500 sectors, and each sector's biggest companies.

Sectors are the SPDR sector funds (XLK, XLF, ...). Their size in the market comes from
SPY's sector weights, and each sector's "big players" are that fund's top holdings, so
both stay current without a hand-maintained list. Everything is read-only market data
from Yahoo Finance (quotes can be ~15 min delayed).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

INDICES = {"SPY": "S&P 500", "QQQ": "Nasdaq 100", "DIA": "Dow 30", "IWM": "Russell 2000"}

# fund: (display name, key in SPY's sector_weightings)
SECTOR_FUNDS = {
    "XLK": ("Technology", "technology"),
    "XLF": ("Financials", "financial_services"),
    "XLV": ("Health care", "healthcare"),
    "XLY": ("Consumer discretionary", "consumer_cyclical"),
    "XLC": ("Communication", "communication_services"),
    "XLI": ("Industrials", "industrials"),
    "XLP": ("Consumer staples", "consumer_defensive"),
    "XLE": ("Energy", "energy"),
    "XLU": ("Utilities", "utilities"),
    "XLRE": ("Real estate", "realestate"),
    "XLB": ("Materials", "basic_materials"),
}

PERIODS = {"1D": "Today", "1W": "1 week", "1M": "1 month", "3M": "3 months", "YTD": "Year to date",
           "1Y": "1 year"}


def _yf():
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    return yf


def sector_weights() -> dict[str, float]:
    """Each sector fund's share of the S&P 500 (from SPY). Empty if unavailable."""
    try:
        w = _yf().Ticker("SPY").funds_data.sector_weightings or {}
    except Exception:
        return {}
    out = {etf: float(w.get(key, 0.0)) for etf, (_, key) in SECTOR_FUNDS.items()}
    total = sum(out.values())
    return {k: v / total for k, v in out.items()} if total else {}


def top_holdings(fund: str, n: int = 10) -> pd.DataFrame:
    """A fund's largest holdings: symbol, name, weight in the fund."""
    th = _yf().Ticker(fund).funds_data.top_holdings
    df = th.reset_index().rename(columns={"Symbol": "symbol", "Name": "name", "Holding Percent": "weight"})
    df["symbol"] = df["symbol"].astype(str).str.replace(".", "-", regex=False)   # BRK.B -> BRK-B
    df["name"] = df["name"].astype(str).str.replace(r"\s+(Ordinary Shares|Class [A-Z]).*$", "", regex=True)
    return df[["symbol", "name", "weight"]].head(n).reset_index(drop=True)


def market_caps(symbols: list[str]) -> dict[str, float]:
    yf = _yf()
    out = {}
    for s in symbols:
        try:
            out[s] = float(yf.Ticker(s).fast_info["marketCap"])
        except Exception:
            pass
    return out


def history(symbols: list[str], days: int = 400) -> pd.DataFrame:
    """Daily closes (dividends included) for the last `days` calendar days."""
    yf = _yf()
    start = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    raw = yf.download(list(dict.fromkeys(symbols)), start=start, auto_adjust=True, progress=False,
                      threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if not hasattr(close, "columns"):
        close = close.to_frame(symbols[0])
    return close.ffill()


def period_returns(closes: pd.DataFrame, quotes: dict[str, tuple[float, float]] | None = None,
                   today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return over each period in PERIODS, one row per symbol.

    1D uses live quotes (price vs. previous close) when given; longer periods compare
    the latest price with the close on or before the period's start."""
    today = pd.Timestamp(today or closes.index[-1]).normalize()
    starts = {"1W": today - pd.Timedelta(days=7), "1M": today - pd.DateOffset(months=1),
              "3M": today - pd.DateOffset(months=3), "YTD": pd.Timestamp(today.year, 1, 1) - pd.Timedelta(days=1),
              "1Y": today - pd.DateOffset(years=1)}
    rows = {}
    for s in closes.columns:
        c = closes[s].dropna()
        if c.empty:
            continue
        last = quotes[s][0] if quotes and s in quotes else float(c.iloc[-1])
        prev = quotes[s][1] if quotes and s in quotes else (float(c.iloc[-2]) if len(c) > 1 else last)
        row = {"price": last, "1D": last / prev - 1 if prev else np.nan}
        for k, d in starts.items():
            base = c.loc[:d]
            row[k] = last / float(base.iloc[-1]) - 1 if len(base) else np.nan
        rows[s] = row
    return pd.DataFrame(rows).T[["price"] + list(PERIODS)]
