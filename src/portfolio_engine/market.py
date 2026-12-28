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


def sector_weights(holdings_fn=None) -> dict[str, float]:
    """Each sector fund's share of the S&P 500.

    Primary: add up SPY's own daily holdings by which sector fund holds each company
    (exact, from the issuer). Fallback: Yahoo's sector weightings. Empty if both fail."""
    holdings_fn = holdings_fn or fund_holdings
    try:
        spy = holdings_fn("SPY").set_index("symbol")["weight"]
        out = {}
        for fund in SECTOR_FUNDS:
            members = holdings_fn(fund)["symbol"]
            out[fund] = float(spy.reindex(members).fillna(0).sum())
        total = sum(out.values())
        if total > 0.9:                                    # nearly every SPY dollar was placed
            return {k: v / total for k, v in out.items()}
    except Exception:
        pass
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


# ------------------------------------------------------------------ every company, by sector

# The sector funds' issuer publishes each fund's complete daily holdings. Every S&P 500
# company sits in exactly one of the 11 funds, so together they map the whole index.
SSGA_HOLDINGS = "https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-{}.xlsx"


HOLDINGS_READER = None      # browser build: reads a file from the published snapshot (web/main.py)


def fund_holdings(fund: str, timeout: int = 30) -> pd.DataFrame:
    """Every holding of a SPDR sector fund: symbol, name, weight in the fund (sums to ~1)."""
    import io
    if HOLDINGS_READER:
        return pd.read_csv(io.BytesIO(HOLDINGS_READER(f"funds/{fund}.csv")), keep_default_na=False)
    import urllib.request
    req = urllib.request.Request(SSGA_HOLDINGS.format(fund.lower()),
                                 headers={"User-Agent": "Mozilla/5.0 (portfolio-engine)"})
    data = urllib.request.urlopen(req, timeout=timeout).read()
    return parse_fund_holdings(pd.read_excel(io.BytesIO(data), header=None))


def parse_fund_holdings(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse the issuer's spreadsheet: a few header lines, then Name / Ticker / ... / Weight."""
    header = raw.index[raw[0].astype(str).str.strip().eq("Name")]
    if not len(header):
        raise ValueError("unexpected holdings file layout")
    h = header[0]
    cols = [str(c).strip() for c in raw.iloc[h]]
    df = raw.iloc[h + 1:].copy()
    df.columns = cols
    df = df.rename(columns={"Name": "name", "Ticker": "symbol", "Weight": "weight"})
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df[df["symbol"].str.match(r"^[A-Z][A-Z.]{0,5}$") & df["weight"].gt(0)]     # drops cash, futures, blanks
    df["symbol"] = df["symbol"].str.replace(".", "-", regex=False)                    # BRK.B -> BRK-B (Yahoo)
    df["name"] = df["name"].astype(str).str.title().str.replace(r"\bInc\b\.?", "Inc", regex=True)
    df["weight"] = df["weight"] / df["weight"].sum()
    return df[["symbol", "name", "weight"]].reset_index(drop=True)


def index_map(weights: dict[str, float] | None = None, holdings_fn=fund_holdings) -> pd.DataFrame:
    """Every S&P 500 company with its sector and its share of the whole index.
    Falls back to the top-10 list for any fund whose full file can't be read."""
    weights = weights or {f: 1 / len(SECTOR_FUNDS) for f in SECTOR_FUNDS}
    parts = []
    for fund, (sector, _) in SECTOR_FUNDS.items():
        try:
            h = holdings_fn(fund)
        except Exception:
            try:
                h = top_holdings(fund, 10)
                h["weight"] = h["weight"] / h["weight"].sum()
            except Exception:
                continue
        parts.append(h.assign(fund=fund, sector=sector, index_weight=h["weight"] * weights.get(fund, 0.0)))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def bulk_history(symbols: list[str], period: str = "1y") -> pd.DataFrame:
    """Daily closes for many symbols at once; stragglers are retried one by one."""
    yf = _yf()
    syms = list(dict.fromkeys(symbols))
    raw = yf.download(syms, period=period, auto_adjust=True, progress=False, threads=True)
    close = raw["Close"] if raw is not None and not raw.empty else pd.DataFrame()
    if not hasattr(close, "columns"):
        close = close.to_frame(syms[0])
    missing = [s for s in syms if s not in close.columns or close[s].isna().all()]
    for s in missing[:40]:
        try:
            one = yf.download([s], period=period, auto_adjust=True, progress=False, threads=False)["Close"]
            close[s] = one.squeeze()
        except Exception:
            pass
    return close.ffill()


UNIVERSES = {
    "sp500": "S&P 500 (~500 large caps, via the 11 sector funds)",
    "sp1500": "S&P Composite 1500 (~1,500 large, mid and small caps, via SPTM)",
}


def universe(name: str = "sp1500", holdings_fn=fund_holdings) -> pd.DataFrame:
    """Every company in a stock universe: symbol, name, sector ("" when unknown).

    sp500 comes from the sector funds, so every row has a sector. sp1500 is the
    SPDR Portfolio S&P 1500 fund's holdings, with sectors filled in for its S&P 500 part."""
    if name not in UNIVERSES:
        raise ValueError(f"unknown universe {name!r}; choose from {', '.join(UNIVERSES)}")
    big = index_map(holdings_fn=holdings_fn)
    big = big[["symbol", "name", "sector"]] if len(big) else pd.DataFrame(columns=["symbol", "name", "sector"])
    if name == "sp500":
        out = big
    else:
        allx = holdings_fn("SPTM")[["symbol", "name"]]
        out = allx.merge(big[["symbol", "sector"]], on="symbol", how="left")
        out = pd.concat([out, big[~big["symbol"].isin(allx["symbol"])]], ignore_index=True)
    out["sector"] = out["sector"].fillna("")
    return out.drop_duplicates("symbol").reset_index(drop=True)


def chunked_history(symbols: list[str], period: str = "2y", chunk: int = 200,
                    fetch=None) -> pd.DataFrame:
    """Daily closes for a very large list, downloaded `chunk` symbols at a time so one
    huge request can't time out or get throttled as a whole."""
    fetch = fetch or bulk_history
    syms = list(dict.fromkeys(symbols))
    parts = []
    for i in range(0, len(syms), chunk):
        try:
            parts.append(fetch(syms[i:i + chunk], period))
        except Exception:
            continue
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1).sort_index()
    return out.loc[:, ~out.columns.duplicated()].dropna(axis=1, how="all")


INTRADAY = {"1D": ("1d", "5m"), "1W": ("5d", "30m")}


def intraday(symbols: list[str], period: str) -> pd.DataFrame:
    """Intraday closes for the 1D (5-minute) or 1W (30-minute) view; empty for other periods."""
    if period not in INTRADAY:
        return pd.DataFrame()
    span, step = INTRADAY[period]
    raw = _yf().download(list(dict.fromkeys(symbols)), period=span, interval=step, auto_adjust=True,
                         progress=False, threads=True, prepost=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if not hasattr(close, "columns"):
        close = close.to_frame(symbols[0])
    return close.ffill()


# ------------------------------------------------------------------ breakdown math

def contributions(m: pd.DataFrame, period: str) -> pd.DataFrame:
    """Each company's contribution to the index's move: its share of the index × its return.
    Summed over every company this approximates the index's own return, in % points."""
    out = m[["symbol", "name", "sector", "index_weight", period]].dropna(subset=[period]).copy()
    out["contribution"] = out["index_weight"] * out[period]
    return out.sort_values("contribution", ascending=False).reset_index(drop=True)


def segments(df: pd.DataFrame, weight: str, ret: str, label: str, *, min_share: float = 0.015,
             max_named: int = 14) -> pd.DataFrame:
    """Pieces of one proportional bar: each row's share of the total, largest first. Pieces
    smaller than `min_share` (or past the first `max_named`) merge into one "+N more" piece,
    whose return is the weighted average of what it holds."""
    d = df[[label, weight, ret]].dropna(subset=[weight]).copy()
    d = d[d[weight] > 0].sort_values(weight, ascending=False)
    total = d[weight].sum()
    if total <= 0:
        return pd.DataFrame(columns=["label", "share", "ret", "count"])
    d["share"] = d[weight] / total
    keep = (d["share"] >= min_share) & (np.arange(len(d)) < max_named)
    named = d[keep]
    rest = d[~keep]
    out = pd.DataFrame({"label": named[label], "share": named["share"], "ret": named[ret], "count": 1})
    if len(rest):
        w = rest["share"]
        r = (rest[ret].fillna(0) * w).sum() / w.sum() if w.sum() > 0 else np.nan
        out = pd.concat([out, pd.DataFrame([{"label": f"+{len(rest)} more", "share": float(w.sum()),
                                             "ret": r, "count": len(rest)}])], ignore_index=True)
    return out.reset_index(drop=True)
