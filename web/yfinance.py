"""Stand-in for yfinance inside the browser build.

Browsers may not call Yahoo Finance directly (no CORS), so web/build.py publishes a price
snapshot with the site and this module answers `yf.download(...)` from it. The dashboard's
own data code runs unchanged on top. Only what the dashboard uses is implemented.

Files, relative to BASE:  bulk.npz      5 years of closes for every published stock and ETF
                          h/<SYM>.npz   one symbol's full history, fetched only when needed
                          intraday_*.npz, funds/*.csv, symbols.json, meta.json
"""
from __future__ import annotations

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BASE = os.environ.get("PORTFOLIO_ENGINE_DATA", "data")          # URL in the browser, folder in tests


def read(name: str) -> bytes:
    if not BASE.startswith(("http://", "https://")):
        return Path(BASE, name).read_bytes()
    from js import XMLHttpRequest             # Python runs in a web worker, where blocking requests are allowed
    x = XMLHttpRequest.new()
    x.open("GET", f"{BASE}/{name}", False)
    x.responseType = "arraybuffer"
    x.send()
    if x.status != 200:
        raise OSError(f"{name}: HTTP {x.status}")
    return x.response.to_bytes()


def pack(df: pd.DataFrame) -> bytes:
    """Prices as compressed float32 (7 significant digits), with the index as UTC seconds."""
    idx = pd.DatetimeIndex(df.index)
    utc = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
    b = io.BytesIO()
    np.savez_compressed(b, t=utc.values.astype("datetime64[s]").astype("int64"), v=df.to_numpy("float32"),
                        c=np.array(df.columns, dtype="U"), tz=np.array(str(idx.tz or "")))
    return b.getvalue()


def unpack(data: bytes) -> pd.DataFrame:
    z = np.load(io.BytesIO(data))
    idx = pd.DatetimeIndex(z["t"].astype("datetime64[s]"), name="Date")
    if tz := str(z["tz"]):
        idx = idx.tz_localize("UTC").tz_convert(tz)
    return pd.DataFrame(z["v"].astype("float64"), index=idx, columns=[str(c) for c in z["c"]])


@lru_cache(maxsize=1)
def _symbols() -> frozenset:
    return frozenset(json.loads(read("symbols.json")))


@lru_cache(maxsize=4)
def _table(name: str) -> pd.DataFrame:
    return unpack(read(name))


@lru_cache(maxsize=256)
def _history(symbol: str) -> pd.DataFrame:
    return unpack(read(f"h/{symbol}.npz"))


def _daily(tickers: list[str], since: pd.Timestamp) -> pd.DataFrame:
    bulk = _table("bulk.npz")
    inside = [t for t in tickers if t in bulk.columns] if since >= bulk.index[0] else []
    parts = [bulk[inside]] if inside else []
    parts += [_history(t) for t in tickers if t not in inside and t in _symbols()]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1).sort_index().loc[since:]
    return out[[t for t in tickers if t in out.columns]].dropna(how="all")


def download(tickers, start=None, end=None, period=None, interval="1d", **_) -> pd.DataFrame:
    tickers = list(dict.fromkeys([tickers] if isinstance(tickers, str) else tickers))
    if interval != "1d":
        t = _table({"5m": "intraday_1D.npz", "30m": "intraday_1W.npz"}[interval])
        out = t[[c for c in tickers if c in t.columns]]
    elif period:
        # Relative to the snapshot's last day, not today: a weekend or an old snapshot still has data.
        last = _table("bulk.npz").index[-1]
        n, unit = int(period[:-1]), period[-1]
        since = last - (pd.DateOffset(years=n) if unit == "y" else pd.Timedelta(days=n + 3))
        out = _daily(tickers, since)
    else:
        out = _daily(tickers, pd.Timestamp(start or "1900-01-01"))
        if end is not None and len(out):
            out = out.loc[out.index < pd.Timestamp(end)]
    if out.empty:
        return pd.DataFrame()
    return pd.concat({"Close": out}, axis=1)


class Ticker:
    def __init__(self, symbol: str):
        self.symbol = symbol

    def __getattr__(self, name):
        raise NotImplementedError(f"{name} is not part of the published snapshot")
