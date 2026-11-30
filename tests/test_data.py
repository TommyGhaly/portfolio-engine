"""download() with a fake yfinance: no network, deterministic failures."""
import sys
import types

import pandas as pd
import pytest

import portfolio_engine.research.data as D

IDX = pd.bdate_range("2024-01-01", periods=5)


def fake_yf(fail_counts: dict[str, int]):
    """Each ticker returns NaN for its first N requests, then real prices."""
    calls = {t: 0 for t in fail_counts}

    def download(tickers, **kw):
        assert kw.get("threads") is False
        cols = {}
        for t in tickers:
            calls[t] += 1
            ok = calls[t] > fail_counts[t]
            cols[("Close", t)] = [100.0 + i for i in range(5)] if ok else [float("nan")] * 5
        return pd.DataFrame(cols, index=IDX)

    mod = types.ModuleType("yfinance")
    mod.download = download
    return mod, calls


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(D.time, "sleep", lambda s: None)


def test_flaky_ticker_is_retried_and_recovered(monkeypatch):
    mod, calls = fake_yf({"SPY": 0, "TLT": 1})
    monkeypatch.setitem(sys.modules, "yfinance", mod)
    px = D.download(["SPY", "TLT"], start="2024-01-01")
    assert list(px.columns) == ["SPY", "TLT"]
    assert px["TLT"].notna().all()
    assert calls["TLT"] == 2


def test_permanent_failure_raises_and_is_not_cached(monkeypatch, tmp_path):
    mod, _ = fake_yf({"SPY": 0, "TLT": 99})
    monkeypatch.setitem(sys.modules, "yfinance", mod)
    with pytest.raises(D.DataError, match="TLT"):
        D.download(["SPY", "TLT"], start="2024-01-01")
    assert not (tmp_path / "cache").exists() or not any((tmp_path / "cache").iterdir())


def test_incomplete_cache_file_is_ignored(monkeypatch):
    mod, calls = fake_yf({"SPY": 0, "TLT": 0})
    monkeypatch.setitem(sys.modules, "yfinance", mod)
    first = D.download(["SPY", "TLT"], start="2024-01-01")
    key = next(D.CACHE.iterdir())
    first.assign(TLT=float("nan")).to_csv(key)          # simulate the old bad cache
    again = D.download(["SPY", "TLT"], start="2024-01-01")
    assert again["TLT"].notna().all()
    assert calls["SPY"] == 2                              # re-downloaded, not trusted
