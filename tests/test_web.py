"""The browser build: the price snapshot reader, holdings editor format, and what may be published."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.brokers.manual import ManualBroker
from portfolio_engine.config import ConfigError
from portfolio_engine.dashboard import web as W

WEB = Path(__file__).resolve().parent.parent / "web"


def load(name):
    spec = importlib.util.spec_from_file_location(f"web_{name}", WEB / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def snap(tmp_path):
    yf = load("yfinance")
    yf.BASE = str(tmp_path)
    days = pd.bdate_range("2015-01-01", "2026-06-30")
    px = pd.DataFrame({"AAA": np.linspace(10, 20, len(days)), "BBB": np.linspace(50, 40, len(days))}, index=days)
    (tmp_path / "h").mkdir()
    (tmp_path / "bulk.npz").write_bytes(yf.pack(px.iloc[-1300:]))
    for s in px:
        (tmp_path / "h" / f"{s}.npz").write_bytes(yf.pack(px[[s]]))
    (tmp_path / "symbols.json").write_text(json.dumps(list(px)))
    return yf, px


def test_snapshot_download_matches_the_prices_it_was_built_from(snap):
    yf, px = snap
    old = yf.download(["BBB", "AAA"], start="2016-01-01")["Close"]          # older than the bulk file
    assert list(old.columns) == ["BBB", "AAA"]
    np.testing.assert_allclose(old, px.loc["2016-01-01":, ["BBB", "AAA"]], rtol=1e-6)
    week = yf.download("AAA", period="7d")["Close"]
    assert week.index[-1] == px.index[-1] and len(week) >= 5
    assert list(yf.download(["AAA", "NOPE"], period="5d")["Close"].columns) == ["AAA"]
    assert yf.download(["NOPE"], start="2016-01-01").empty


def test_intraday_index_keeps_its_timezone():
    yf = load("yfinance")
    df = pd.DataFrame({"AAA": [1.0, 2.0]}, index=pd.date_range("2026-06-30 09:30", periods=2, freq="5min",
                                                               tz="America/New_York"))
    assert (yf.unpack(yf.pack(df)).index == df.index).all()


def test_editor_rows_round_trip_through_a_holdings_file(tmp_path):
    rows = [{"symbol": " vti ", "type": "Stock / ETF", "quantity": 1.5},
            {"symbol": "VTI", "type": "Stock / ETF", "quantity": 1.0},
            {"symbol": "BTC", "type": "Crypto", "quantity": 0.01},
            {"symbol": "X", "type": "Stock / ETF", "quantity": float("nan")}, {"symbol": None, "quantity": 3}]
    f = tmp_path / "holdings.yaml"
    f.write_text(W.to_yaml(rows, 25))
    b = ManualBroker(f, price_fn=lambda inst: {i.key: 1.0 for i in inst})
    b.connect()
    s = b.snapshot([])
    assert s.cash == 25 and [p.quantity for p in s.positions.values()] == [2.5, 0.01]
    assert W.from_yaml(f.read_text()) == ([{"symbol": "VTI", "type": "Stock / ETF", "quantity": 2.5},
                                          {"symbol": "BTC", "type": "Crypto", "quantity": 0.01}], 25.0)


@pytest.mark.parametrize("bad", ["just text", "positions: [{symbol: AAA}]", "a: [", "positions: [{quantity: 2}]"])
def test_a_bad_import_is_reported_not_fatal(bad):
    with pytest.raises(ConfigError):
        W.from_yaml(bad)


def test_private_files_cannot_be_published():
    build = load("build")
    assert all(map(build.is_private, ["holdings.yaml", "x/holdings.scenarios.yaml", "config.yaml", "logs/a.txt"]))
    assert not build.is_private("holdings.example.yaml")
