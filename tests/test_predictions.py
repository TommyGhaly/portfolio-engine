"""Universe-wide forecasts, universe listing and chunked downloads. No network."""
import numpy as np
import pandas as pd
import pytest

from portfolio_engine import market as M
from portfolio_engine.dashboard import views as V
from portfolio_engine.research import alpha as A
from portfolio_engine.research.data import synthetic_prices


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(n_assets=40, n_days=252 * 3, seed=3)


def test_forecast_table_ranks_every_stock_with_enough_history(prices):
    px = prices.copy()
    px.iloc[:-100, 0] = np.nan                      # too new to have 12-1 momentum
    table, info = A.forecast_table(px, {"momentum": 1.0}, ic=0.05)
    assert info["scored"] == 39 and info["dropped_short_history"] == 1
    assert px.columns[0] not in table.index
    assert list(table["rank"]) == list(range(1, 40))
    assert table["score"].is_monotonic_decreasing
    assert table["percentile"].iloc[0] == 1 and table["percentile"].iloc[-1] == 0
    # Grinold: forecast = IC × horizon vol × score, so the sign follows the score
    assert (np.sign(table["forecast"]) == np.sign(table["score"])).all()


def test_forecast_uses_measured_ic_and_floors_it_at_zero(prices):
    table, info = A.forecast_table(prices, {"momentum": 1.0})
    assert "hist_mean_ic" in info
    assert info["ic_used"] == pytest.approx(max(0.0, info["hist_mean_ic"]))
    if info["ic_used"] == 0:
        assert (table["forecast"] == 0).all()


def test_perfect_signal_gets_positive_measured_ic():
    # Each stock grows at its own steady rate, so last year's winners keep winning.
    idx = pd.bdate_range("2020-01-01", periods=252 * 3)
    rng = np.random.default_rng(0)
    rates = np.linspace(-0.0005, 0.0015, 20)
    noise = rng.normal(0, 0.002, (len(idx), 20))
    px = pd.DataFrame(100 * np.exp(np.cumsum(rates + noise, axis=0)), index=idx,
                      columns=[f"S{i}" for i in range(20)])
    table, info = A.forecast_table(px, {"momentum": 1.0})
    assert info["hist_mean_ic"] > 0.5 and info["ic_used"] > 0
    assert table.index[0] == "S19" and table["forecast"].iloc[0] > 0


def test_forecast_table_empty_when_too_few_stocks(prices):
    table, info = A.forecast_table(prices.iloc[:, :2], {"momentum": 1.0})
    assert table.empty and info["scored"] == 0


def _fake_holdings(fund):
    if fund == "SPTM":
        return pd.DataFrame({"symbol": ["AAA", "BBB", "MID"], "name": ["A", "B", "Mid Co"],
                             "weight": [0.5, 0.3, 0.2]})
    first = list(M.SECTOR_FUNDS)[0]
    if fund == first:
        return pd.DataFrame({"symbol": ["AAA", "BBB"], "name": ["A", "B"], "weight": [0.6, 0.4]})
    raise OSError("offline")


def test_universe_sp1500_adds_mid_caps_with_blank_sector(monkeypatch):
    monkeypatch.setattr(M, "top_holdings", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    u = M.universe("sp1500", holdings_fn=_fake_holdings)
    assert list(u["symbol"]) == ["AAA", "BBB", "MID"]
    sector = list(M.SECTOR_FUNDS.values())[0][0]
    assert u.set_index("symbol")["sector"].to_dict() == {"AAA": sector, "BBB": sector, "MID": ""}
    assert list(M.universe("sp500", holdings_fn=_fake_holdings)["symbol"]) == ["AAA", "BBB"]
    with pytest.raises(ValueError):
        M.universe("nasdaq", holdings_fn=_fake_holdings)


def test_chunked_history_merges_chunks_and_skips_failures():
    idx = pd.bdate_range("2024-01-01", periods=5)
    calls = []

    def fetch(syms, period):
        calls.append(list(syms))
        if "BAD" in syms:
            raise RuntimeError("throttled")
        return pd.DataFrame({s: 1.0 for s in syms}, index=idx)

    out = M.chunked_history(["A", "B", "C", "BAD", "D", "A"], chunk=2, fetch=fetch)
    assert calls == [["A", "B"], ["C", "BAD"], ["D"]]
    assert list(out.columns) == ["A", "B", "D"]


def test_prediction_rows_labels_names_and_sectors(prices):
    uni = pd.DataFrame({"symbol": prices.columns, "name": [f"Co {c}" for c in prices.columns],
                        "sector": "Tech"})
    rows, info = V.prediction_rows(prices, uni, {"momentum": 1.0, "low_vol": 1.0})
    assert len(rows) == info["scored"] == prices.shape[1]
    assert {"symbol", "name", "sector", "z_momentum", "z_low_vol"} <= set(rows.columns)
    assert (rows["name"] == "Co " + rows["symbol"]).all()


def test_ties_at_the_cap_are_broken_by_the_uncapped_score():
    # 200 flat-ish stocks plus 3 huge winners: all three clip to +3, but the biggest should rank first.
    idx = pd.bdate_range("2020-01-01", periods=252 * 2)
    rng = np.random.default_rng(1)
    rates = np.r_[np.zeros(200), 0.004, 0.006, 0.008]
    px = pd.DataFrame(100 * np.exp(np.cumsum(rates + rng.normal(0, 0.001, (len(idx), 203)), axis=0)),
                      index=idx, columns=[f"S{i}" for i in range(203)])
    table, _ = A.forecast_table(px, {"momentum": 1.0}, ic=0.05)
    top = table.head(3)
    assert (top["score"] == 3.0).all()
    assert list(top.index) == ["S202", "S201", "S200"]
    assert top["raw_score"].is_monotonic_decreasing and table.index.name == "symbol"
