import numpy as np
import pandas as pd
import pytest

from portfolio_engine.research import alpha as A
from portfolio_engine.research.backtest import compare, make_strategy, run_backtest
from portfolio_engine.research.data import returns, synthetic_prices
from portfolio_engine.research.optimize import OPTIMIZERS, risk_parity
from portfolio_engine.research.risk import (ledoit_wolf_cov, pca_factor_model, risk_contributions,
                                            sample_cov)
from portfolio_engine.research.simulate import simulate


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(n_assets=6, n_days=252 * 4, seed=1)


@pytest.fixture(scope="module")
def cov(prices):
    return sample_cov(returns(prices))


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_optimizers_return_valid_long_only_weights(name, cov):
    mu = pd.Series(np.linspace(0.02, 0.08, len(cov)), index=cov.index)
    w = OPTIMIZERS[name](cov, mu=mu, max_weight=0.4)
    assert w.sum() == pytest.approx(1.0) and (w >= -1e-9).all()
    if name not in ("equal", "inverse_vol", "hrp"):
        assert w.max() <= 0.4 + 1e-6


def test_risk_parity_equalizes_risk(cov):
    rc = risk_contributions(risk_parity(cov), cov)
    assert rc.max() - rc.min() < 0.01


def test_ledoit_wolf_is_valid_shrinkage(prices):
    c, delta = ledoit_wolf_cov(returns(prices))
    assert 0 <= delta <= 1
    assert np.all(np.linalg.eigvalsh(c.values) > 0)


def test_pca_finds_the_market_factor(prices):
    fm = pca_factor_model(returns(prices), k=2)
    assert fm.explained[0] > fm.explained[1]
    assert fm.cov().shape == (6, 6)


def test_signals_have_no_lookahead(prices):
    full = A.momentum(prices)
    cut = A.momentum(prices.iloc[:600])
    pd.testing.assert_frame_equal(full.iloc[:600], cut)


def test_ic_detects_a_perfect_signal(prices):
    fwd = prices.shift(-21) / prices - 1
    ic = A.information_coefficient(fwd, prices, horizon=21)
    assert A.ic_summary(ic)["mean_ic"] == pytest.approx(1.0)


def test_backtest_strategy_never_sees_future(prices):
    seen = []
    def spy(window):
        seen.append(window.index[-1])
        return pd.Series(1 / window.shape[1], index=window.columns)
    res = run_backtest(prices, spy, lookback=252, rebalance="M")
    for last_seen, applied in zip(seen, res.weights.index):
        assert last_seen == applied            # decided with data up to the rebalance date only
    assert res.daily_returns.index[0] > prices.index[252]


def test_costs_reduce_returns(prices):
    strat = make_strategy("equal")
    free = run_backtest(prices, strat, cost_bps=0, rebalance="W")
    costly = run_backtest(prices, strat, cost_bps=50, rebalance="W")
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]


def test_compare_runs_every_optimizer(prices):
    table = compare(prices, ["equal", "hrp", "max_sharpe"], lookback=252, rebalance="Q")
    assert set(table.index) == {"equal", "hrp", "max_sharpe"}
    assert table["Sharpe"].notna().all()


@pytest.mark.parametrize("method", ["gbm", "bootstrap"])
def test_simulation_compounds_contributions(prices, method):
    w = pd.Series(1 / 6, index=prices.columns)
    res = simulate(prices, w, years=5, initial=1000, monthly=100, n_paths=500, method=method)
    s = res.summary()
    assert res.paths.shape == (500, 61)
    assert s["contributed"] == 1000 + 100 * 60
    assert s["p5"] < s["p50"] < s["p95"]


def test_zero_volatility_simulation_is_exact():
    idx = pd.bdate_range("2020-01-01", periods=800)
    flat = pd.DataFrame({"X": 100.0}, index=idx)
    res = simulate(flat, pd.Series({"X": 1.0}), years=1, initial=0, monthly=100, n_paths=3, method="bootstrap")
    assert res.paths[:, -1] == pytest.approx(1200)


# ------------------------------------------------------------------ never-sell backtest

def test_buy_only_never_sells_and_counts_contributions():
    from portfolio_engine.research.backtest import run_buy_only
    from portfolio_engine.research.data import synthetic_prices
    px = synthetic_prices(n_assets=3, n_days=252 * 3, seed=4)
    target = pd.Series([0.2, 0.3, 0.5], index=px.columns)
    start = pd.Series([0.8, 0.1, 0.1], index=px.columns)        # far from target
    res = run_buy_only(px, lambda w: target, start_weights=start, start_value=1000,
                       contribution=100, cost_bps=0)
    months = len(res.weights)
    assert res.contributed.iloc[-1] == pytest.approx(1000 + 100 * months)
    # time-weighted equity ignores contributions: same as holding the drifting mix
    assert res.equity.iloc[-1] < res.value.iloc[-1] / 1000
    # the heavy first holding is never sold: its dollar value only changes with its own price
    a, day0, last = px.columns[0], res.value.index[0], res.weights.index[-1]
    held_a = (start[a] * 1000) * px[a][last] / px[a][day0]
    assert res.weights.loc[last, a] * res.value[last] >= held_a - 1e-6
    # steering with new money pulls the mix toward target over time
    assert res.drift.iloc[-1] < res.drift.iloc[0]


def test_never_sell_with_no_contributions_is_buy_and_hold():
    from portfolio_engine.research.backtest import run_buy_only
    from portfolio_engine.research.data import synthetic_prices
    px = synthetic_prices(n_assets=2, n_days=252 * 2, seed=5)
    start = pd.Series([0.5, 0.5], index=px.columns)
    res = run_buy_only(px, lambda w: start, start_weights=start, start_value=1000,
                       contribution=0, cost_bps=0)
    growth = (px.iloc[-1] / px.loc[res.value.index[0]] * 500).sum()
    assert res.value.iloc[-1] == pytest.approx(growth, rel=1e-9)


# ------------------------------------------------------------ Sharpe / IR / IC metrics

def test_relative_stats_recover_known_beta_alpha_and_ir():
    from portfolio_engine.research.backtest import relative_stats
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=252 * 4)
    b = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    noise = pd.Series(rng.normal(0, 0.002, len(idx)), index=idx)
    r = 0.0002 + 0.8 * b + noise                        # beta 0.8, ~5% a year of alpha
    s = relative_stats(r, b)
    assert s["Beta"] == pytest.approx(0.8, abs=0.02)
    assert s["Alpha"] == pytest.approx(0.0002 * 252, abs=0.02)
    active = r - b
    assert s["Tracking error"] == pytest.approx(active.std() * np.sqrt(252))
    assert s["Info ratio"] == pytest.approx(active.mean() * 252 / s["Tracking error"])
    assert relative_stats(b, b)["Tracking error"] == 0       # the benchmark vs itself


def test_backtest_reports_info_ratio_against_benchmark(prices):
    px = prices.rename(columns={prices.columns[0]: "SPY"})
    res = run_backtest(px, make_strategy("equal"), lookback=126, benchmark="SPY")
    assert {"Sharpe", "Beta", "Alpha", "Tracking error", "Info ratio"} <= set(res.stats)
    assert "Info ratio" not in run_backtest(px, make_strategy("equal"), lookback=126).stats
    only_spy = run_backtest(px, lambda w: pd.Series({"SPY": 1.0}), lookback=126, cost_bps=0,
                            rebalance="D", benchmark="SPY").stats     # holds SPY from the first day
    # one flat day before the first trade (decide at the close, trade the next bar), so not exactly 1
    assert only_spy["Beta"] == pytest.approx(1, abs=0.01) and only_spy["Tracking error"] < 0.01


def test_ic_t_stat_accounts_for_overlap():
    ic = pd.Series(np.random.default_rng(3).normal(0.05, 0.2, 400))
    s1, s4 = A.ic_summary(ic), A.ic_summary(ic, overlap=4)
    assert s1["t_stat"] == pytest.approx(s1["ic_ir"] * np.sqrt(400))
    assert s4["t_stat"] == pytest.approx(s1["t_stat"] / 2)        # sqrt(4) fewer independent readings


def test_fundamental_law():
    assert A.fundamental_law_ir(0.05, 100, 12) == pytest.approx(0.05 * np.sqrt(1200))
    assert A.fundamental_law_ir(0.0, 50, 12) == 0
