"""Dashboard data layer: no Streamlit, no network, no broker."""
import json

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.config import parse_config
from portfolio_engine.dashboard import views as V
from portfolio_engine.models import Instrument, Position, Snapshot
from portfolio_engine.research.data import synthetic_prices


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(n_assets=5, n_days=252 * 3, seed=2)


def test_research_view_shapes(prices):
    rv = V.research_view(prices, ["equal", "hrp"], rebalance="Q")
    assert list(rv.equity.columns) == ["equal", "hrp"]
    assert set(rv.stats.index) == {"equal", "hrp"}
    assert (rv.drawdown <= 1e-12).all().all()
    assert rv.weights["hrp"].sum(axis=1).round(6).eq(1).all()


def test_current_allocation_sums_to_one(prices):
    a = V.current_allocation(prices, "risk_parity")
    assert a["weight"].sum() == pytest.approx(1)
    assert a["risk_share"].sum() == pytest.approx(1)
    assert a.attrs["vol"] > 0 and a.attrs["uses_forecasts"] is False


def test_simulation_bands_are_ordered(prices):
    w = pd.Series(0.2, index=prices.columns)
    bands, summ = V.simulation_bands(prices, w, years=3, initial=1000, monthly=100,
                                     n_paths=300, engine="bootstrap")
    assert len(bands) == 37
    assert (bands["p5"] <= bands["p50"]).all() and (bands["p50"] <= bands["p95"]).all()
    assert bands["contributed"].iloc[-1] == summ["contributed"] == 1000 + 100 * 36


def test_signal_quality_has_every_signal(prices):
    roll, summ = V.signal_quality(prices)
    assert set(summ.index) == {"momentum", "reversal", "low_vol", "trend"}
    assert summ["n"].gt(0).all()


def test_account_view(tmp_path):
    cfg = parse_config({"targets": [{"symbol": "AAA", "weight": 0.5}, {"symbol": "BBB", "weight": 0.5}],
                        "cash_buffer_usd": 0, "fractional": True,
                        "guardrails": {"require_market_open": False, "max_order_usd": 300}})
    a, b, z = Instrument("AAA"), Instrument("BBB"), Instrument("ZZZ")
    snap = Snapshot(cash=500, positions={a.key: Position(a, 5, 100.0), z.key: Position(z, 1, 9.0)},
                    prices={a.key: 100.0, b.key: 50.0})
    av = V.account_view(cfg, snap, halt_file=tmp_path / "HALT")
    assert av.drift.set_index("symbol")["current %"].round(1).to_dict() == {"AAA": 50.0, "BBB": 0.0}
    assert av.next_orders["symbol"].tolist() == ["BBB"]
    assert "max_order_usd" in av.guardrail_msg          # $500 order > $300 cap is surfaced
    assert av.untargeted["symbol"].tolist() == ["ZZZ"]
    assert av.halted is False


def test_ledger_view(tmp_path):
    p = tmp_path / "ledger.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"ts": "t1", "event": "run_submitted", "fingerprint": "f", "orders": ["x", "y"]},
        {"ts": "t2", "event": "order_result", "fingerprint": "f", "order": "x", "status": "Filled",
         "filled": 1, "avg_price": 10.0},
    ]))
    runs, fills = V.ledger_view(p)
    assert runs["orders"].tolist() == [2] and fills["status"].tolist() == ["Filled"]
    assert all(df.empty for df in V.ledger_view(tmp_path / "missing.jsonl"))


# ------------------------------------------------------------------ holdings risk

def _risk_setup(prices, cash=100.0):
    px = prices.copy()
    px.columns = ["SPY", "AAA", "BBB", "CCC", "DDD"]
    held = [(Instrument("AAA"), 3), (Instrument("BBB"), 2), (Instrument("SPY"), 1)]
    pos = {i.key: Position(i, q, float(px[i.symbol].iloc[-1])) for i, q in held}
    priv = Instrument("PRIV")
    pos[priv.key] = Position(priv, 7, 10.0)          # private company: priced, no history
    return px, Snapshot(cash=cash, positions=pos)


def test_holdings_risk_math(prices):
    px, snap = _risk_setup(prices)
    hr = V.holdings_risk(snap, px)
    t = hr.table.set_index("symbol")
    assert t.loc["SPY", "beta to SPY"] == pytest.approx(1)           # benchmark vs itself
    assert t["weight"].sum() == pytest.approx(1)
    assert t["risk share"].sum() == pytest.approx(1)
    # portfolio beta is the value-weighted average of holding betas
    assert hr.stats["beta"] == pytest.approx((t["weight"] * t["beta to SPY"]).sum())
    assert hr.stats["cvar_1d"] >= hr.stats["var_1d"] > 0
    assert hr.stats["max drawdown"] <= 0
    assert hr.total_value == pytest.approx(hr.measured_value + 100 + 70)


def test_holdings_risk_reports_unmeasurable_holdings(prices):
    px, snap = _risk_setup(prices)
    hr = V.holdings_risk(snap, px)
    assert hr.excluded.to_dict("records") == [
        {"symbol": "PRIV", "value $": 70.0, "reason": "no public price history"}]
    # cash dilutes risk; the unmeasured holding is not assumed riskless
    share = hr.measured_value / (hr.measured_value + 100)
    assert hr.stats["vol with cash"] == pytest.approx(hr.stats["annual vol"] * share)


def test_holdings_risk_needs_benchmark(prices):
    px, snap = _risk_setup(prices)
    with pytest.raises(ValueError, match="benchmark"):
        V.holdings_risk(snap, px.drop(columns="SPY"))


# ------------------------------------------------------------------ diversification

def _div_setup(prices):
    px, snap = _risk_setup(prices)          # holds AAA, BBB, SPY (+ PRIV, unmeasured)
    rng = np.random.default_rng(7)
    # a candidate uncorrelated with everything: should cut volatility the most
    px["ZERO"] = 100 * np.cumprod(1 + rng.normal(0, 0.003, len(px)))
    return px, snap


def test_diversification_ranks_uncorrelated_fund_first(prices):
    px, snap = _div_setup(prices)
    hr = V.holdings_risk(snap, px)
    dv = V.diversification_view(hr, px, amount=200,
                                candidates={"ZERO": "uncorrelated", "CCC": "stock", "AAA": "already held"})
    c = dv.candidates
    assert c["symbol"].tolist() == ["ZERO", "CCC"]                  # held fund skipped, best first
    assert c.loc[0, "vol change"] < 0
    assert abs(c.loc[0, "corr to your mix"]) < 0.2
    assert dv.current["vol"] == pytest.approx(hr.stats["annual vol"])
    assert 1 <= dv.current["effective_bets"] <= 3


def test_rebalanced_weights_sum_to_one_and_lower_risk(prices):
    px, snap = _div_setup(prices)
    dv = V.diversification_view(V.holdings_risk(snap, px), px, amount=100, candidates={})
    assert dv.candidates.empty
    assert dv.rebalanced.sum().round(6).eq(1).all()
    vols = dv.rebalanced.attrs["vol"]
    assert vols["min_var"] <= vols["current"] + 1e-9


def test_effective_bets():
    assert V.effective_bets(pd.Series([0.25] * 4)) == pytest.approx(4)
    assert V.effective_bets(pd.Series([1.0, 0, 0])) == pytest.approx(1)


def test_research_view_fixed_mix(prices):
    w = pd.Series({prices.columns[0]: 0.7, prices.columns[1]: 0.3})
    rv = V.research_view(prices, ["equal"], rebalance="Q", fixed={"your mix": w})
    assert list(rv.equity.columns) == ["your mix", "equal"]
    held = rv.weights["your mix"].iloc[-1]
    assert held[prices.columns[0]] == pytest.approx(0.7) and held.iloc[2:].sum() == 0
