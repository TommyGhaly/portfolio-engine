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
    for k in ("sharpe", "sortino", "alpha", "tracking error", "info ratio", "benchmark sharpe"):
        assert np.isfinite(hr.stats[k]), k
    assert hr.stats["tracking error"] > 0
    assert hr.total_value == pytest.approx(hr.measured_value + 70)   # cash is inside "measured"
    cash = t.loc["Cash"]
    assert cash["value $"] == pytest.approx(100) and cash["annual vol"] == 0 and cash["risk share"] == 0


def test_cash_is_a_zero_risk_holding(prices):
    px, snap = _risk_setup(prices)
    with_cash = V.holdings_risk(snap, px)
    invested = V.holdings_risk(snap, px, include_cash=False)
    share = invested.measured_value / (invested.measured_value + 100)
    s = with_cash.stats
    # zero-variance cash scales volatility and beta by the invested share, exactly
    assert s["annual vol"] == pytest.approx(invested.stats["annual vol"] * share)
    assert s["beta"] == pytest.approx(invested.stats["beta"] * share)
    assert s["max drawdown"] >= invested.stats["max drawdown"]              # shallower with cash
    assert s["invested vol"] == pytest.approx(invested.stats["annual vol"])
    assert "Cash" not in invested.table["symbol"].tolist()
    assert "Cash" not in with_cash.corr.columns                             # no correlation for cash


def test_holdings_risk_reports_unmeasurable_holdings(prices):
    px, snap = _risk_setup(prices)
    hr = V.holdings_risk(snap, px)
    assert hr.excluded.to_dict("records") == [
        {"symbol": "PRIV", "value $": 70.0, "reason": "no public price history"}]
    # the unmeasured holding is not assumed riskless: it isn't in the weights at all
    assert "PRIV" not in hr.table["symbol"].tolist()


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
    hr = V.holdings_risk(snap, px, include_cash=False)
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
    dv = V.diversification_view(V.holdings_risk(snap, px, include_cash=False), px, amount=100,
                                candidates={})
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


def test_never_sell_view_has_dollars_beta_and_drift(prices):
    px = prices.copy()
    px.columns = ["SPY", "AAA", "BBB", "CCC", "DDD"]
    start = pd.Series({"SPY": 0.5, "AAA": 0.5})
    rv = V.never_sell_view(px, ["equal"], start_weights=start, start_value=1000, contribution=100,
                           fixed={"your mix": start})
    assert set(rv.stats.index) == {"your mix", "equal"}
    assert {"Beta", "Final value", "Avg. drift"} <= set(rv.stats.columns)
    assert rv.value["equal"].iloc[-1] == pytest.approx(rv.stats.loc["equal", "Final value"])
    assert rv.contributed.iloc[-1] > 1000


def test_diversification_tradeoff_columns(prices):
    px, snap = _div_setup(prices)
    hr = V.holdings_risk(snap, px, include_cash=False)
    dv = V.diversification_view(hr, px, amount=200, candidates={"ZERO": "uncorrelated"})
    row = dv.candidates.iloc[0]
    assert row["beta change"] < 0                       # an uncorrelated fund cuts exposure
    cost = row["return cost per 0.1 beta"]
    assert cost == pytest.approx(-row["return change"] / -row["beta change"] * 0.1)
    assert "return cost per 0.1 beta" in dv.candidates.attrs["sort options"]


def test_growth_demo_dca_vs_lump(prices):
    a, b = prices.columns[:2]
    g = V.growth_demo(prices, a, b, initial=1000, monthly=100)
    months = prices.index.to_period("M").nunique()
    assert g["contributed"].iloc[-1] == pytest.approx(1000 + 100 * (months - 1)) == g.attrs["total"]
    assert g["asset_dca"].iloc[0] == pytest.approx(1000)          # first buy is worth what it cost
    assert g["asset_lump"].iloc[0] == pytest.approx(g.attrs["total"])
    end = prices.iloc[-1] / prices.iloc[0]
    assert g["asset_lump"].iloc[-1] == pytest.approx(g.attrs["total"] * end[a])
    assert g["bench_price_chg"].iloc[-1] == pytest.approx(end[b] - 1)
    assert g.index.is_monotonic_increasing and g.index[-1] == prices.index[-1]


def test_capital_gains_netting():
    r = V.TaxRates(ordinary=0.3, long_term=0.1, state=0.0, loss_offset=3000)
    assert V.capital_gains_tax(1000, 2000, r)["tax"] == pytest.approx(300 + 200)
    assert V.capital_gains_tax(-500, 2000, r)["tax"] == pytest.approx(150)     # ST loss eats LT gain
    assert V.capital_gains_tax(1000, -400, r)["tax"] == pytest.approx(180)     # LT loss eats ST gain
    big = V.capital_gains_tax(-5000, 1000, r)
    assert big["tax"] == 0 and big["loss_deducted"] == 3000 and big["loss_carryforward"] == 1000


def test_withdraw_analysis_tax_aware_beats_fifo(prices):
    r = V.TaxRates()
    w = V.withdraw_analysis(prices.iloc[:, 0], initial=1000, monthly=100, rates=r, fraction=0.8)
    lots = w["lots"]
    assert w["value"] == pytest.approx(lots["value"].sum())
    assert w["emergency"]["proceeds"] == pytest.approx(w["value"])
    assert w["emergency"]["cash"] == pytest.approx(w["value"] - w["emergency"]["tax"])
    assert w["efficient"]["proceeds"] == pytest.approx(0.8 * w["value"])
    assert w["efficient"]["tax"] <= w["fifo_same"]["tax"] + 1e-9
    assert (w["curve"]["tax_aware"] <= w["curve"]["fifo"] + 1e-6).all()
    assert w["curve"]["fifo"].iloc[-1] == pytest.approx(w["emergency"]["tax"])
    assert set(lots["term"]) <= {"short", "long"}
    assert lots["cost"].sum() == pytest.approx(w["basis"])


def test_growth_demo_mix_is_sum_of_its_parts(prices):
    a, b, c = prices.columns[:3]
    w = pd.Series({a: 3.0, b: 1.0})                                # normalised to 75% / 25%
    mix = V.growth_demo(prices, w, c, initial=1000, monthly=100)
    pa = V.growth_demo(prices, a, c, initial=750, monthly=75)
    pb = V.growth_demo(prices, b, c, initial=250, monthly=25)
    for col in ("asset_dca", "asset_lump"):                      # never rebalanced: parts just add up
        assert mix[col].to_numpy() == pytest.approx((pa[col] + pb[col]).to_numpy())
    assert mix["asset_price_chg"].iloc[-1] == pytest.approx(
        0.75 * mix[f"chg:{a}"].iloc[-1] + 0.25 * mix[f"chg:{b}"].iloc[-1])
    assert mix.attrs["asset"] == "Your holdings" and mix.attrs["weights"].sum() == pytest.approx(1)


def test_growth_demo_benchmark_can_be_a_holding(prices):
    a, b = prices.columns[:2]
    g = V.growth_demo(prices, pd.Series({a: 0.5, b: 0.5}), b, initial=100, monthly=10)
    assert {f"chg:{a}", f"chg:{b}"} <= set(g.columns)


# ------------------------------------------------------------------ hypothetical holdings

def _bench_prices(seed=4):
    px = synthetic_prices(n_assets=4, n_days=252 * 3, seed=seed)
    return px.rename(columns=dict(zip(px.columns, ["SPY", "AAA", "BBB", "CCC"])))


def _px(prices):
    """A price_fn backed by a {symbol: price} dict."""
    return lambda instruments: {i.key: prices[i.symbol] for i in instruments if i.symbol in prices}


def test_scenario_snapshot_prices_shares():
    snap = V.scenario_snapshot([{"symbol": "aaa", "type": "Stock / ETF", "quantity": 2},
                                {"symbol": "AAA", "type": "Stock / ETF", "quantity": 1.5},
                                {"symbol": "", "quantity": 10}, {"symbol": "BBB", "quantity": 0},
                                {"symbol": "BTC", "type": "Crypto", "quantity": 0.01},
                                {"symbol": "NOPE", "quantity": 3}], cash=-5,
                               price_fn=_px({"AAA": 10.0, "BTC": 50_000.0}))
    vals = {p.instrument.symbol: (p.quantity, p.value) for p in snap.positions.values()}
    assert vals == {"AAA": (3.5, 35.0), "BTC": (0.01, 500.0), "NOPE": (3, 0.0)} and snap.cash == 0
    assert "BTC-USD" in V.holdings_symbols(snap)


def test_snapshot_rows_round_trip():
    a = Instrument("AAA")
    real = Snapshot(cash=40, positions={a.key: Position(a, 3, 20.0)}, prices={a.key: 20.0})
    rows = V.snapshot_rows(real)
    assert rows == [{"symbol": "AAA", "type": "Stock / ETF", "quantity": 3}]
    assert V.scenario_snapshot(rows, real.cash, _px({"AAA": 20.0})).positions[a.key].value == 60


def test_scenarios_file_round_trip(tmp_path):
    f = tmp_path / "holdings.scenarios.yaml"
    assert V.load_scenarios(f) == {}
    sc = {"Add bonds": {"cash": 10.0, "positions": [{"symbol": "AAA", "type": "Stock / ETF", "quantity": 6.13}]}}
    V.save_scenarios(sc, f)
    assert V.load_scenarios(f) == sc


def test_compare_scenarios_lines_up():
    px = _bench_prices()
    last = _px(px.iloc[-1].to_dict())
    snaps = {"one": V.scenario_snapshot([{"symbol": "AAA", "quantity": 1}], price_fn=last),
             "two": V.scenario_snapshot([{"symbol": "AAA", "quantity": 1}, {"symbol": "BBB", "quantity": 1}],
                                        100, price_fn=last),
             "bad": V.scenario_snapshot([{"symbol": "ZZZ", "quantity": 1}], price_fn=last)}
    c = V.compare_scenarios(snaps, px, lookback=252)
    assert set(c.risks) == {"one", "two"} and "bad" in c.failed
    assert list(c.stats.index) == ["one", "two"]
    assert c.stats.loc["two", "total value"] == pytest.approx(px["AAA"].iloc[-1] + px["BBB"].iloc[-1] + 100)
    assert c.stats.loc["one", "effective bets"] == pytest.approx(1)
    assert (c.growth.iloc[0] == 1).all() and "SPY" in c.growth
    assert c.weights.loc["AAA", "one"] == pytest.approx(1)
    assert c.weights.loc["Cash", "two"] > 0


def test_compare_scenarios_names_the_holding_that_shortens_the_window():
    px = _bench_prices()
    px.loc[px.index[:400], "CCC"] = np.nan                  # CCC "listed" 400 days in
    last = _px(px.iloc[-1].to_dict())
    snaps = {"old": V.scenario_snapshot([{"symbol": "AAA", "quantity": 1}], price_fn=last),
             "young": V.scenario_snapshot([{"symbol": "AAA", "quantity": 1}, {"symbol": "CCC", "quantity": 1}],
                                          price_fn=last)}
    c = V.compare_scenarios(snaps, px, lookback=252 * 40)    # "Max"
    assert c.risks["old"].stats["start"] < c.risks["young"].stats["start"]
    assert c.limited_by["young"][0] == "CCC" and c.limited_by["old"][0] == "AAA"
    assert len(c.growth) == c.risks["young"].stats["days"]   # chart cut to the shared dates
