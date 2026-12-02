"""Contribution planner and schedule test. No network."""
import numpy as np
import pandas as pd
import pytest

from portfolio_engine.contribute import plan_contribution, schedule_test, target_weights
from portfolio_engine.models import Instrument, Position, Snapshot, Target

A, B, C = Instrument("AAA"), Instrument("BBB"), Instrument("NEW")


def snap():
    # AAA $600, BBB $300, NEW $100 (too new for risk methods)
    return Snapshot(cash=0, positions={A.key: Position(A, 6, 100.0), B.key: Position(B, 6, 50.0),
                                       C.key: Position(C, 10, 10.0)})


def test_current_mix_splits_in_proportion():
    s = snap()
    w, left = target_weights(s, "current")
    plan = plan_contribution(s, w, 100)
    got = plan.orders.set_index("symbol")["dollars"]
    assert got["AAA"] == pytest.approx(60, abs=0.01)
    assert got["BBB"] == pytest.approx(30, abs=0.01)
    assert got["NEW"] == pytest.approx(10, abs=0.01)
    assert plan.invested + plan.left_over == pytest.approx(100)
    assert left == []


def test_buy_only_toward_target_never_sells_and_converges():
    s = snap()
    w = {A.key: 0.2, B.key: 0.4, C.key: 0.4}         # AAA is way overweight
    plan = plan_contribution(s, w, 100, repeats=30)
    assert "AAA" not in plan.orders["symbol"].tolist()   # overweight gets nothing at first
    a = plan.after.set_index("symbol")
    # Once the portfolio has grown enough, AAA dips below 20% and is topped up too;
    # by then the mix sits on target, reached purely by buying.
    assert a.loc["AAA", "dollars added"] < a.loc["BBB", "dollars added"] < a.loc["NEW", "dollars added"]
    for sym in ("AAA", "BBB", "NEW"):
        assert a.loc[sym, "after 30"] == pytest.approx(a.loc[sym, "target"], abs=0.005)


def test_whole_shares_mode_buys_integers():
    s = snap()
    w, _ = target_weights(s, "current")
    plan = plan_contribution(s, w, 500, fractional=False)
    assert plan.orders["shares"].apply(float.is_integer).all()


def test_risk_method_keeps_new_holding_share():
    s = snap()
    rng = np.random.default_rng(0)
    rets = pd.DataFrame({"AAA": rng.normal(0, 0.03, 300), "BBB": rng.normal(0, 0.01, 300)})
    w, left = target_weights(s, "risk_parity", returns=rets)
    assert left == ["NEW"]
    assert w[C.key] == pytest.approx(0.1)            # its current share
    assert sum(w.values()) == pytest.approx(1)
    assert w[B.key] > w[A.key]                       # calmer asset gets more weight


def test_config_targets_method():
    t = [Target(A, 0.5), Target(B, 0.5)]
    w, _ = target_weights(snap(), "targets", config_targets=t)
    assert w == {A.key: 0.5, B.key: 0.5}
    with pytest.raises(ValueError):
        target_weights(snap(), "targets", config_targets=[])


def test_schedule_test_rising_market_favours_lump_sum():
    r = pd.Series(0.0005, index=range(252 * 6))      # steady rise: earlier money always wins
    res = schedule_test(r, 1000, 6).set_index("schedule")
    assert res.loc["monthly", "lump sum ahead"] == 1.0
    assert res.loc["lump sum", "median gain $"] > res.loc["monthly", "median gain $"]
    assert res.loc["weekly", "contributions"] > res.loc["monthly", "contributions"]
    with pytest.raises(ValueError):
        schedule_test(r.iloc[:200], 1000, 6)


# ------------------------------------------------------------------ reaching a target

from portfolio_engine.contribute import path_to_target, strategy_weights_for  # noqa: E402


def test_exact_buy_only_money_matches_formula():
    s = snap()                                        # AAA 600, BBB 300, NEW 100  (total 1000)
    w = {A.key: 0.3, B.key: 0.3, C.key: 0.4}
    p = path_to_target(s, w, budget=100)
    # AAA must fall to 30% by dilution: total = 600 / 0.3 = 2000 -> 1000 new dollars
    assert p.new_money_exact == pytest.approx(1000)
    assert p.contributions_needed is not None and p.contributions_needed <= 10


def test_impossible_exactly_when_target_is_zero():
    s = snap()
    p = path_to_target(s, {A.key: 0.5, B.key: 0.5}, budget=100)   # NEW gets 0%
    assert p.new_money_exact == float("inf")


def test_rebalance_sells_overweight_and_balances_cash():
    s = snap()
    p = path_to_target(s, {A.key: 0.3, B.key: 0.3, C.key: 0.4}, budget=100)
    r = p.rebalance.set_index("symbol")
    assert r.loc["AAA", "action"] == "Sell" and r.loc["AAA", "dollars"] == pytest.approx(300, abs=0.5)
    assert set(r.query("action == 'Buy'").index) == {"NEW"}
    sells, buys = (r.query(f"action == '{a}'")["dollars"].sum() for a in ("Sell", "Buy"))
    assert buys <= sells + 1e-6                        # buys are funded by the sells


def test_already_there_needs_nothing():
    s = snap()
    p = path_to_target(s, {A.key: 0.6, B.key: 0.3, C.key: 0.1}, budget=100)
    assert p.contributions_needed == 0 and p.new_money_exact == pytest.approx(0) and p.rebalance.empty


def test_strategy_weights_keep_uncovered_holding_share():
    w = strategy_weights_for(snap(), {"AAA": 0.5, "BBB": 0.5})
    assert w[C.key] == pytest.approx(0.1)
    assert w[A.key] == pytest.approx(0.45) and sum(w.values()) == pytest.approx(1)


# ------------------------------------------------------------------ return-based splits

def _trend_returns():
    # AAA: +0.08%/day, calm. BBB: +0.10%/day, 3x the noise. 300 days each.
    # Alternating +/- shocks: exact drift and volatility, no sampling luck.
    shock = np.tile([1.0, -1.0], 150)
    return pd.DataFrame({"AAA": 0.0008 + 0.005 * shock, "BBB": 0.0010 + 0.015 * shock})


def test_returns_method_favours_higher_return():
    w, left = target_weights(snap(), "returns", returns=_trend_returns())
    assert left == ["NEW"] and w[C.key] == pytest.approx(0.1)
    assert sum(w.values()) == pytest.approx(1)
    assert w[B.key] > w[A.key]                       # BBB returned more


def test_return_per_risk_favours_calmer_winner():
    w, _ = target_weights(snap(), "return_per_risk", returns=_trend_returns())
    assert w[A.key] > w[B.key]                       # AAA earned more per unit of volatility


def test_losers_get_nothing_and_all_losers_raises():
    r = _trend_returns()
    r["BBB"] = -0.001
    w, _ = target_weights(snap(), "returns", returns=r)
    assert w[B.key] == 0 and w[A.key] == pytest.approx(0.9)
    with pytest.raises(ValueError):
        target_weights(snap(), "return_per_risk", returns=r.assign(AAA=-0.001))
