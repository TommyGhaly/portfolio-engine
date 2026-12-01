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
