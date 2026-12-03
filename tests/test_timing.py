"""Sell timing on hand-built price paths where the right answer is obvious. No network."""
import numpy as np
import pandas as pd
import pytest

from portfolio_engine.dashboard import views as V
from portfolio_engine.research import timing as T


def path(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_best_exit_finds_peak_and_round_trip():
    s = path([100, 80, 120, 60, 150, 90])
    e = T.best_exit(s)
    assert e["held"] == pytest.approx(-0.10)
    assert e["peak date"] == s.index[4]
    assert e["sold at peak"] == pytest.approx(0.50)
    assert e["now vs peak"] == pytest.approx(90 / 150 - 1)
    assert (e["best buy"], e["best sell"]) == (s.index[3], s.index[4])
    assert e["best round trip"] == pytest.approx(1.5)          # 60 -> 150


def test_best_buy_is_before_best_sell():
    e = T.best_exit(path([50, 200, 100, 120]))                  # the low after the top must not count
    assert e["best buy"] < e["best sell"] and e["best round trip"] == pytest.approx(3.0)


def test_rules_have_no_look_ahead():
    # crash on day 5: a rule can only be out from day 6 (decided at day 5's close)
    s = path([100, 101, 102, 103, 104, 50, 40, 30, 35, 45])
    pos = T.rule_in_market(s, T.Rule("trail", stop=0.2, rebuy=0.10))
    assert pos.iloc[:6].eq(1).all() and pos.iloc[6] == 0
    # changing a future price never changes an earlier decision
    s2 = s.copy(); s2.iloc[-1] = 1000
    pd.testing.assert_series_equal(pos.iloc[:-1], T.rule_in_market(s2, T.Rule("trail")).iloc[:-1])


def test_trailing_stop_rebuys_after_bounce():
    s = path([100, 70, 60, 66, 70, 80])                          # sell at 70, low 60, rebuy at 66 (+10%)
    pos = T.rule_in_market(s, T.Rule("trail", stop=0.2, rebuy=0.10))
    assert list(pos) == [1, 1, 0, 0, 1, 1]


def test_ma_rule_sits_out_downtrend():
    s = path(np.r_[np.linspace(100, 200, 60), np.linspace(200, 50, 60)])
    pos = T.rule_in_market(s, T.Rule("ma", window=20), start=s.index[30])
    assert pos.iloc[0] == 1 and pos.iloc[-1] == 0


def test_cash_yield_and_costs():
    s = path([100] * (T.TRADING_DAYS + 1))
    out = pd.Series(0.0, index=s.index); out.iloc[0] = 1.0
    d = T.rule_returns(s, out, cash_yield=0.04)
    assert (1 + d).prod() - 1 == pytest.approx(0.04, rel=1e-3)
    d = T.rule_returns(s, out, cost_bps=10)                     # one switch out
    assert (1 + d).prod() - 1 == pytest.approx(-0.001)


def test_rule_table_and_view():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2018-01-01", periods=252 * 4)
    px = pd.DataFrame({"AAA": 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, len(idx)))),
                       "NEW": np.r_[[np.nan] * 600, np.full(len(idx) - 600, 10.0)]}, index=idx)
    rules = [T.Rule("ma"), T.Rule("trail", stop=0.2)]
    v = V.sell_timing_view(px, ["AAA", "NEW", "GONE"], years=2, rules=rules)
    assert v.excluded == ["NEW", "GONE"]
    assert set(v.rules.strategy) == {"Never sell", rules[0].label, rules[1].label}
    hold = v.rules.set_index("strategy").loc["Never sell"]
    assert hold["return"] == pytest.approx(px.AAA.loc[v.start:].iloc[-1] / px.AAA.loc[v.start] - 1)
    assert hold["vs never sell"] == 0 and hold["trades"] == 0 and hold["time invested"] == 1
    assert v.hindsight.loc[0, "sold at peak"] >= v.hindsight.loc[0, "held"]
