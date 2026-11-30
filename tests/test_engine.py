import pytest

from portfolio_engine.engine import plan_trades
from portfolio_engine.models import AssetType, Instrument, Position, Side, Snapshot, Target

A = Instrument("AAA")
B = Instrument("BBB")
C = Instrument("CCC", AssetType.CRYPTO, exchange="PAXOS")


def snap(cash, held=None, prices=None):
    held = held or {}
    prices = prices or {}
    return Snapshot(cash=cash,
                    positions={i.key: Position(i, q, prices[i.key]) for i, q in held.items()},
                    prices=prices)


def test_buy_only_spends_cash_toward_underweights_only():
    prices = {A.key: 100.0, B.key: 50.0}
    s = snap(1000, {A: 10}, prices)               # A = $1000 held, B = $0, cash $1000
    orders = plan_trades(s, [Target(A, 0.5), Target(B, 0.5)], fractional=True, min_trade_usd=1)
    assert [o.instrument.symbol for o in orders] == ["BBB"]
    assert orders[0].side == Side.BUY
    assert orders[0].est_value == pytest.approx(1000, abs=0.01)


def test_buy_only_never_spends_more_than_investable_cash():
    prices = {A.key: 10.0, B.key: 10.0}
    s = snap(500, {}, prices)
    orders = plan_trades(s, [Target(A, 0.6), Target(B, 0.4)], fractional=True, cash_buffer_usd=100)
    assert sum(o.est_value for o in orders) <= 400 + 1e-6
    assert {o.instrument.symbol: round(o.est_value) for o in orders} == {"AAA": 240, "BBB": 160}


def test_weights_below_one_leave_remainder_in_cash():
    s = snap(1000, {}, {A.key: 1.0})
    orders = plan_trades(s, [Target(A, 0.3)], fractional=True)
    assert sum(o.est_value for o in orders) == pytest.approx(300, abs=0.01)


def test_whole_shares_round_down():
    s = snap(250, {}, {A.key: 100.0})
    (o,) = plan_trades(s, [Target(A, 1.0)], fractional=False)
    assert o.quantity == 2


def test_crypto_fractional_precision():
    s = snap(100, {}, {C.key: 60000.0})
    (o,) = plan_trades(s, [Target(C, 1.0)], fractional=True)
    assert o.quantity == pytest.approx(100 / 60000, abs=1e-8)


def test_rebalance_mode_sells_overweights_first():
    prices = {A.key: 100.0, B.key: 100.0}
    s = snap(0, {A: 8, B: 2}, prices)
    orders = plan_trades(s, [Target(A, 0.5), Target(B, 0.5)], mode="rebalance")
    assert [(o.side, o.instrument.symbol, o.quantity) for o in orders] == [
        (Side.SELL, "AAA", 3), (Side.BUY, "BBB", 3)]


def test_missing_price_is_skipped_not_guessed():
    s = snap(1000, {}, {A.key: 10.0})
    orders = plan_trades(s, [Target(A, 0.5), Target(B, 0.5)], fractional=True)
    assert [o.instrument.symbol for o in orders] == ["AAA"]


def test_option_value_uses_multiplier():
    opt = Instrument("XYZ", AssetType.OPTION, expiry="20271217", strike=100, right="C", multiplier=100)
    s = snap(1000, {}, {opt.key: 2.5})                 # $250 per contract
    (o,) = plan_trades(s, [Target(opt, 1.0)])
    assert o.quantity == 4 and o.est_value == 1000
