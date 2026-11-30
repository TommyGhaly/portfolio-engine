from datetime import datetime

import pytest

from portfolio_engine.config import parse_config
from portfolio_engine.guardrails import (GuardrailError, check_halt, check_orders, check_targets,
                                         is_market_open, limit_price, NY)
from portfolio_engine.models import AssetType, Instrument, Order, Side

OPEN = datetime(2026, 12, 1, 11, 0, tzinfo=NY)     # a Tuesday
CLOSED = datetime(2026, 12, 5, 11, 0, tzinfo=NY)   # a Saturday


def cfg(**over):
    base = {"targets": [{"symbol": "AAA", "weight": 0.5}, {"symbol": "BBB", "weight": 0.5}]}
    base.update(over)
    return parse_config(base)


def test_weights_over_one_rejected():
    with pytest.raises(GuardrailError, match="more than 1.0"):
        check_targets(cfg(targets=[{"symbol": "A", "weight": 0.7}, {"symbol": "B", "weight": 0.4}]))


def test_futures_cannot_be_weight_funded():
    c = cfg(targets=[{"symbol": "ES", "type": "FUT", "expiry": "20261218", "weight": 0.1}],
            guardrails={"enabled_asset_types": ["FUT"], "derivatives": {"enabled": True}})
    with pytest.raises(GuardrailError, match="can't be weight-funded"):
        check_targets(c)


def test_options_blocked_until_derivatives_enabled():
    c = cfg(targets=[{"symbol": "X", "type": "OPT", "expiry": "20271217", "strike": 1, "right": "C",
                      "weight": 0.1}], guardrails={"enabled_asset_types": ["OPT"]})
    with pytest.raises(GuardrailError, match="derivatives are disabled"):
        check_targets(c)


def order(value=100.0, atype=AssetType.STOCK, qty=1.0):
    return Order(Instrument("AAA", atype), Side.BUY, qty, value)


def test_order_and_run_caps():
    g = cfg(guardrails={"max_order_usd": 500, "max_run_usd": 800}).guardrails
    check_orders([order(400), order(300)], g, now=OPEN)
    with pytest.raises(GuardrailError, match="max_order_usd"):
        check_orders([order(600)], g, now=OPEN)
    with pytest.raises(GuardrailError, match="max_run_usd"):
        check_orders([order(450), order(450)], g, now=OPEN)


def test_market_closed_blocks_stocks_but_not_crypto():
    g = cfg(guardrails={"enabled_asset_types": ["STK", "CRYPTO"]}).guardrails
    with pytest.raises(GuardrailError, match="market is closed"):
        check_orders([order()], g, now=CLOSED)
    check_orders([order(atype=AssetType.CRYPTO)], g, now=CLOSED)


def test_market_hours():
    assert is_market_open(OPEN) and not is_market_open(CLOSED)
    assert not is_market_open(datetime(2026, 12, 1, 9, 29, tzinfo=NY))


def test_kill_switch(tmp_path):
    f = tmp_path / "HALT"
    check_halt(f)
    f.write_text("x")
    with pytest.raises(GuardrailError, match="Kill switch"):
        check_halt(f)


def test_limit_price_caps_slippage():
    assert limit_price(order(100.0), 0.5) == 100.5
    sell = Order(Instrument("AAA"), Side.SELL, 1, 100.0)
    assert limit_price(sell, 0.5) == 99.5
