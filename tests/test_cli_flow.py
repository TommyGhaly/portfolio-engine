"""End-to-end `pe run` against the simulated broker. No real account involved."""
import argparse
from datetime import datetime

import pytest

import portfolio_engine.guardrails as G
from portfolio_engine.brokers.simulated import SimulatedBroker
from portfolio_engine.cli import cmd_run
from portfolio_engine.config import parse_config
from portfolio_engine.guardrails import GuardrailError
from portfolio_engine.models import Instrument


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                       # ledger + HALT live in a temp dir
    monkeypatch.setattr(G, "is_market_open", lambda now=None: True)


def setup():
    cfg = parse_config({"targets": [{"symbol": "AAA", "weight": 0.5}, {"symbol": "BBB", "weight": 0.5}],
                        "cash_buffer_usd": 0, "fractional": True})
    a, b = Instrument("AAA"), Instrument("BBB")
    broker = SimulatedBroker(cash=1000, prices={a.key: 100.0, b.key: 50.0})
    args = argparse.Namespace(max_invest=None, force=False)
    return cfg, broker, args


def test_nothing_sent_without_typed_confirmation():
    cfg, broker, args = setup()
    assert cmd_run(cfg, broker, args, input_fn=lambda _: "yes") == 1
    assert broker.submitted == []


def test_confirmed_run_submits_and_is_not_repeatable():
    cfg, broker, args = setup()
    assert cmd_run(cfg, broker, args, input_fn=lambda _: "CONFIRM") == 0
    assert {o.instrument.symbol for o in broker.submitted} == {"AAA", "BBB"}
    assert broker.cash == pytest.approx(0, abs=0.01)


def test_duplicate_plan_same_day_is_blocked():
    cfg, broker, args = setup()
    cmd_run(cfg, broker, args, input_fn=lambda _: "CONFIRM")
    broker.cash = 1000
    broker.positions.clear()
    with pytest.raises(GuardrailError, match="already submitted"):
        cmd_run(cfg, broker, args, input_fn=lambda _: "CONFIRM")


def test_kill_switch_blocks_run(tmp_path):
    cfg, broker, args = setup()
    (tmp_path / "HALT").write_text("x")
    with pytest.raises(GuardrailError, match="Kill switch"):
        cmd_run(cfg, broker, args, input_fn=lambda _: "CONFIRM")
    assert broker.submitted == []
