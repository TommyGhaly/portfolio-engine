"""Manual mode (brokerages with no API). No network: prices come from a stub."""
import argparse

import pytest
import yaml

import portfolio_engine.guardrails as G
from portfolio_engine.brokers.manual import ManualBroker, yahoo_symbol
from portfolio_engine.cli import cmd_order, cmd_plan, cmd_run, main, make_broker, manual_line
from portfolio_engine.config import ConfigError, parse_config
from portfolio_engine.guardrails import GuardrailError
from portfolio_engine.models import AssetType, Instrument, Order, Side

PRICES = {"STK:AAA:USD": 100.0, "STK:BBB:USD": 50.0, "STK:ZZZ:USD": 9.0}


def stub_prices(instruments):
    return {i.key: PRICES[i.key] for i in instruments if i.key in PRICES}


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(G, "is_market_open", lambda now=None: True)


def write_holdings(path, cash=1000, positions=None, prices=None):
    body = {"cash": cash, "positions": positions or []}
    if prices:
        body["prices"] = prices
    path.write_text(yaml.safe_dump(body))


def setup(tmp_path, **kw):
    hf = tmp_path / "holdings.yaml"
    write_holdings(hf, **kw)
    cfg = parse_config({"broker": {"type": "manual", "holdings_file": str(hf)},
                        "targets": [{"symbol": "AAA", "weight": 0.5}, {"symbol": "BBB", "weight": 0.5}],
                        "cash_buffer_usd": 0, "fractional": True})
    return cfg, ManualBroker(hf, price_fn=stub_prices), hf


def test_config_selects_manual_broker(tmp_path):
    cfg, _, _ = setup(tmp_path)
    assert isinstance(make_broker(cfg), ManualBroker)
    with pytest.raises(ConfigError, match="broker.type"):
        parse_config({"broker": {"type": "robinhood"}})


def test_snapshot_prices_holdings_and_targets(tmp_path):
    cfg, b, _ = setup(tmp_path, positions=[{"symbol": "AAA", "quantity": 2}, {"symbol": "ZZZ", "quantity": 1}],
                      prices={"BBB": 55.0})
    b.connect()
    snap = b.snapshot([t.instrument for t in cfg.targets])
    assert snap.cash == 1000
    assert snap.prices["STK:BBB:USD"] == 55.0                  # file override beats download
    assert snap.positions["STK:AAA:USD"].value == 200.0
    assert snap.positions["STK:ZZZ:USD"].value == 9.0          # untargeted holdings get priced too


def test_missing_file_explains_what_to_do(tmp_path):
    b = ManualBroker(tmp_path / "nope.yaml", price_fn=stub_prices)
    with pytest.raises(ConfigError, match="holdings.example.yaml"):
        b.connect()


def test_plan_prints_app_checklist(tmp_path, capsys):
    cfg, b, _ = setup(tmp_path)
    cmd_plan(cfg, b, argparse.Namespace(max_invest=None))
    out = capsys.readouterr().out
    assert "Buy $500.00 of AAA" in out and "Buy $500.00 of BBB" in out


def test_manual_line_whole_shares():
    o = Order(Instrument("AAA"), Side.BUY, 3, 100.0)
    assert manual_line(o, fractional=False).startswith("Buy 3 shares of AAA")


def test_run_without_done_leaves_file_alone(tmp_path):
    cfg, b, hf = setup(tmp_path)
    before = hf.read_text()
    assert cmd_run(cfg, b, argparse.Namespace(max_invest=None, force=False),
                   input_fn=lambda _: "CONFIRM") == 1          # manual mode wants DONE
    assert hf.read_text() == before


def test_run_done_records_estimated_fills(tmp_path):
    cfg, b, hf = setup(tmp_path, positions=[{"symbol": "ZZZ", "quantity": 1}])
    assert cmd_run(cfg, b, argparse.Namespace(max_invest=None, force=False),
                   input_fn=lambda _: "DONE") == 0
    saved = yaml.safe_load(hf.read_text())
    qty = {p["symbol"]: p["quantity"] for p in saved["positions"]}
    assert qty == {"ZZZ": 1, "AAA": 5, "BBB": 10}
    assert saved["cash"] == pytest.approx(0, abs=0.01)
    assert (tmp_path / "logs" / "ledger.jsonl").exists()     # history shows on the dashboard


def test_order_command_refused(tmp_path):
    cfg, b, _ = setup(tmp_path)
    args = argparse.Namespace(symbol="AAA", type="STK", side="buy", qty=1)
    with pytest.raises(GuardrailError, match="manual mode"):
        cmd_order(cfg, b, args)


def test_cli_flag_overrides_broker(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"targets": [{"symbol": "AAA", "weight": 1}]}))
    # holdings file missing -> manual broker's ConfigError reaches the user as exit code 2
    assert main(["--broker", "manual", "--holdings", "missing.yaml", "status"]) == 2


def test_yahoo_symbols():
    assert yahoo_symbol(Instrument("BTC", AssetType.CRYPTO)) == "BTC-USD"
    assert yahoo_symbol(Instrument("BRK.B")) == "BRK-B"


def test_quotes_drive_prices(monkeypatch):
    import portfolio_engine.brokers.manual as M
    monkeypatch.setattr(M, "yfinance_quotes", lambda syms: {s: (10.0, 9.0) for s in syms if s != "NOPE"})
    got = M.yfinance_prices([Instrument("AAA"), Instrument("NOPE"), Instrument("BTC", AssetType.CRYPTO)])
    assert got == {"STK:AAA:USD": 10.0, "CRYPTO:BTC:USD": 10.0}
