"""`pe` command line.

Account:        status | plan | run | order | halt | resume
                (IBKR over its API, or `--broker manual` for apps with no API, e.g. Robinhood)
Research:       backtest | simulate | optimize
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config, ConfigError, instrument_from_dict, load_config
from .engine import compute_drift, investable_cash, plan_trades
from .guardrails import (HALT_FILE, GuardrailError, check_halt, check_orders, check_targets,
                         limit_price)
from .ledger import Ledger, plan_fingerprint
from .models import Order, Side

LIVE_BANNER = "*** LIVE ACCOUNT: orders use real money ***"
MANUAL_BANNER = ("*** MANUAL MODE: nothing is sent anywhere. Place these orders yourself in your "
                 "brokerage app, then come back. ***")
OK_STATUSES = ("Filled", "Submitted", "PreSubmitted", "Recorded")


def is_manual(broker) -> bool:
    return getattr(broker, "manual", False)


def make_broker(cfg: Config):
    b = cfg.broker
    if b.type == "manual":
        from .brokers.manual import ManualBroker
        return ManualBroker(b.holdings_file)
    from .brokers.ibkr import IBKRBroker
    return IBKRBroker(b.host, b.port, b.client_id, b.account)


def _confirm(prompt: str, token: str = "CONFIRM", input_fn=input) -> bool:
    try:
        return input_fn(f"{prompt} Type {token} to proceed: ").strip() == token
    except EOFError:
        return False


# ---------------------------------------------------------------- live commands

def cmd_status(cfg: Config, broker, args) -> int:
    check_targets(cfg)
    broker.connect(readonly=True)
    try:
        snap = broker.snapshot([t.instrument for t in cfg.targets])
    finally:
        broker.disconnect()
    inv = investable_cash(snap, cfg.cash_buffer_usd)
    print(f"Spendable cash: ${snap.cash:,.2f}   investable after buffer: ${inv:,.2f}\n")
    print(f"{'symbol':<10}{'target':>8}{'value':>14}{'target $':>14}{'gap $':>12}")
    for d in compute_drift(snap, cfg.targets, inv):
        print(f"{d.symbol:<10}{d.weight:>8.1%}{d.current_value:>14,.2f}{d.target_value:>14,.2f}{d.gap:>12,.2f}")
    targeted = {t.instrument.key for t in cfg.targets}
    others = [p for k, p in snap.positions.items() if k not in targeted]
    if others:
        print("\nHeld but not in targets (left untouched):")
        for p in others:
            print(f"  {p.instrument.symbol:<10} qty {p.quantity:g}  ~${p.value:,.2f}")
    return 0


def _build_plan(cfg: Config, broker, max_invest: float | None) -> list[Order]:
    snap = broker.snapshot([t.instrument for t in cfg.targets])
    return plan_trades(snap, cfg.targets, mode=cfg.mode, fractional=cfg.fractional,
                       min_trade_usd=cfg.min_trade_usd, cash_buffer_usd=cfg.cash_buffer_usd,
                       max_invest=max_invest)


def manual_line(o: Order, fractional: bool) -> str:
    """One order phrased the way you'd enter it in a brokerage app."""
    side = o.side.value.title()
    sym = o.instrument.symbol
    if fractional:
        return f"{side} ${o.est_value:,.2f} of {sym}   (~{o.quantity:g} at ~${o.est_price:,.2f})"
    unit = "share" if o.quantity == 1 else "shares"
    return f"{side} {o.quantity:g} {unit} of {sym}   (~${o.est_value:,.2f} at ~${o.est_price:,.2f})"


def _print_plan(orders: list[Order], cfg: Config, manual: bool = False) -> None:
    if not orders:
        print("Nothing to do: no idle cash or no holding below target.")
        return
    if manual:
        print(f"Place these in your brokerage app ({cfg.mode}; prices are the latest close):")
        for i, o in enumerate(orders, 1):
            print(f"  [{i}] {manual_line(o, cfg.fractional)}")
    else:
        print(f"Proposed orders ({cfg.mode}):")
        for o in orders:
            print("  " + o.describe())
    print(f"  total ~${sum(o.est_value for o in orders):,.2f}")


def cmd_plan(cfg: Config, broker, args) -> int:
    check_targets(cfg)
    broker.connect(readonly=True)
    try:
        orders = _build_plan(cfg, broker, args.max_invest)
    finally:
        broker.disconnect()
    _print_plan(orders, cfg, is_manual(broker))
    if orders:
        try:
            check_orders(orders, cfg.guardrails)
            print("\nGuardrails: OK")
        except GuardrailError as e:
            print(f"\n{e}")
    Ledger().log_plan(plan_fingerprint(orders), orders, submitted=False)
    return 0


def _submit_all(orders: list[Order], cfg: Config, broker, ledger: Ledger, fp: str) -> int:
    ledger.log_plan(fp, orders, submitted=True)
    failures = 0
    for o in orders:
        lp = limit_price(o, cfg.guardrails.max_slippage_pct)
        r = broker.submit(o, lp)
        ledger.log_result(fp, r)
        print(f"  {r.status:<12} {o.side.value} {o.quantity:g} {o.instrument.symbol}  "
              f"filled {r.filled:g} @ {r.avg_price:,.2f}  {r.message}")
        if r.status not in OK_STATUSES:
            failures += 1
    return 1 if failures else 0


def cmd_run(cfg: Config, broker, args, input_fn=input) -> int:
    check_halt()
    check_targets(cfg)
    ledger = Ledger()
    broker.connect(readonly=True)
    try:
        orders = _build_plan(cfg, broker, args.max_invest)
    finally:
        broker.disconnect()
    manual = is_manual(broker)
    _print_plan(orders, cfg, manual)
    if not orders:
        return 0
    check_orders(orders, cfg.guardrails)
    fp = plan_fingerprint(orders)
    if ledger.already_submitted(fp) and not args.force:
        raise GuardrailError(f"These exact orders were already submitted today (plan {fp}). "
                             "Use --force only if you're sure.")
    if manual:
        print(f"\n{MANUAL_BANNER}")
        ok = _confirm(f"When every order is placed, the holdings file will be updated with "
                      f"estimated fills.", token="DONE", input_fn=input_fn)
    else:
        print(f"\n{LIVE_BANNER}")
        ok = _confirm("Submit these orders?", input_fn=input_fn)
    if not ok:
        print("Aborted. Nothing sent." if not manual else "Aborted. Holdings file unchanged.")
        ledger.log_event("run_aborted", fingerprint=fp)
        return 1
    check_halt()   # re-check: kill switch may have been flipped while you were reading
    broker.connect(readonly=False)
    try:
        rc = _submit_all(orders, cfg, broker, ledger, fp)
    finally:
        broker.disconnect()
    if manual:
        print(f"\nUpdated {cfg.broker.holdings_file}. Fill prices were estimates: open the file and "
              "set cash and quantities to what your app shows.")
    return rc


def cmd_order(cfg: Config, broker, args, input_fn=input) -> int:
    """One explicit trade of any security type (options, futures, forex included)."""
    check_halt()
    if is_manual(broker):
        raise GuardrailError("`pe order` isn't available in manual mode. Place the trade in your app "
                             "and edit the holdings file.")
    spec = {"symbol": args.symbol, "type": args.type}
    for k in ("exchange", "currency", "expiry", "strike", "right", "multiplier", "con_id"):
        v = getattr(args, k)
        if v is not None:
            spec[k] = v
    inst = instrument_from_dict(spec)
    broker.connect(readonly=True)
    try:
        snap = broker.snapshot([inst])
    finally:
        broker.disconnect()
    price = snap.prices.get(inst.key)
    if not price:
        raise GuardrailError(f"No price available for {inst.symbol}; refusing to size the order.")
    order = Order(inst, Side(args.side.upper()), float(args.qty), price, "manual")
    print(order.describe())
    check_orders([order], cfg.guardrails)
    print(f"\n{LIVE_BANNER}")
    if not _confirm("Submit this order?", input_fn=input_fn):
        print("Aborted. Nothing sent.")
        return 1
    ledger = Ledger()
    broker.connect(readonly=False)
    try:
        return _submit_all([order], cfg, broker, ledger, plan_fingerprint([order]))
    finally:
        broker.disconnect()


def cmd_halt(args) -> int:
    HALT_FILE.write_text("halted\n")
    print("Kill switch ON. `pe run` and `pe order` will refuse to trade.")
    return 0


def cmd_resume(args) -> int:
    HALT_FILE.unlink(missing_ok=True)
    print("Kill switch OFF.")
    return 0


# ---------------------------------------------------------------- research commands

def cmd_research(args) -> int:
    from .research import cli as rcli
    return rcli.dispatch(args)


def cmd_dashboard(args) -> int:
    """Local, view-only Streamlit dashboard bound to 127.0.0.1."""
    import subprocess
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("ERROR: pip install -e '.[dashboard]' first", file=sys.stderr)
        return 2
    app = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app),
           "--server.address", "127.0.0.1",          # never reachable from other machines
           "--server.port", str(args.port),
           "--browser.gatherUsageStats", "false",    # no telemetry
           "--client.toolbarMode", "minimal",        # hides the "Deploy" (publish to cloud) button
           "--server.headless", "true" if args.no_browser else "false"]
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pe", description="Portfolio engine")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--broker", choices=["ibkr", "manual"], default=None,
                   help="override broker.type from the config")
    p.add_argument("--holdings", default=None, help="manual mode: holdings file (default holdings.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="holdings vs targets (read-only)")
    for name, h in (("plan", "show proposed orders (read-only)"), ("run", "plan, confirm, submit")):
        sp = sub.add_parser(name, help=h)
        sp.add_argument("--max-invest", type=float, default=None, help="cap dollars invested this run")
        if name == "run":
            sp.add_argument("--force", action="store_true", help="allow re-submitting an identical plan")

    o = sub.add_parser("order", help="single explicit order, any security type")
    o.add_argument("side", choices=["buy", "sell", "BUY", "SELL"])
    o.add_argument("qty", type=float)
    o.add_argument("symbol")
    o.add_argument("--type", default="STK", help="STK FUND BOND CRYPTO OPT FUT CASH")
    for k, t in (("exchange", str), ("currency", str), ("expiry", str), ("strike", float),
                 ("right", str), ("multiplier", float), ("con_id", int)):
        o.add_argument(f"--{k.replace('_', '-')}", dest=k, type=t, default=None)

    sub.add_parser("halt", help="turn the kill switch on")
    sub.add_parser("resume", help="turn the kill switch off")

    d = sub.add_parser("dashboard", help="local view-only dashboard (127.0.0.1)")
    d.add_argument("--port", type=int, default=8501)
    d.add_argument("--no-browser", action="store_true", help="don't open a browser tab")

    from .research.cli import add_research_parsers
    add_research_parsers(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "halt":
            return cmd_halt(args)
        if args.cmd == "resume":
            return cmd_resume(args)
        if args.cmd in ("backtest", "simulate", "optimize"):
            return cmd_research(args)
        if args.cmd == "dashboard":
            return cmd_dashboard(args)
        cfg = load_config(Path(args.config))
        if args.broker:
            cfg.broker.type = args.broker
        if args.holdings:
            cfg.broker.holdings_file = args.holdings
        broker = make_broker(cfg)
        return {"status": cmd_status, "plan": cmd_plan, "run": cmd_run,
                "order": cmd_order}[args.cmd](cfg, broker, args)
    except (ConfigError, GuardrailError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
