"""Hard safety checks. Any violation blocks the whole run; nothing is partially sent."""
from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import Config, Guardrails
from .models import WEIGHTABLE, AssetType, Order, Target

HALT_FILE = Path("HALT")
NY = ZoneInfo("America/New_York")


class GuardrailError(RuntimeError):
    pass


def check_halt(halt_file: Path = HALT_FILE) -> None:
    if halt_file.exists():
        raise GuardrailError(f"Kill switch is ON ({halt_file} exists). Run `pe resume` to clear it.")


def check_targets(cfg: Config) -> None:
    g = cfg.guardrails
    errors = []
    if not cfg.targets:
        errors.append("no targets configured")
    total = sum(t.weight for t in cfg.targets)
    if total > 1.0 + 1e-9:
        errors.append(f"weights add up to {total:.4f}, which is more than 1.0")
    keys = [t.instrument.key for t in cfg.targets]
    if len(keys) != len(set(keys)):
        errors.append("duplicate targets")
    for t in cfg.targets:
        if t.weight < 0:
            errors.append(f"{t.instrument.symbol}: negative weight")
        errors += _type_errors(t.instrument.asset_type, t.instrument.symbol, g, weighted=True)
    if errors:
        raise GuardrailError("Config rejected:\n  - " + "\n  - ".join(errors))


def _type_errors(atype: AssetType, symbol: str, g: Guardrails, weighted: bool) -> list[str]:
    errs = []
    if atype not in g.enabled_asset_types:
        errs.append(f"{symbol}: asset type {atype.value} is not in enabled_asset_types")
    if atype in (AssetType.OPTION, AssetType.FUTURE) and not g.derivatives_enabled:
        errs.append(f"{symbol}: derivatives are disabled (guardrails.derivatives.enabled)")
    if weighted and atype not in WEIGHTABLE:
        errs.append(f"{symbol}: {atype.value} can't be weight-funded; use `pe order` for single trades")
    return errs


def is_market_open(now: datetime | None = None) -> bool:
    """US regular hours, Mon-Fri 9:30-16:00 ET. Does not know exchange holidays."""
    now = (now or datetime.now(NY)).astimezone(NY)
    return now.weekday() < 5 and time(9, 30) <= now.time() < time(16, 0)


def check_orders(orders: list[Order], g: Guardrails, now: datetime | None = None) -> None:
    errors = []
    total = 0.0
    for o in orders:
        inst = o.instrument
        errors += _type_errors(inst.asset_type, inst.symbol, g, weighted=False)
        if o.est_value > g.max_order_usd:
            errors.append(f"{inst.symbol}: ${o.est_value:,.2f} exceeds max_order_usd ${g.max_order_usd:,.2f}")
        if inst.is_derivative and o.quantity > g.max_contracts:
            errors.append(f"{inst.symbol}: {o.quantity:g} contracts exceeds max_contracts {g.max_contracts}")
        if g.require_market_open and inst.asset_type != AssetType.CRYPTO and not is_market_open(now):
            errors.append(f"{inst.symbol}: US market is closed (require_market_open)")
        total += o.est_value
    if total > g.max_run_usd:
        errors.append(f"run total ${total:,.2f} exceeds max_run_usd ${g.max_run_usd:,.2f}")
    if errors:
        raise GuardrailError("Orders blocked:\n  - " + "\n  - ".join(dict.fromkeys(errors)))


def limit_price(o: Order, slippage_pct: float) -> float:
    """Marketable limit: willing to pay up to slippage% worse than the estimate, never more."""
    f = slippage_pct / 100
    p = o.est_price * (1 + f) if o.side.value == "BUY" else o.est_price * (1 - f)
    return round(p, 2) if p >= 1 else round(p, 4)
