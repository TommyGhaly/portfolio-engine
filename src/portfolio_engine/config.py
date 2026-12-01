from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .models import DEFAULT_MULTIPLIER, AssetType, Instrument, Target


class ConfigError(ValueError):
    pass


@dataclass
class BrokerConfig:
    type: str = "ibkr"                    # ibkr | manual (no API: you place orders yourself)
    holdings_file: str = "holdings.yaml"  # manual mode only
    host: str = "127.0.0.1"
    port: int = 4001
    client_id: int = 17
    account: str = ""


@dataclass
class Guardrails:
    max_order_usd: float = 1000.0
    max_run_usd: float = 2500.0
    max_slippage_pct: float = 0.5
    require_market_open: bool = True
    enabled_asset_types: set[AssetType] = field(
        default_factory=lambda: {AssetType.STOCK, AssetType.FUND, AssetType.BOND, AssetType.CRYPTO})
    derivatives_enabled: bool = False
    max_contracts: int = 1


@dataclass
class Config:
    broker: BrokerConfig
    guardrails: Guardrails
    targets: list[Target]
    mode: str = "buy_only"
    fractional: bool = False
    min_trade_usd: float = 5.0
    cash_buffer_usd: float = 25.0


def instrument_from_dict(d: dict) -> Instrument:
    if "symbol" not in d and "con_id" not in d:
        raise ConfigError(f"instrument needs a symbol or con_id: {d}")
    try:
        atype = AssetType(str(d.get("type", "STK")).upper())
    except ValueError:
        raise ConfigError(f"unknown type {d.get('type')!r}; use one of {[a.value for a in AssetType]}")
    default_exchange = {AssetType.CRYPTO: "PAXOS", AssetType.FUND: "FUNDSERV",
                        AssetType.FOREX: "IDEALPRO"}.get(atype, "SMART")
    return Instrument(
        symbol=str(d.get("symbol", d.get("con_id"))).upper(),
        asset_type=atype,
        exchange=d.get("exchange", default_exchange),
        currency=d.get("currency", "USD"),
        expiry=str(d["expiry"]) if d.get("expiry") else None,
        strike=float(d["strike"]) if d.get("strike") is not None else None,
        right=d.get("right"),
        multiplier=float(d.get("multiplier", DEFAULT_MULTIPLIER.get(atype, 1.0))),
        con_id=int(d["con_id"]) if d.get("con_id") else None,
    )


def parse_config(raw: dict) -> Config:
    raw = raw or {}
    g = raw.get("guardrails", {}) or {}
    deriv = g.get("derivatives", {}) or {}
    try:
        enabled = {AssetType(str(t).upper()) for t in g.get("enabled_asset_types", ["STK", "FUND", "BOND", "CRYPTO"])}
    except ValueError as e:
        raise ConfigError(f"bad enabled_asset_types: {e}")

    mode = raw.get("mode", "buy_only")
    if mode not in ("buy_only", "rebalance"):
        raise ConfigError("mode must be 'buy_only' or 'rebalance'")

    broker_raw = dict(raw.get("broker") or {})
    if str(broker_raw.get("type", "ibkr")).lower() not in ("ibkr", "manual"):
        raise ConfigError("broker.type must be 'ibkr' or 'manual'")
    broker_raw["type"] = str(broker_raw.get("type", "ibkr")).lower()

    targets = [Target(instrument_from_dict(t), float(t.get("weight", 0))) for t in raw.get("targets", [])]

    return Config(
        broker=BrokerConfig(**broker_raw),
        guardrails=Guardrails(
            max_order_usd=float(g.get("max_order_usd", 1000)),
            max_run_usd=float(g.get("max_run_usd", 2500)),
            max_slippage_pct=float(g.get("max_slippage_pct", 0.5)),
            require_market_open=bool(g.get("require_market_open", True)),
            enabled_asset_types=enabled,
            derivatives_enabled=bool(deriv.get("enabled", False)),
            max_contracts=int(deriv.get("max_contracts", 1)),
        ),
        targets=targets,
        mode=mode,
        fractional=bool(raw.get("fractional", False)),
        min_trade_usd=float(raw.get("min_trade_usd", 5)),
        cash_buffer_usd=float(raw.get("cash_buffer_usd", 25)),
    )


def load_config(path: str | Path) -> Config:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"{p} not found. Copy config.example.yaml to config.yaml and edit it.")
    return parse_config(yaml.safe_load(p.read_text()))
