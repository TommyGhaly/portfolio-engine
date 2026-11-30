from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AssetType(str, Enum):
    STOCK = "STK"      # stocks, ETFs, ADRs (any exchange/currency)
    FUND = "FUND"      # mutual funds
    BOND = "BOND"      # bonds (identify by IBKR conId)
    CRYPTO = "CRYPTO"  # crypto via PAXOS
    OPTION = "OPT"
    FUTURE = "FUT"
    FOREX = "CASH"     # currency pairs, e.g. EURUSD


DERIVATIVES = {AssetType.OPTION, AssetType.FUTURE}
# Types where "put X% of my money here" is meaningful. Futures and forex are not
# cash-funded holdings (futures are margined; forex is a conversion), so they can
# only be traded as explicit single orders, never via weights.
WEIGHTABLE = {AssetType.STOCK, AssetType.FUND, AssetType.BOND, AssetType.CRYPTO, AssetType.OPTION}
# Default price->value multipliers. Bonds quote as % of par on $1,000 face.
DEFAULT_MULTIPLIER = {AssetType.BOND: 10.0, AssetType.OPTION: 100.0}


@dataclass(frozen=True)
class Instrument:
    symbol: str
    asset_type: AssetType = AssetType.STOCK
    exchange: str = "SMART"
    currency: str = "USD"
    expiry: str | None = None   # YYYYMMDD for OPT/FUT
    strike: float | None = None
    right: str | None = None    # "C" or "P"
    multiplier: float = 1.0
    con_id: int | None = None

    @property
    def key(self) -> str:
        """Stable identity used to match targets to positions."""
        if self.con_id:
            return f"{self.asset_type.value}:{self.con_id}"
        parts = [self.asset_type.value, self.symbol, self.currency]
        if self.expiry:
            parts.append(self.expiry)
        if self.strike is not None:
            parts.append(f"{self.strike:g}")
        if self.right:
            parts.append(self.right)
        return ":".join(parts)

    @property
    def is_derivative(self) -> bool:
        return self.asset_type in DERIVATIVES


@dataclass(frozen=True)
class Target:
    instrument: Instrument
    weight: float


@dataclass
class Position:
    instrument: Instrument
    quantity: float
    price: float

    @property
    def value(self) -> float:
        return self.quantity * self.price * self.instrument.multiplier


@dataclass
class Snapshot:
    """Everything the engine needs to know about the account at one moment."""
    cash: float                                   # spendable cash only, never margin
    positions: dict[str, Position] = field(default_factory=dict)   # by instrument key
    prices: dict[str, float] = field(default_factory=dict)         # by instrument key


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    instrument: Instrument
    side: Side
    quantity: float
    est_price: float
    reason: str = ""

    @property
    def est_value(self) -> float:
        return self.quantity * self.est_price * self.instrument.multiplier

    def describe(self) -> str:
        return (f"{self.side.value:<4} {self.quantity:>12.4f} {self.instrument.symbol:<10} "
                f"[{self.instrument.asset_type.value}] @ ~{self.est_price:,.2f}  "
                f"= ${self.est_value:>10,.2f}  {self.reason}")


@dataclass
class OrderResult:
    order: Order
    status: str
    filled: float = 0.0
    avg_price: float = 0.0
    broker_id: str = ""
    message: str = ""
