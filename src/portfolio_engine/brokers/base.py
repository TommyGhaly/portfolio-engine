from __future__ import annotations

from typing import Protocol

from ..models import Instrument, Order, OrderResult, Snapshot


class Broker(Protocol):
    """Anything that can read an account and place orders. Swap brokers by
    implementing these four methods; the engine and guardrails don't change."""

    def connect(self, readonly: bool = True) -> None: ...

    def snapshot(self, instruments: list[Instrument]) -> Snapshot: ...

    def submit(self, order: Order, limit_price: float | None) -> OrderResult: ...

    def disconnect(self) -> None: ...
