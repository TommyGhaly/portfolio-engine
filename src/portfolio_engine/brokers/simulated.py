"""In-memory broker for tests. Fills every order instantly at its limit/estimate."""
from __future__ import annotations

from ..models import Instrument, Order, OrderResult, Position, Side, Snapshot


class SimulatedBroker:
    def __init__(self, cash: float, positions: list[Position] | None = None,
                 prices: dict[str, float] | None = None):
        self.cash = cash
        self.positions = {p.instrument.key: p for p in positions or []}
        self.prices = dict(prices or {})
        self.submitted: list[Order] = []
        self.readonly = True

    def connect(self, readonly: bool = True) -> None:
        self.readonly = readonly

    def snapshot(self, instruments: list[Instrument]) -> Snapshot:
        prices = {i.key: self.prices[i.key] for i in instruments if i.key in self.prices}
        return Snapshot(cash=self.cash, positions=dict(self.positions), prices=prices)

    def submit(self, order: Order, limit_price: float | None) -> OrderResult:
        if self.readonly:
            raise RuntimeError("submit called on a read-only connection")
        self.submitted.append(order)
        px = order.est_price
        value = order.quantity * px * order.instrument.multiplier
        sign = 1 if order.side == Side.BUY else -1
        self.cash -= sign * value
        key = order.instrument.key
        pos = self.positions.get(key) or Position(order.instrument, 0.0, px)
        pos.quantity += sign * order.quantity
        pos.price = px
        self.positions[key] = pos
        return OrderResult(order, "Filled", order.quantity, px, broker_id=f"sim-{len(self.submitted)}")

    def disconnect(self) -> None:
        pass
