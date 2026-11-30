"""Turn target weights + an account snapshot into a trade list.

The core idea is the same one funds use:

    target_value = weight * portfolio_value
    order        = target_value - current_value

buy_only mode only ever spends idle cash (new deposits, dividends) on the
holdings furthest below target, so nothing is sold and no taxes are triggered.
rebalance mode also sells overweights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .models import AssetType, Order, Side, Snapshot, Target

FRACTIONAL_TYPES = {AssetType.STOCK: 4, AssetType.CRYPTO: 8}   # decimals allowed


@dataclass
class Drift:
    key: str
    symbol: str
    weight: float
    current_value: float
    target_value: float

    @property
    def gap(self) -> float:
        return self.target_value - self.current_value


def _round_qty(qty: float, atype: AssetType, fractional: bool) -> float:
    if fractional and atype in FRACTIONAL_TYPES:
        d = FRACTIONAL_TYPES[atype]
        return math.floor(qty * 10**d) / 10**d
    return float(math.floor(qty + 1e-9))


def compute_drift(snap: Snapshot, targets: list[Target], investable: float) -> list[Drift]:
    held = sum(snap.positions[t.instrument.key].value
               for t in targets if t.instrument.key in snap.positions)
    base = held + investable
    out = []
    for t in targets:
        pos = snap.positions.get(t.instrument.key)
        cur = pos.value if pos else 0.0
        out.append(Drift(t.instrument.key, t.instrument.symbol, t.weight, cur, t.weight * base))
    return out


def investable_cash(snap: Snapshot, cash_buffer: float, max_invest: float | None = None) -> float:
    cash = max(0.0, snap.cash - cash_buffer)
    return min(cash, max_invest) if max_invest is not None else cash


def plan_trades(snap: Snapshot, targets: list[Target], *, mode: str = "buy_only",
                fractional: bool = False, min_trade_usd: float = 5.0,
                cash_buffer_usd: float = 0.0, max_invest: float | None = None) -> list[Order]:
    investable = investable_cash(snap, cash_buffer_usd, max_invest)
    drift = compute_drift(snap, targets, investable)
    by_key = {t.instrument.key: t for t in targets}
    orders: list[Order] = []

    def price_of(key: str) -> float | None:
        p = snap.prices.get(key)
        if p is None and key in snap.positions:
            p = snap.positions[key].price
        return p if p and p > 0 else None

    def make(key: str, side: Side, dollars: float, reason: str) -> None:
        inst = by_key[key].instrument
        price = price_of(key)
        if price is None or dollars < min_trade_usd:
            return
        qty = _round_qty(dollars / (price * inst.multiplier), inst.asset_type, fractional)
        if qty <= 0:
            return
        o = Order(inst, side, qty, price, reason)
        if o.est_value >= min_trade_usd:
            orders.append(o)

    if mode == "rebalance":
        # sells first so their proceeds are available for buys
        for d in drift:
            if d.gap < 0:
                make(d.key, Side.SELL, -d.gap, f"overweight by ${-d.gap:,.2f}")
        for d in drift:
            if d.gap > 0:
                make(d.key, Side.BUY, d.gap, f"underweight by ${d.gap:,.2f}")
        return orders

    # buy_only: split investable cash across underweights in proportion to their gap
    gaps = {d.key: d.gap for d in drift if d.gap > 0 and price_of(d.key)}
    total_gap = sum(gaps.values())
    if total_gap <= 0 or investable <= 0:
        return orders
    scale = min(1.0, investable / total_gap)
    for key, gap in gaps.items():
        make(key, Side.BUY, gap * scale, f"underweight by ${gap:,.2f}")
    return orders
