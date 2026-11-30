"""Interactive Brokers adapter (via ib_async + IB Gateway/TWS running locally).

Authentication happens in IB Gateway itself: you log in there with your IBKR
credentials and 2FA. This app never sees or stores your password or any API key.

NOTE: written against the ib_async API but not yet exercised against a live
Gateway. Run `pe status` and `pe plan` (both read-only) before `pe run`.
"""
from __future__ import annotations

import math

from ..models import AssetType, Instrument, Order, OrderResult, Position, Side, Snapshot

TERMINAL = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}


def _contract(inst: Instrument):
    from ib_async import Bond, Contract, Crypto, Forex, Future, Option, Stock

    t = inst.asset_type
    if inst.con_id:
        return Contract(conId=inst.con_id, exchange=inst.exchange)
    if t == AssetType.STOCK:
        return Stock(inst.symbol, inst.exchange, inst.currency)
    if t == AssetType.OPTION:
        return Option(inst.symbol, inst.expiry, inst.strike, inst.right, inst.exchange,
                      multiplier=str(int(inst.multiplier)), currency=inst.currency)
    if t == AssetType.FUTURE:
        return Future(inst.symbol, inst.expiry, inst.exchange, currency=inst.currency)
    if t == AssetType.CRYPTO:
        return Crypto(inst.symbol, inst.exchange or "PAXOS", inst.currency)
    if t == AssetType.FOREX:
        return Forex(inst.symbol)
    if t == AssetType.FUND:
        return Contract(secType="FUND", symbol=inst.symbol, exchange=inst.exchange, currency=inst.currency)
    if t == AssetType.BOND:
        return Bond(symbol=inst.symbol, exchange=inst.exchange, currency=inst.currency)
    raise ValueError(f"unsupported asset type {t}")


def _good(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and x > 0


class IBKRBroker:
    def __init__(self, host: str, port: int, client_id: int, account: str = "", fill_timeout: float = 60):
        self.host, self.port, self.client_id, self.account = host, port, client_id, account
        self.fill_timeout = fill_timeout
        self.ib = None
        self._contracts: dict[str, object] = {}

    def connect(self, readonly: bool = True) -> None:
        from ib_async import IB
        self.ib = IB()
        self.ib.connect(self.host, self.port, clientId=self.client_id, readonly=readonly,
                        account=self.account)
        self.ib.reqMarketDataType(4)   # live if subscribed, else delayed/frozen for sizing

    def _qualify(self, instruments: list[Instrument]) -> None:
        todo = [i for i in instruments if i.key not in self._contracts]
        if not todo:
            return
        contracts = [_contract(i) for i in todo]
        qualified = self.ib.qualifyContracts(*contracts)
        if len(qualified) != len(contracts):
            ok = {id(c) for c in qualified}
            bad = [i.symbol for i, c in zip(todo, contracts) if id(c) not in ok]
            raise RuntimeError(f"IBKR could not identify: {', '.join(bad)}. Check symbol/exchange/currency.")
        for i, c in zip(todo, contracts):
            self._contracts[i.key] = c

    def snapshot(self, instruments: list[Instrument]) -> Snapshot:
        self._qualify(instruments)
        by_conid = {c.conId: key for key, c in self._contracts.items()}
        inst_by_key = {i.key: i for i in instruments}

        positions: dict[str, Position] = {}
        for item in self.ib.portfolio(self.account):
            key = by_conid.get(item.contract.conId)
            if key is None:   # holding not in your targets: tracked for display only
                c = item.contract
                inst = Instrument(c.symbol, AssetType(c.secType) if c.secType in AssetType._value2member_map_
                                  else AssetType.STOCK, c.exchange or "SMART", c.currency,
                                  multiplier=float(c.multiplier or 1), con_id=c.conId)
                key = inst.key
            else:
                inst = inst_by_key[key]
            positions[key] = Position(inst, float(item.position), float(item.marketPrice))

        tickers = self.ib.reqTickers(*[self._contracts[i.key] for i in instruments])
        prices = {}
        for inst, tk in zip(instruments, tickers):
            p = tk.marketPrice()
            if not _good(p):
                p = tk.close
            if _good(p):
                prices[inst.key] = float(p)

        # Spendable cash = the smaller of cash and available funds, so we never borrow on margin.
        vals = {(v.tag, v.currency): v.value for v in self.ib.accountSummary(self.account)}
        cash = float(vals.get(("TotalCashValue", "USD"), 0) or 0)
        avail = float(vals.get(("AvailableFunds", "USD"), cash) or 0)
        return Snapshot(cash=min(cash, avail), positions=positions, prices=prices)

    def submit(self, order: Order, limit_price: float | None) -> OrderResult:
        from ib_async import LimitOrder, MarketOrder

        self._qualify([order.instrument])
        contract = self._contracts[order.instrument.key]
        action = "BUY" if order.side == Side.BUY else "SELL"
        t = order.instrument.asset_type

        if t == AssetType.CRYPTO and order.side == Side.BUY:
            # IBKR crypto buys are sized in cash and must be IOC
            ib_order = MarketOrder(action, 0, tif="IOC")
            ib_order.cashQty = round(order.est_value, 2)
        elif t == AssetType.FUND:
            ib_order = MarketOrder(action, order.quantity)   # mutual funds trade at end-of-day NAV
        elif limit_price is not None:
            ib_order = LimitOrder(action, order.quantity, limit_price, tif="DAY")
        else:
            ib_order = MarketOrder(action, order.quantity, tif="DAY")
        if self.account:
            ib_order.account = self.account

        trade = self.ib.placeOrder(contract, ib_order)
        waited = 0.0
        while not trade.isDone() and waited < self.fill_timeout:
            self.ib.sleep(1)
            waited += 1
        st = trade.orderStatus
        msg = "; ".join(e.message for e in trade.log if e.message)
        return OrderResult(order, st.status, float(st.filled), float(st.avgFillPrice or 0),
                           broker_id=str(trade.order.orderId), message=msg)

    def disconnect(self) -> None:
        if self.ib is not None:
            self.ib.disconnect()
