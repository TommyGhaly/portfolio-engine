"""Manual broker: for brokerages with no supported trading API (e.g. Robinhood).

The account lives in a local, git-ignored YAML file you keep up to date:

    cash: 250.00
    positions:
      - { symbol: AAA, quantity: 6.13 }
      - { symbol: BTC, type: CRYPTO, quantity: 0.01 }
    prices:            # optional overrides; otherwise the latest close from yfinance
      AAA: 101.25

This broker never contacts a brokerage. `submit` only *records* an order you say
you placed yourself, by updating the file's cash and quantities.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import yaml

from ..config import ConfigError, instrument_from_dict
from ..models import AssetType, Instrument, Order, OrderResult, Position, Side, Snapshot

PriceFn = Callable[[list[Instrument]], dict[str, float]]

HEADER = ("# Manual-mode holdings (git-ignored). Edit to match your brokerage app.\n"
          "# `pe run` in manual mode updates this file with ESTIMATED fills; correct\n"
          "# quantities and cash to the real numbers from the app afterwards.\n")


def yahoo_symbol(inst: Instrument) -> str:
    if inst.asset_type == AssetType.CRYPTO:
        return f"{inst.symbol}-{inst.currency}"
    return inst.symbol.replace(".", "-")          # BRK.B -> BRK-B


def yfinance_quotes(symbols: list[str]) -> dict[str, tuple[float, float]]:
    """{yahoo symbol: (latest price, previous close)}. During market hours Yahoo's
    daily bar for today is the current (delayed ~15 min) price. Missing symbols are absent."""
    if not symbols:
        return {}
    try:
        import yfinance as yf
    except ImportError as e:
        raise ConfigError("Manual mode needs prices: pip install -e '.[data]', "
                          "or put a `prices:` section in your holdings file.") from e
    import logging
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    syms = list(dict.fromkeys(symbols))
    raw = yf.download(syms, period="7d", progress=False, threads=False, auto_adjust=False)
    if raw is None or raw.empty:
        return {}
    close = raw["Close"]
    if not hasattr(close, "columns"):                 # single ticker -> Series
        close = close.to_frame(syms[0])
    out = {}
    for s in syms:
        if s not in close.columns:
            continue
        col = close[s].dropna()
        col = col[col > 0]
        if len(col):
            out[s] = (float(col.iloc[-1]), float(col.iloc[-2]) if len(col) > 1 else float(col.iloc[-1]))
    return out


def yfinance_prices(instruments: list[Instrument]) -> dict[str, float]:
    """Latest price per instrument key."""
    q = yfinance_quotes([yahoo_symbol(i) for i in instruments])
    return {i.key: q[yahoo_symbol(i)][0] for i in instruments if yahoo_symbol(i) in q}


class ManualBroker:
    manual = True

    def __init__(self, holdings_file: str | Path, price_fn: PriceFn = yfinance_prices):
        self.path = Path(holdings_file)
        self.price_fn = price_fn
        self.readonly = True
        self._cash = 0.0
        self._positions: dict[str, Position] = {}
        self._overrides: dict[str, float] = {}
        self._dirty = False

    # ------------------------------------------------------------------ file io
    def _load(self) -> None:
        if not self.path.exists():
            raise ConfigError(f"{self.path} not found. Copy holdings.example.yaml to "
                              f"{self.path.name} and enter your cash and holdings.")
        raw = yaml.safe_load(self.path.read_text()) or {}
        self._cash = float(raw.get("cash", 0))
        self._overrides = {str(k).upper(): float(v) for k, v in (raw.get("prices") or {}).items()}
        self._positions = {}
        for p in raw.get("positions") or []:
            if "quantity" not in p:
                raise ConfigError(f"{self.path}: position needs a quantity: {p}")
            inst = instrument_from_dict(p)
            if inst.key in self._positions:
                raise ConfigError(f"{self.path}: {inst.symbol} is listed twice")
            self._positions[inst.key] = Position(inst, float(p["quantity"]), 0.0)

    def _save(self) -> None:
        positions = []
        for pos in self._positions.values():
            if abs(pos.quantity) < 1e-12:
                continue
            d = {"symbol": pos.instrument.symbol, "quantity": round(pos.quantity, 8)}
            if pos.instrument.asset_type != AssetType.STOCK:
                d["type"] = pos.instrument.asset_type.value
            if pos.instrument.currency != "USD":
                d["currency"] = pos.instrument.currency
            positions.append(d)
        body = {"cash": round(self._cash, 2), "positions": positions}
        if self._overrides:
            body["prices"] = self._overrides
        self.path.write_text(HEADER + yaml.safe_dump(body, sort_keys=False))

    # ------------------------------------------------------------- Broker API
    def connect(self, readonly: bool = True) -> None:
        self.readonly = readonly
        self._load()

    def snapshot(self, instruments: list[Instrument]) -> Snapshot:
        wanted = {i.key: i for i in instruments}
        wanted.update({k: p.instrument for k, p in self._positions.items()})
        prices = {k: self._overrides[i.symbol] for k, i in wanted.items() if i.symbol in self._overrides}
        missing = [i for k, i in wanted.items() if k not in prices]
        prices.update(self.price_fn(missing))
        for k, pos in self._positions.items():
            pos.price = prices.get(k, 0.0)
        return Snapshot(cash=self._cash, positions=dict(self._positions),
                        prices={k: prices[k] for k in wanted if k in prices})

    def submit(self, order: Order, limit_price: float | None) -> OrderResult:
        """Record an order the user placed by hand. Nothing leaves this machine."""
        if self.readonly:
            raise RuntimeError("submit called on a read-only connection")
        sign = 1 if order.side == Side.BUY else -1
        key = order.instrument.key
        pos = self._positions.get(key) or Position(order.instrument, 0.0, order.est_price)
        pos.quantity += sign * order.quantity
        pos.price = order.est_price
        self._positions[key] = pos
        self._cash -= sign * order.est_value
        self._dirty = True
        return OrderResult(order, "Recorded", order.quantity, order.est_price,
                           message="placed by hand; estimated fill")

    def disconnect(self) -> None:
        if self._dirty:
            self._save()
            self._dirty = False
