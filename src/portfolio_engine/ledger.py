"""Append-only audit log and duplicate-run protection."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

from .models import Order, OrderResult


def plan_fingerprint(orders: list[Order], day: date | None = None) -> str:
    """Same orders on the same day -> same fingerprint. Used to stop accidental re-runs."""
    day = day or date.today()
    body = sorted(f"{o.instrument.key}|{o.side.value}|{o.quantity:.8f}" for o in orders)
    return hashlib.sha256((day.isoformat() + "\n" + "\n".join(body)).encode()).hexdigest()[:16]


class Ledger:
    def __init__(self, path: str | Path = "logs/ledger.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: dict) -> None:
        record["ts"] = datetime.now(timezone.utc).isoformat()
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def already_submitted(self, fingerprint: str) -> bool:
        return any(r.get("event") == "run_submitted" and r.get("fingerprint") == fingerprint
                   for r in self.records())

    def log_plan(self, fingerprint: str, orders: list[Order], submitted: bool) -> None:
        self._write({"event": "run_submitted" if submitted else "run_planned",
                     "fingerprint": fingerprint,
                     "orders": [o.describe() for o in orders]})

    def log_result(self, fingerprint: str, r: OrderResult) -> None:
        self._write({"event": "order_result", "fingerprint": fingerprint,
                     "order": r.order.describe(), "status": r.status, "filled": r.filled,
                     "avg_price": r.avg_price, "broker_id": r.broker_id, "message": r.message})

    def log_event(self, event: str, **data) -> None:
        self._write({"event": event, **data})
