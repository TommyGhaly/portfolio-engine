"""Browser edition of the dashboard (GitHub Pages, via stlite: Streamlit running in the page itself).

There is no server. Market data comes from a snapshot published with the site, and whatever
holdings the visitor enters are written to a folder kept in their own browser (IndexedDB).
Share counts and cash are never uploaded (price files are requested by symbol), and the
published site never contains anyone's real holdings.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ENV = "PORTFOLIO_ENGINE_WEB"          # set by web/main.py; unset for `pe dashboard`
FILE = "holdings.yaml"
SOURCE_URL = "https://github.com/TommyGhaly/portfolio-engine"

# Made up, to show the layout. Not anyone's account.
EXAMPLE = {"cash": 500.0, "positions": [
    {"symbol": "VTI", "type": "Stock / ETF", "quantity": 10.0},
    {"symbol": "VXUS", "type": "Stock / ETF", "quantity": 20.0},
    {"symbol": "BND", "type": "Stock / ETF", "quantity": 15.0},
    {"symbol": "GLD", "type": "Stock / ETF", "quantity": 2.0},
    {"symbol": "MSFT", "type": "Stock / ETF", "quantity": 2.0},
]}
MARK = "# example holdings\n"


def active() -> bool:
    return bool(os.environ.get(ENV))


def snapshot_time() -> pd.Timestamp:
    """When the published prices were downloaded (UTC)."""
    import yfinance as yf              # the snapshot reader in web/yfinance.py
    return pd.Timestamp(json.loads(yf.read("meta.json"))["asof"])


def to_yaml(rows: list[dict], cash: float) -> str:
    """Editor rows in the holdings-file format the local dashboard uses."""
    import yaml

    from .views import SCENARIO_TYPES
    merged: dict[tuple[str, str], float] = {}
    for r in rows:
        sym, qty = str(r.get("symbol") or "").strip().upper(), r.get("quantity")
        if sym and qty is not None and float(qty) > 0:          # NaN fails the comparison too
            key = (sym, SCENARIO_TYPES.get(r.get("type"), "STK"))
            merged[key] = merged.get(key, 0.0) + float(qty)
    positions = [{"symbol": s, "quantity": q, **({} if t == "STK" else {"type": t})}
                 for (s, t), q in merged.items()]
    return yaml.safe_dump({"cash": float(cash or 0), "positions": positions}, sort_keys=False)


def from_yaml(text: str) -> tuple[list[dict], float]:
    """Holdings file -> editor rows and cash. Raises ConfigError if it isn't one."""
    import yaml

    from ..config import ConfigError, instrument_from_dict
    from .views import SCENARIO_TYPES
    label = {v: k for k, v in SCENARIO_TYPES.items()}
    try:
        raw = yaml.safe_load(text) or {}
        rows = [{"symbol": (i := instrument_from_dict(p)).symbol,
                 "type": label.get(i.asset_type.value, "Stock / ETF"),
                 "quantity": float(p["quantity"])} for p in raw.get("positions") or []]
        return rows, float(raw.get("cash") or 0)
    except ConfigError:
        raise
    except Exception as e:
        raise ConfigError(f"Not a holdings file: {e}") from e


def ensure_holdings() -> None:
    """First visit: start from the example so every tab has something to show."""
    p = Path(FILE)
    if not p.exists():
        p.write_text(MARK + to_yaml(EXAMPLE["positions"], EXAMPLE["cash"]))


def _store(body: str) -> None:
    Path(FILE).write_text(body)
    st.session_state["web_ver"] = st.session_state.get("web_ver", 0) + 1       # fresh editor keys
    st.session_state.pop("wi_base", None)                    # What-if draft restarts from these


def holdings_panel() -> None:
    """Enter, import, export or clear the holdings kept in this browser."""
    from ..config import ConfigError
    from .views import SCENARIO_TYPES
    text = Path(FILE).read_text()
    example = text.startswith(MARK)
    ver = st.session_state.get("web_ver", 0)
    try:
        rows, cash0 = from_yaml(text)
    except ConfigError:
        rows, cash0 = [], 0.0
    title = "Showing made-up example holdings. Enter yours" if example else "Your holdings (saved in this browser)"
    with st.expander(title, icon=":material/lock:"):
        st.caption("Share counts and cash stay in this browser on this device: they are never uploaded, and other "
                   "visitors can't see them. The page does fetch price files by symbol from GitHub. Clearing "
                   "your browser's site data erases your holdings, so download a copy to keep or to move "
                   "to another device.")
        left, right = st.columns([3, 2], gap="large")
        with left:
            edited = st.data_editor(
                pd.DataFrame(rows, columns=["symbol", "type", "quantity"]), key=f"web_ed_{ver}",
                num_rows="dynamic", hide_index=True, width="stretch",
                column_config={
                    "symbol": st.column_config.TextColumn("Symbol", required=True),
                    "type": st.column_config.SelectboxColumn("Type", options=list(SCENARIO_TYPES),
                                                             default="Stock / ETF", required=True),
                    "quantity": st.column_config.NumberColumn("Shares", min_value=0.0, step=0.0001,
                                                              format="plain", required=True)})
            cash = st.number_input("Cash ($)", 0.0, value=cash0, step=100.0, key=f"web_cash_{ver}")
            if st.button("Save in this browser", type="primary", key="web_save"):
                _store(to_yaml(edited.to_dict("records"), cash))
                st.rerun()
        with right:
            up = st.file_uploader("Import a holdings.yaml", type=["yaml", "yml"], key=f"web_up_{ver}",
                                  help="The same file `pe` uses. It's read inside this page, not sent anywhere.")
            if up is not None:
                try:
                    _store(to_yaml(*from_yaml(up.getvalue().decode("utf-8", "replace"))))
                    st.rerun()
                except ConfigError as e:
                    st.error(str(e))
            st.download_button("Download a copy", text.removeprefix(MARK), file_name=FILE, width="stretch",
                               mime="text/yaml", key="web_down")
            if st.button("Erase and go back to the example", width="stretch", key="web_reset",
                         disabled=example):
                Path(FILE).unlink(missing_ok=True)
                ensure_holdings()
                _store(Path(FILE).read_text())
                st.rerun()
