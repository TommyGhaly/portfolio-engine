#!/usr/bin/env python3
"""Build the GitHub Pages site into _site/: the app, plus a fresh market-data snapshot.

    python web/build.py                 # download prices and build (a few minutes)
    python web/build.py --reuse-data    # rebuild the app around the last snapshot

Only git-tracked files are packaged, so holdings.yaml, config.yaml and logs/ (git-ignored)
cannot end up on the site even when it is built on your own computer.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_site"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
sys.path = [p for p in sys.path if Path(p or ".").resolve() != ROOT / "web"]      # keep the real yfinance importable

from check_private import ALLOWED_PATHS, BLOCKED_PATHS  # noqa: E402

from portfolio_engine import market as M  # noqa: E402
from portfolio_engine.dashboard.views import DIVERSIFIERS  # noqa: E402
from portfolio_engine.research import factors as F  # noqa: E402

REQUIREMENTS = ["numpy", "scipy", "PyYAML", "jinja2", "tzdata", "plotly==7.2.0"]
SINCE = "1990-01-01"
MIN_COVERAGE = 0.95           # publish nothing rather than a snapshot with holes; the old site stays up

# Popular symbols outside the S&P 1500, so visitors can enter common holdings.
ETFS = """VTI VOO IVV VT VXUS VEA VWO VUG VTV VB VO VIG VYM SCHD SCHB SCHG SPYM SPTM RSP QQQM QQQ DIA IWM IWB
IWF IWD IWN IWO IJH IJR MTUM QUAL VLUE USMV SPLV ACWI EFA EEM IEFA IEMG EWJ EWZ FXI INDA MCHI
BND AGG BNDX TLT IEF SHY BIL SGOV TIP LQD HYG MUB VCIT VCSH GOVT JEPI JEPQ
GLD IAU SLV GDX DBC PDBC USO UNG UUP VNQ SCHH IYR VGT SMH SOXX XBI IBB KRE XOP XHB XRT ITA ICLN TAN ARKK
TQQQ SQQQ UPRO SPXL SSO QLD SOXL SOXS IBIT ETHA""".split()
STOCKS = """TSM ASML BABA NVO SHOP SAP TM SONY ARM SPOT MELI PDD NIO SE BIDU JD RIVN LCID SNOW NET RBLX U
SOFI HOOD PLTR COIN MSTR RDDT AFRM UPST DKNG ZM ROKU PINS SNAP LYFT GME AMC BB NOK T F ANT CRWV CRCL FIG""".split()
CRYPTO = "BTC-USD ETH-USD SOL-USD XRP-USD ADA-USD DOGE-USD LTC-USD".split()


def snapshot_module():
    """web/yfinance.py under another name: its pack() defines the file format the site reads."""
    spec = importlib.util.spec_from_file_location("snapshot", ROOT / "web" / "yfinance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_data(dest: Path) -> None:
    snap = snapshot_module()
    shutil.rmtree(dest, ignore_errors=True)
    (dest / "h").mkdir(parents=True)
    (dest / "funds").mkdir()

    funds = {}
    for fund in ["SPY", "SPTM", *M.SECTOR_FUNDS]:
        funds[fund] = M.fund_holdings(fund)
        funds[fund].to_csv(dest / "funds" / f"{fund}.csv", index=False)
    members = sorted({s for f in M.SECTOR_FUNDS for s in funds[f]["symbol"]})
    core = [*M.INDICES, *M.SECTOR_FUNDS, *F.factor_tickers(), *F.SECTORS, *DIVERSIFIERS]
    wanted = list(dict.fromkeys([*core, *ETFS, *STOCKS, *members, *funds["SPTM"]["symbol"]]))

    print(f"Downloading {len(wanted)} stocks and funds…", flush=True)
    px = M.chunked_history(wanted, "max", chunk=100).loc[SINCE:]
    have = set(px.columns)
    lost_core = [s for s in core if s not in have]
    if lost_core or len(have) < MIN_COVERAGE * len(wanted):
        sys.exit(f"Snapshot incomplete: {len(have)} of {len(wanted)} symbols; missing core: {lost_core}")
    coins = M.chunked_history(CRYPTO, "max").loc[SINCE:]        # apart: coins also trade on weekends

    recent = px.loc[px.index[-1] - pd.DateOffset(years=5, days=10):].dropna(axis=1, how="all")
    (dest / "bulk.npz").write_bytes(snap.pack(recent))
    for df in (px, coins):
        for s in df.columns:
            (dest / "h" / f"{s}.npz").write_bytes(snap.pack(df[[s]].dropna()))
    for period in M.INTRADAY:
        day = M.intraday([*M.INDICES, *M.SECTOR_FUNDS, *members], period)
        (dest / f"intraday_{period}.npz").write_bytes(snap.pack(day))
    (dest / "symbols.json").write_text(json.dumps(sorted([*px.columns, *coins.columns])))
    (dest / "meta.json").write_text(json.dumps({"asof": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
                                               "last_close": f"{px.index[-1]:%Y-%m-%d}"}))
    print(f"{len(have)} of {len(wanted)} symbols, through {px.index[-1]:%Y-%m-%d}; "
          f"missing: {sorted(set(wanted) - have)}")


def is_private(path: str) -> bool:
    return path not in ALLOWED_PATHS and any(r.search(path) for r in BLOCKED_PATHS)


def build_app(dest: Path) -> None:
    tracked = subprocess.run(["git", "ls-files", "--cached", "src/portfolio_engine"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.split()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in tracked:
            if is_private(f):
                sys.exit(f"Refusing to publish {f}")
            z.write(ROOT / f, Path(f).relative_to("src"))
        for f in ("main.py", "yfinance.py"):
            z.write(ROOT / "web" / f, f)


def theme_config() -> dict:
    """The theme in .streamlit/config.toml as the flat keys stlite takes."""
    def flat(d, prefix):
        for k, v in d.items():
            yield from flat(v, f"{prefix}.{k}") if isinstance(v, dict) else [(f"{prefix}.{k}", v)]
    raw = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    return dict([*flat(raw["theme"], "theme"), *flat(raw["client"], "client")])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse-data", action="store_true", help="keep the snapshot from the last build")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    data = next(iter(sorted(OUT.glob("data-*"))), None)
    if not (args.reuse_data and data):
        build_data(OUT / "fresh")
        data = OUT / "fresh"
    # A new name per build: a page never mixes one day's app with another day's cached prices.
    build = f"{pd.Timestamp.now('UTC'):%Y%m%d%H%M%S}"
    data.rename(OUT / f"data-{build}")
    for old in [*OUT.glob("app-*.zip"), *(d for d in OUT.glob("data-*") if d.name != f"data-{build}")]:
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    build_app(OUT / f"app-{build}.zip")
    html = (ROOT / "web" / "index.html").read_text()
    for key, value in {"__BUILD__": build, "__REQUIREMENTS__": json.dumps(REQUIREMENTS),
                       "__CONFIG__": json.dumps(theme_config())}.items():
        html = html.replace(key, value)
    (OUT / "index.html").write_text(html)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"Built {OUT} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
