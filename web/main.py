"""Entry point of the browser build: point everything at the snapshot, then run the normal app."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["PORTFOLIO_ENGINE_WEB"] = "1"
if (ROOT / "base_url.txt").exists():                       # written by index.html
    os.environ["PORTFOLIO_ENGINE_DATA"] = (ROOT / "base_url.txt").read_text().strip()

# Holdings and saved scenarios use relative paths, so they land here: a folder index.html
# mounts on the browser's own storage.
MINE = Path(os.environ.get("PORTFOLIO_ENGINE_HOME", "/mine"))
MINE.mkdir(parents=True, exist_ok=True)
os.chdir(MINE)

import portfolio_engine  # noqa: E402
from portfolio_engine import market  # noqa: E402
from portfolio_engine.dashboard import web  # noqa: E402
from portfolio_engine.research import data  # noqa: E402

market.HOLDINGS_READER = __import__("yfinance").read
data.CACHE = Path("/tmp/portfolio-cache")                  # keep price caches out of browser storage
web.ensure_holdings()
runpy.run_path(str(Path(portfolio_engine.__file__).parent / "dashboard" / "app.py"), run_name="__main__")
