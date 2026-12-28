# portfolio-engine

A personal quant stack in two layers:

1. **Research**: alpha signals, risk models, portfolio optimizers, a walk-forward backtester and Monte Carlo simulation. It works on price data only and never touches a brokerage account.
2. **Execution**: turns target weights into a trade list and sends it to Interactive Brokers. It has hard guardrails, a typed confirmation step and an audit log.

```
research:   prices ─► alpha ─► risk model ─► optimizer ─► backtest / simulate
                                                │
                                     pe optimize --write-targets
                                                ▼
execution:  config.yaml targets ─► engine ─► guardrails ─► confirm ─► IBKR
```

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,data]'      # data = yfinance for downloading prices
python scripts/check_private.py --install   # pre-commit privacy hook
pytest
```

## Research

```bash
pe backtest --tickers SPY TLT GLD VNQ --compare           # every optimizer side by side
pe backtest --tickers SPY TLT GLD --method hrp --cost-bps 5 --rebalance M
pe optimize --tickers SPY TLT GLD --method risk_parity --max-weight 0.5
pe simulate --tickers SPY TLT GLD --years 20 --initial 1000 --monthly 200 --engine bootstrap
pe backtest --synthetic 10 --compare                      # no download needed
```

Tickers in these examples only illustrate the syntax.

| Module | What's in it |
|---|---|
| `research/alpha.py` | Momentum (12-1), short-term reversal, low volatility, trend; cross-sectional z-scores; signal blending; information coefficient (IC), IC IR and an overlap-corrected IC t-stat; the fundamental law (IR ≈ IC × √breadth); Grinold's IC × vol × score return forecasts |
| `research/risk.py` | Sample, EWMA and Ledoit-Wolf covariance; PCA statistical factor model with factor/specific risk breakdown; risk contributions; VaR, CVaR, max drawdown |
| `research/optimize.py` | Equal weight, inverse vol, minimum variance, risk parity (ERC), Hierarchical Risk Parity, max Sharpe, mean-variance. Long-only with a per-asset cap |
| `research/backtest.py` | Walk-forward with no look-ahead: decide at the close, trade the next bar, holdings drift between rebalances, costs charged on turnover; CAGR / Sharpe / Sortino / Calmar / turnover, plus beta, Jensen's alpha, tracking error and information ratio against a benchmark (`--benchmark`, default SPY) |
| `research/simulate.py` | Monte Carlo with monthly contributions: multivariate normal (GBM) or block bootstrap of history; wealth percentiles, chance of ending below what you put in, drawdown distribution |
| `research/timing.py` | Sell timing: hindsight best exit and best buy/sell pair per holding; moving-average and trailing-stop sell rules with no look-ahead, cash interest and switch costs, compared with never selling |

## Dashboard

```bash
pip install -e '.[dashboard]'
pe dashboard                 # opens http://127.0.0.1:8501
```

A local, **view-only** Streamlit app:
- **Research tab:** growth-of-$1 and drawdown charts for each optimizer, the stats table, today's weights compared with each holding's share of risk, weights over time, a Monte Carlo range chart with monthly contributions, and rolling signal quality (shown with 5 or more assets): IC, IC IR, its t-stat, and the best-case information ratio from the fundamental law. Every strategy also gets alpha, tracking error and information ratio vs. SPY.
- **Market tab:** a Robinhood-style list view. It shows the S&P 500, Nasdaq 100, Dow and Russell 2000, then the 11 S&P 500 sectors. Each row has the price, a colored % change and a trend line, intraday for Today and 1W. At the top, a **Market map** shows the 11 sectors as soft, rounded, gradient tiles sized by S&P 500 weight. **Click a sector and it glides open into its companies**, the breadcrumb goes back, and colors ease between live refreshes (a small HTML/JS component in `dashboard/market_map.html`). Below it, a **Market breakdown** shows one bar for the whole market split by sector, one bar per sector split into its companies by size (colored by each one's move), and **What moved the market**, the companies that added or took away the most percentage points of the S&P 500's move. Tap a sector to open its page: a big price and change, a line chart, and a searchable, sortable list of **every company in that sector** with a "You own" badge. Companies and sector weights come from the SPDR funds' daily holdings files.
- **Live prices:** with the header toggle on, the Holdings risk and Account tabs re-price `holdings.yaml` every 15 s to 5 min and show today's gain or loss. Quotes come from Yahoo Finance and can be about 15 minutes delayed.
- **Research tab → My holdings:** backtests your current dollar weights ("your mix") against every optimizer on the same holdings. It then tests what adding new money to one diversifier (bonds, gold, international stocks, sectors and more) would have done to volatility, beta, drawdown and concentration. It also shows a risk-balanced reweighting of what you already own. This is analysis of past data, not a recommendation. For any strategy, **How to get there** shows two paths from your current holdings. **Buy only:** the exact new money needed, how many contributions at your budget get you within a few points, and your next contribution. **Rebalance now:** the sell and buy list.
- **Never-sell backtests** (Research tab, on by default): every strategy starts from your current mix and is steered only by buying with a fixed contribution each month, week or quarter. Nothing is ever sold, matching how the Contribute tab and `pe contribute` work. It reports time-weighted returns, the account value in dollars, beta to SPY, and how far the actual mix drifted from each target. An **Exposure vs. return** chart plots each strategy's return against its beta, volatility or worst drop.
- **Reduce exposure without giving up too much return** (Research → My holdings): adds new money to one candidate fund at a time and reports the change in beta, the change in return (interest and dividends included), and the return given up per 0.10 of beta removed. Measured over 3, 5 or 10 years.
- **When would selling have paid?** (Research → My holdings): for each holding over 1 to 10 years, the best day to have sold in hindsight (and how far today's price is below it), the best buy-then-sell pair, and two sell rules you could have followed at the time (below an N-day average, or a trailing stop with a buy-back) compared with never selling. Rules decide at the close and trade the next day; cash interest and switch costs are settings, taxes are not modelled. Logic in `research/timing.py`.
- **Holdings risk tab:** volatility, beta, VaR and drawdown of your holdings file, return, Sharpe and Sortino, and alpha / tracking error / information ratio against the benchmark, with where the money is vs. where the risk is and a correlation heatmap.
- **Account tab:** a simulated demo account, or your IBKR account over a **read-only** connection. Shows cash, drift against targets, a preview of the next `pe plan` with its guardrail result, holdings outside your targets, and trade history from the ledger.

It follows your system light/dark setting (switch under ⋮ → Settings), with softer backgrounds than pure white or black.

Privacy and safety: it binds to `127.0.0.1` only, Streamlit's usage statistics are off, the "Deploy" (publish to cloud) button is hidden, and **no button places orders**. Trading stays in the terminal (`pe run` + CONFIRM).

## Execution (live account)

Requires an Interactive Brokers account and **IB Gateway** (or TWS) running locally with the API enabled. You log in inside Gateway with your own credentials and 2FA. This app never sees or stores a password or API key.

```bash
cp config.example.yaml config.yaml   # git-ignored; set your own targets and limits
pe status                            # holdings vs targets          (read-only)
pe plan                              # proposed orders + guardrails  (read-only)
pe run                               # plan → type CONFIRM → submit
pe order buy 1 XYZ --type OPT --expiry 20271217 --strike 100 --right C   # one explicit order
pe halt / pe resume                  # kill switch
```

**Security types:** stocks and ETFs (any exchange or currency), mutual funds, bonds and crypto can be weight-funded. Options can be weight-funded once derivatives are enabled. Futures and forex are available only through `pe order`, because "put X% of my cash here" doesn't make sense for margined contracts or currency conversions.

**Guardrails** (any violation blocks the whole run):
- Weights must add up to 1.0 or less. Duplicate targets and disabled asset types are rejected.
- `max_order_usd` and `max_run_usd` caps. Derivatives need an opt-in plus a `max_contracts` limit.
- Uses only the smaller of cash and available funds, so it never borrows on margin.
- Marketable **limit** orders capped at `max_slippage_pct` instead of raw market orders.
- US market-hours check (crypto exempt). It doesn't know exchange holidays.
- The same plan can't be submitted twice on the same day without `--force`.
- `HALT` kill switch, checked both before planning and right before submitting.
- Planning uses a read-only connection. Trading permission is used only after you type `CONFIRM`.
- Every plan and fill is appended to `logs/ledger.jsonl` (git-ignored).

**Status:** the IBKR adapter is written against `ib_async` but hasn't yet been run against a live Gateway. Run `pe status` and `pe plan` first, which are read-only, and start with small `max_order_usd` and `max_run_usd` caps.

## Manual mode (Robinhood and other apps with no API)

Robinhood has no official API for stocks, and unofficial ones need your password and break its terms. Manual mode keeps the planning and leaves order entry to you:

```bash
cp holdings.example.yaml holdings.yaml     # git-ignored; enter cash + holdings from the app
pe --broker manual status                  # (or set broker.type: manual in config.yaml)
pe --broker manual plan                    # "Buy $42.10 of AAA ..." checklist
pe --broker manual run                     # same list; type DONE after placing them in the app
```

- Prices come from the latest Yahoo Finance close, or from a `prices:` section in the holdings file.
- Set `fractional: true` to get dollar amounts, which is how Robinhood's fractional orders work. Leave it false for whole shares.
- Typing `DONE` updates `holdings.yaml` with **estimated** fills and writes the run to the ledger. Then correct cash and quantities to what the app shows.
- Nothing contacts the brokerage. `pe order` is turned off in this mode.
- The dashboard's Account tab has a **Manual (holdings file)** source.

### Factor exposure

Which broad forces your holdings move with, from the same `holdings.yaml`:

```bash
pe exposure                 # 3 years, cash counted
pe exposure --years 5 --exclude-cash
```

It regresses daily returns on ETF-built factors: Market (SPY), Size (IWM−SPY), Value (IWD−IWF), Momentum (MTUM−SPY), Quality (QUAL−SPY), Rates (IEF), Commodities (DBC), Gold (GLD) and the US dollar (UUP). Style spreads have their own market sensitivity removed, so the Market loading equals your beta and the rest are tilts on top of it.

An exposure is flagged **heavy** when it's statistically clear (|t| ≥ 2) *and* adds at least 2.5 points of yearly swing. It also shows each holding's loadings and a sector look-alike: the long-only mix of sector funds that best tracked your returns (returns-based style analysis). The dashboard's **Exposure** tab shows the same results.

### Contribution planner

How much of each holding to buy with a budget, as dollar amounts plus the shares they buy at the current price:

```bash
pe contribute 100                                  # keep today's mix
pe contribute 100 --method risk_parity --repeats 12   # drift toward risk-balanced weights
pe contribute 500 --whole                          # whole shares only
```

Methods: `current`, `equal`, `risk_parity`, `min_var`, `returns` (weight ∝ past 3-year annualized return), `return_per_risk` (weight ∝ return ÷ volatility), `targets` (from config.yaml). The two return methods give holdings that lost money over the window nothing. Each contribution only **buys**, and it buys what's furthest below target, so repeating it moves the mix toward the target without selling. The dashboard's **Contribute** tab shows the same split. It also tests, over every starting month since 2012, how a lump sum compares with spreading the money out weekly, biweekly or monthly.

### Holdings risk

Measures the risk of what you hold today, using the same `holdings.yaml`:

```bash
pe risk                          # vs SPY over 3 years
pe risk --benchmark QQQ --years 5
pe risk --exclude-cash           # invested holdings only
```

It reports annual volatility, beta and correlation to the benchmark, the share of variance that comes from the market, historical 1-day VaR and CVaR (in % and $), max drawdown, and each holding's share of dollars vs. share of risk. The dashboard's **Holdings risk** tab shows the same numbers with charts and a correlation heatmap.

Cash counts as a holding with zero return and zero risk, so the numbers describe the whole account. Use `--exclude-cash` (or the dashboard's **Count cash** toggle) to measure invested holdings only. Today's weights are held fixed over the window. Holdings with no public price history (e.g. private companies) count toward total value but are listed separately instead of being assumed riskless.

## Website (GitHub Pages)

The dashboard also runs at **https://tommyghaly.github.io/portfolio-engine/** with nothing to install and no server. [stlite](https://github.com/whitphx/stlite) runs the same `app.py` inside the browser, on a price snapshot that `.github/workflows/pages.yml` publishes after the US close each weekday.

- **Your holdings stay in your browser.** The site opens with made-up examples. Enter yours or import a `holdings.yaml` at the top of the page; it's saved in that browser only. Share counts and cash are never sent anywhere. Price files are fetched by symbol.
- **Differences from `pe dashboard`:** prices are daily, not live. Symbols are limited to the S&P 1500 plus the common ETFs, stocks and coins listed in `web/build.py`. There's no broker connection or `config.yaml` targets.

Build it locally:

```bash
python web/build.py                                # download prices and build _site/
python web/build.py --reuse-data                   # rebuild the app only
python -m http.server 8600 --bind 127.0.0.1 -d _site
```

## Privacy

`config.yaml`, `holdings*.yaml`, `targets*.yaml`, `logs/`, `.env` and `HALT` are git-ignored. `scripts/check_private.py` runs as a pre-commit hook. It blocks those files and any staged text that looks like an IBKR account id, an account or routing number, a card number, an API key or a token. The website build packages only git-tracked files, so none of these can reach the site.

## Disclaimer

This is personal software for research and for managing my own account. It isn't investment advice. Backtests and simulations describe the past and aren't forecasts.
