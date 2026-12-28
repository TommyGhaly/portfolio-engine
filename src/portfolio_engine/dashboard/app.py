"""Streamlit dashboard. Launch with `pe dashboard` (binds to 127.0.0.1 only).

View-only by design: there is no button that places orders.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio_engine.config import ConfigError, load_config, parse_config
from portfolio_engine.dashboard import views as V
from portfolio_engine.dashboard import web as W
from portfolio_engine.research.data import DataError, download, synthetic_prices
from portfolio_engine.research.optimize import OPTIMIZERS
from portfolio_engine.research.risk import COV_MODELS

st.set_page_config(page_title="Portfolio Engine", page_icon="📈", layout="wide")

# ---------------------------------------------------------------- palette (validated reference instance)
# Light and dark are separately chosen steps of the same hues, not an automatic inversion.
# Streamlit reruns this script on every interaction, so the active theme is re-read each time.
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
if DARK:
    PAGE = "#1a1a19"                 # matches [theme.dark] backgroundColor
    SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]
    NEUTRAL, MEDIAN = "#8f8d84", "#9ec5f4"
    BAND = ("rgba(57,135,229,0.16)", "rgba(57,135,229,0.34)")
    DIVERGING = [[0.0, "#6da7ec"], [0.25, "#2f5f99"], [0.5, "#383835"], [0.75, "#a04a4a"], [1.0, "#e66767"]]
else:
    PAGE = "#f6f5f1"                 # matches [theme.light] backgroundColor
    SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    NEUTRAL, MEDIAN = "#a3a199", "#184f95"
    BAND = ("rgba(42,120,214,0.12)", "rgba(42,120,214,0.28)")
    # Diverging blue <-> red, gray midpoint, equal steps per arm (correlation: red = move together)
    DIVERGING = [[0.0, "#184f95"], [0.25, "#6da7ec"], [0.5, "#f0efec"], [0.75, "#f09a99"], [1.0, "#e34948"]]
YOUR_MIX = "your mix"
METHOD_COLOR = {m: SERIES[i] for i, m in enumerate(OPTIMIZERS)}      # fixed by entity, never by rank
METHOD_COLOR[YOUR_MIX] = SERIES[7]
FONT = "Source Sans, -apple-system, sans-serif"   # match Streamlit's text

# ---------------------------------------------------------------- plain-language names
# Internal keys stay as-is (code, CLI, cache); these are only what the screen shows.
NAME = {
    YOUR_MIX: "Your current mix",
    "equal": "Equal split",
    "inverse_vol": "Calm-weighted",
    "min_var": "Lowest risk",
    "risk_parity": "Equal risk",
    "hrp": "Clustered equal risk",
    "max_sharpe": "Best return per risk",
    "mean_variance": "Return-seeking",
}
EXPLAIN = {
    "equal": "Same dollars in every holding.",
    "inverse_vol": "More money in steadier assets, less in jumpy ones.",
    "min_var": "The mix that swung the least, using how assets move together.",
    "risk_parity": "Each holding contributes the same amount of risk.",
    "hrp": "Groups assets that move alike, then spreads risk across the groups (HRP).",
    "max_sharpe": "Chases the highest forecast return per unit of risk. Uses return forecasts, "
                  "which are noisy.",
    "mean_variance": "Leans into forecast returns with a risk penalty. Uses return forecasts.",
}
RISK_MODEL_NAME = {"sample": "Plain history", "ewma": "Recent days count more",
                   "ledoit_wolf": "Stabilized history (recommended)", "pca": "Factor model"}
STAT_NAME = {
    "CAGR": "Yearly return", "Vol": "Volatility", "Sharpe": "Return per risk",
    "Sortino": "Return per downside risk", "MaxDD": "Worst drop", "Calmar": "Return per worst drop",
    "VaR95": "Bad day", "CVaR95": "Very bad day (avg.)", "Turnover/yr": "Traded per year",
    "Beta": "Market exposure (beta)", "Final value": "Ended with", "Avg. drift": "Avg. drift from target",
    "Alpha": "Alpha vs. SPY", "Active return": "Beat SPY by (yearly)", "Tracking error": "Tracking error",
    "Info ratio": "Info ratio vs. SPY",
}
STAT_HELP = {
    "Yearly return": "Average growth per year, compounded (CAGR).",
    "Volatility": "Typical yearly swing. Lower = smoother ride.",
    "Return per risk": "Sharpe ratio: average yearly return divided by volatility (cash's return taken "
                       "as 0). Higher is better; 1+ is strong over long periods.",
    "Return per downside risk": "Sortino ratio: like Sharpe, but only counts drops as risk.",
    "Worst drop": "Largest fall from a peak to a low (max drawdown).",
    "Return per worst drop": "Calmar ratio: yearly return divided by the worst drop.",
    "Bad day": "1 day in 20 lost at least this much (95% VaR).",
    "Very bad day (avg.)": "Average loss on those worst 1-in-20 days (CVaR).",
    "Traded per year": "How much of the portfolio was bought/sold per year. 1.0 = all of it once.",
    "Market exposure (beta)": "How much it moved with the S&P 500 (SPY). 1.0 = one-for-one; 0.5 = half as much.",
    "Ended with": "Account value at the end, contributions included.",
    "Alpha vs. SPY": "Jensen's alpha: yearly return left over after taking out beta × SPY's return. "
                     "Positive = earned more than its market exposure alone explains.",
    "Beat SPY by (yearly)": "Active return: average yearly return minus SPY's. Negative = lagged SPY.",
    "Tracking error": "How much its returns differ from SPY's each year (volatility of the difference). "
                      "Low = hugs the index; high = a very different ride.",
    "Info ratio vs. SPY": "Information ratio: beat-SPY-by ÷ tracking error. Sharpe ratio, but against the "
                          "index instead of cash. 0.5 is good, 1.0 is rare.",
    "Avg. drift from target": "Average gap between the actual mix and the strategy's target (largest holding "
                              "gap). Never selling means winners can run ahead of target.",
}
SIGNAL_NAME = {"momentum": "Momentum (recent winners)", "reversal": "Short-term reversal",
               "low_vol": "Low volatility", "trend": "Trend (above its average)"}


def name(m: str) -> str:
    return NAME.get(m, m)


def style(fig: go.Figure, *, height: int = 380, pct_y: bool = False, money_y: bool = False) -> go.Figure:
    """Quiet chart chrome: transparent background (the card shows through), faint grid,
    no axis lines, so the data is the only thing with contrast. Text, grid and hover
    colors are left to Streamlit's Plotly theme, which re-colors them in the browser
    when you switch light/dark without a rerun; data colors come from our palette."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=44, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12),
        title=dict(font=dict(family=FONT, size=15), x=0, xanchor="left", y=0.98),
        # legend below the plot so it can never cover data
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_traces(selector=dict(type="bar"), marker_cornerradius=4, marker_line_width=0)
    fig.update_xaxes(showgrid=False, showline=False, ticks="", automargin=True)
    fig.update_yaxes(gridwidth=1, zeroline=False, showline=False, ticks="", nticks=6, automargin=True,
                     tickformat=".0%" if pct_y else ("$,.0f" if money_y else None))
    return fig


def chart(fig: go.Figure, where=st) -> None:
    """Every chart sits in its own bordered card."""
    with where.container(border=True):
        st.plotly_chart(fig, width="stretch", theme="streamlit",
                        config={"displayModeBar": False})     # no floating toolbar over the plot


def tile(where, label, value, **kw) -> None:
    where.metric(label, value, border=True, **kw)


def money(x: float) -> str:
    return f"${x:,.0f}"


# ---------------------------------------------------------------- cached loaders

HOLDINGS_FILE = "holdings.yaml"
WEB = W.active()          # running in the browser from a published snapshot, not on your computer


@st.cache_data(ttl=10, show_spinner=False)
def cached_quotes(symbols: tuple[str, ...]):
    """Latest price + previous close. Short TTL so each live refresh gets fresh data."""
    from portfolio_engine.brokers.manual import yfinance_quotes
    asof = W.snapshot_time() if WEB else pd.Timestamp.now()
    return yfinance_quotes(list(symbols)), asof


def _quote_prices(instruments):
    from portfolio_engine.brokers.manual import yahoo_symbol
    q, _ = cached_quotes(tuple(sorted({yahoo_symbol(i) for i in instruments})))
    return {i.key: q[yahoo_symbol(i)][0] for i in instruments if yahoo_symbol(i) in q}


def read_holdings(path: str = HOLDINGS_FILE, instruments=()):
    """Holdings file priced with live (delayed) quotes. Returns (snapshot, day change $, as-of)."""
    from portfolio_engine.brokers.manual import ManualBroker, yahoo_symbol
    b = ManualBroker(path, price_fn=_quote_prices)
    b.connect(readonly=True)
    try:
        snap = b.snapshot(list(instruments))
    finally:
        b.disconnect()
    q, asof = cached_quotes(tuple(sorted({yahoo_symbol(p.instrument) for p in snap.positions.values()})))
    change = sum(p.quantity * p.instrument.multiplier * (q[s][0] - q[s][1])
                 for p in snap.positions.values()
                 if (s := yahoo_symbol(p.instrument)) in q and p.instrument.symbol not in b._overrides)
    return snap, change, asof


def live_every():
    """Refresh interval in seconds when live prices are on, else None."""
    if WEB:
        return None                                         # the snapshot can't change under an open page
    return st.session_state.get("live_every", 30) if st.session_state.get("live_on", True) else None


def asof_caption(asof) -> None:
    if WEB:
        st.caption(f"Yahoo Finance prices downloaded {asof:%b %d, %Y %H:%M} UTC. Updated each weekday "
                   "after the US market closes.")
        return
    on = live_every()
    st.caption(f"Prices as of {asof:%H:%M:%S}" + (f", refreshing every {on}s" if on else "") +
               ". Yahoo Finance quotes can be delayed about 15 minutes.")

@st.cache_data(show_spinner="Downloading prices…", ttl=3600)
def load_prices(tickers: tuple[str, ...], start: str, synthetic: int) -> pd.DataFrame:
    if synthetic:
        return synthetic_prices(synthetic)
    return download(list(tickers), start=start)


@st.cache_data(show_spinner="Running backtests…")
def cached_research(prices, methods, cov, max_w, lookback, rebalance, cost, alpha, fixed=()):
    fixed_w = {name: pd.Series(dict(items)) for name, items in fixed}
    return V.research_view(prices, list(methods), cov_model=cov, max_weight=max_w, lookback=lookback,
                           rebalance=rebalance, cost_bps=cost, alpha_weights=dict(alpha), fixed=fixed_w)


@st.cache_data(show_spinner="Running never-sell backtests…")
def cached_never_sell(prices, methods, cov, max_w, every, cost, alpha, fixed, start_items, start_value, monthly):
    fixed_w = {name: pd.Series(dict(items)) for name, items in fixed}
    return V.never_sell_view(prices, list(methods), start_weights=pd.Series(dict(start_items)),
                             start_value=start_value, contribution=monthly, cov_model=cov, max_weight=max_w,
                             every=every, cost_bps=cost, alpha_weights=dict(alpha), fixed=fixed_w)


@st.cache_data(show_spinner="Downloading your holdings' history…", ttl=3600)
def holdings_research_prices(symbols: tuple[str, ...], extra: tuple[str, ...], start: str):
    """Prices for the research tab: your holdings (minus ones too new to backtest) + extras."""
    px, missing = V.fetch_holdings_prices(list(symbols) + list(extra), "SPY", start)
    first = px.apply(lambda c: c.first_valid_index())
    cutoff = px.index[0] + pd.Timedelta(days=365 * 2)          # need ~2 years to backtest meaningfully
    too_new = [s for s in first.index if first[s] is None or first[s] > cutoff]
    keep = [s for s in dict.fromkeys(list(symbols) + list(extra)) if s in px.columns and s not in too_new]
    return px[keep].dropna(), sorted(set(too_new + missing) - {"SPY"} | (set(missing) & set(extra)))


@st.cache_data(show_spinner="Scoring signals…")
def cached_signals(prices):
    return V.signal_quality(prices)


@st.cache_data(show_spinner="Simulating…")
def cached_sim(prices, weights_items, years, initial, monthly, paths, engine):
    w = pd.Series(dict(weights_items))
    return V.simulation_bands(prices, w, years=years, initial=initial, monthly=monthly,
                              n_paths=paths, engine=engine)


# ---------------------------------------------------------------- research tab

def tradeoff_chart(stats: pd.DataFrame, lines: list[str]) -> None:
    """Return vs exposure for each strategy: up and to the left is more return for less exposure."""
    st.markdown("##### Exposure vs. return")
    axes = {"Beta": "Market exposure (beta to SPY)", "Vol": "Volatility", "MaxDD": "Worst drop"}
    axes = {k: v for k, v in axes.items() if k in stats.columns}
    x_key = st.radio("Measure exposure as", list(axes), format_func=axes.get, horizontal=True,
                     key="tradeoff_x", label_visibility="collapsed")
    xs = -stats[x_key] if x_key == "MaxDD" else stats[x_key]          # bigger drop = more exposure
    fig = go.Figure()
    for m in lines:
        if m not in stats.index:
            continue
        fig.add_scatter(x=[xs[m]], y=[stats.loc[m, "CAGR"]], mode="markers+text", name=name(m),
                        text=[name(m)], textposition="top center", textfont=dict(size=11),
                        marker=dict(size=14 if m == YOUR_MIX else 11, color=METHOD_COLOR[m],
                                    line=dict(width=2, color=PAGE)),
                        hovertemplate=f"{name(m)}<br>{axes[x_key]}: %{{x:.2f}}<br>"
                                      "Yearly return: %{y:.1%}<extra></extra>", showlegend=False)
    if YOUR_MIX in stats.index:
        fig.add_vline(x=xs[YOUR_MIX], line=dict(color=NEUTRAL, width=1, dash="dot"))
        fig.add_hline(y=stats.loc[YOUR_MIX, "CAGR"], line=dict(color=NEUTRAL, width=1, dash="dot"))
    fig.update_layout(title="Up and to the left = more return for less exposure"
                            + (" (dotted lines: your current mix)" if YOUR_MIX in stats.index else ""))
    style(fig, pct_y=True, height=380)
    fig.update_xaxes(title_text=axes[x_key], showgrid=True,
                     tickformat=".2f" if x_key == "Beta" else ".0%")
    chart(fig)


def research_tab() -> None:
    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 1.2, 1.2])
        has_holdings = Path(HOLDINGS_FILE).exists()
        sources = (["My holdings"] if has_holdings else []) + ["Pick tickers", "Made-up demo data"]
        src = c1.radio("What to test", sources, horizontal=True,
                       help="My holdings uses holdings.yaml. Pick tickers lets you try any symbols. "
                            "Demo data is random and needs no download.")
        mine = src == "My holdings"
        if mine:
            extra = tuple(t.strip().upper() for t in c1.text_input(
                "Also try adding (optional)", "", placeholder="e.g. BND GLD",
                help="Extra tickers to include in the test alongside what you own.").split() if t.strip())
            synthetic = 0
            tickers = ()
        elif src == "Pick tickers":
            tickers = tuple(t.strip().upper() for t in
                            c1.text_input("Tickers, separated by spaces", "SPY TLT GLD").split() if t.strip())
            synthetic = 0
        else:
            synthetic = c1.slider("How many made-up assets", 3, 15, 8)
            tickers = ()
        start = str(c2.date_input("Test from", pd.Timestamp("2012-01-01"),
                                  help="Start of the price history. Earlier = more market conditions "
                                       "tested, but newer holdings may get left out."))
        fixed = ()
        never_sell = c3.toggle("Never sell", value=True,
                               help="On: each strategy starts from your mix and is steered only by buying "
                                    "with monthly contributions, like you invest. Off: each strategy resets "
                                    "to its target every period, which means selling winners.")
        rebalance = c3.selectbox("Add money every" if never_sell else "Rebalance every", ["M", "Q", "W"],
                                 format_func={"M": "Month", "Q": "Quarter", "W": "Week"}.get,
                                 help="How often new money goes in (never sell) or each strategy resets to its "
                                      "target weights (rebalancing).")
        c6, c7 = st.columns([3, 2])
        methods = c6.multiselect("Strategies to compare", list(OPTIMIZERS), default=list(OPTIMIZERS),
                                 format_func=name,
                                 help="Different rules for splitting money between holdings:\n\n" +
                                      "\n".join(f"- **{NAME[m]}:** {EXPLAIN[m]}" for m in OPTIMIZERS))
        max_pct = c7.slider("Most allowed in any one holding", 10, 100, 100, 5, format="%d%%",
                            help="Caps each holding's share so no strategy can go all-in on one asset.")
        max_w = max_pct / 100
        if never_sell:
            n1, n2, _ = st.columns([1, 1, 3])
            start_value = n1.number_input("Starting amount ($)", 0.0, 1e8,
                                          1000.0 if not mine else 0.0, 100.0,
                                          help="Invested on the first day of the test in the starting mix. "
                                               "For My holdings, 0 means use what you hold today.")
            monthly = n2.number_input("Added each time ($)", 0.0, 1e6, 100.0, 25.0,
                                      help="New money per period, sent to whatever is furthest below the "
                                           "strategy's target. This is the only way the mix gets steered.")
        with st.expander("Advanced settings"):
            a1, a2 = st.columns(2)
            cov = a1.selectbox("How risk is measured", list(COV_MODELS),
                               index=list(COV_MODELS).index("ledoit_wolf"), format_func=RISK_MODEL_NAME.get,
                               help="How the strategies estimate which assets move together. "
                                    "'Stabilized' smooths out noise in the history and is a good default.")
            cost_pct = a2.number_input("Trading cost per trade (%)", 0.0, 1.0, 0.05, 0.01, format="%.2f",
                                       help="Charged on every dollar traded at each rebalance (spreads, "
                                            "slippage). Robinhood has no commission, but spreads still cost "
                                            "a little.")
            cost = cost_pct * 100                      # engine works in basis points

    if not methods:
        st.info("Pick at least one strategy to compare.")
        return
    snap = None
    if mine:
        try:
            snap, _, _ = read_holdings()
            prices, skipped = holdings_research_prices(tuple(V.holdings_symbols(snap)), extra, start)
        except (ConfigError, DataError, ImportError) as e:
            st.error(str(e))
            return
        values = {V._price_symbol(p.instrument): p.value for p in snap.positions.values()}
        mix = {s: v for s, v in values.items() if s in prices.columns and v > 0}
        fixed = ((YOUR_MIX, tuple(mix.items())),)
        note = (f"Testing your holdings ({', '.join(mix)}) from {prices.index[0]:%b %Y}, the first date "
                f"they all traded. **{name(YOUR_MIX)}** keeps today's dollar weights fixed.")
        if skipped:
            note += f" Left out (not enough history): {', '.join(skipped)}."
        st.caption(note + " Testing the mix you hold today has hindsight built in: you picked "
                   "these partly because of how they did.")
    elif src == "Pick tickers" and len(tickers) < 2:
        st.info("Enter at least two tickers.")
        return
    else:
        try:
            prices = load_prices(tickers, start, synthetic)
        except (DataError, ImportError) as e:
            st.error(str(e))
            return
    if prices.shape[1] < 2:
        st.info("Need at least two assets with enough history.")
        return
    if len(prices) < 300:
        st.warning("Need at least ~300 trading days of history for a 1-year lookback.")
        return

    alpha = (("momentum", 1.0),)
    if never_sell:
        if mine:
            start_items = fixed[0][1]                         # your dollars by symbol
            sv = start_value or float(sum(v for _, v in start_items))
        else:
            start_items = tuple((c, 1.0) for c in prices.columns)    # equal starting mix
            sv = start_value or 1000.0
        rv = cached_never_sell(prices, tuple(methods), cov, max_w, rebalance, cost, alpha, fixed,
                               start_items, sv, monthly)
        st.caption(f"**Never sell:** every strategy starts with {money(sv)} in "
                   f"{'your current mix' if mine else 'an equal mix'} and adds {money(monthly)} each "
                   f"{ {'M': 'month', 'Q': 'quarter', 'W': 'week'}[rebalance] }, buying whatever is furthest "
                   "below its target. Returns are time-weighted, so contributions don't count as gains.")
    else:
        rv = cached_research(prices, tuple(methods), cov, max_w, 252, rebalance, cost, alpha, fixed)
    lines = [YOUR_MIX] * bool(fixed) + methods

    # --- headline tiles
    best = rv.stats["Sharpe"].idxmax()
    shallow = rv.stats["MaxDD"].idxmax()
    t1, t2, t3, t4 = st.columns(4)
    tile(t1, "Years tested", f"{rv.equity.index[0]:%Y}–{rv.equity.index[-1]:%Y}")
    tile(t2, "Holdings in the test", f"{prices.shape[1]}")
    tile(t3, f"Best Sharpe (return per risk) · {name(best)}", f"{rv.stats.loc[best, 'Sharpe']:.2f}",
         help=STAT_HELP["Return per risk"])
    if "Info ratio" in rv.stats and rv.stats["Info ratio"].notna().any():
        best_ir = rv.stats["Info ratio"].idxmax()
        tile(t4, f"Best info ratio vs. SPY · {name(best_ir)}", f"{rv.stats.loc[best_ir, 'Info ratio']:.2f}",
             help=STAT_HELP["Info ratio vs. SPY"] + f" Smallest worst drop: {name(shallow)} "
                  f"({rv.stats.loc[shallow, 'MaxDD']:.1%}).")
    else:
        tile(t4, f"Smallest worst drop · {name(shallow)}", f"{rv.stats.loc[shallow, 'MaxDD']:.1%}",
             help=STAT_HELP["Worst drop"])

    # --- growth + drawdown
    left, right = st.columns(2)
    fig = go.Figure()
    if never_sell:
        for m in lines:
            fig.add_scatter(x=rv.value.index, y=rv.value[m], name=name(m), mode="lines",
                            line=dict(width=3 if m == YOUR_MIX else 2, color=METHOD_COLOR[m]),
                            hovertemplate=f"{name(m)}: %{{y:$,.0f}}<extra></extra>")
        fig.add_scatter(x=rv.contributed.index, y=rv.contributed, name="Total put in", mode="lines",
                        line=dict(width=2, color=NEUTRAL, dash="dash"),
                        hovertemplate="Put in: %{y:$,.0f}<extra></extra>")
        fig.update_layout(title="Account value, never selling (log scale)", hovermode="x unified")
        chart(style(fig).update_yaxes(type="log", tickformat="$,.0f"), left)
    else:
        for m in lines:
            fig.add_scatter(x=rv.equity.index, y=rv.equity[m], name=name(m), mode="lines",
                            line=dict(width=3 if m == YOUR_MIX else 2, color=METHOD_COLOR[m]),
                            hovertemplate=f"{name(m)}: %{{y:$.2f}}<extra></extra>")
        fig.update_layout(title="What $1 grew to (log scale: equal % moves look equal)", hovermode="x unified")
        chart(style(fig).update_yaxes(type="log", dtick=1, tickformat="$,.0f"), left)   # $1, $10, $100

    fig = go.Figure()
    for m in lines:
        fig.add_scatter(x=rv.drawdown.index, y=rv.drawdown[m], name=name(m), mode="lines",
                        line=dict(width=3 if m == YOUR_MIX else 2, color=METHOD_COLOR[m]),
                        hovertemplate=f"{name(m)}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title="How far below its last high (drawdown)", hovermode="x unified")
    chart(style(fig, pct_y=True), right)

    # --- stats table
    st.markdown("##### How each strategy did")
    table = rv.stats.rename(columns=STAT_NAME, index=name)
    table.index.name = "Strategy"
    pct = [STAT_NAME[c] for c in ("CAGR", "Vol", "MaxDD", "VaR95", "CVaR95", "Avg. drift", "Alpha",
                                  "Active return", "Tracking error")]
    usd = [STAT_NAME["Final value"]]
    st.dataframe(table.style.format({c: "{:.1%}" for c in pct if c in table.columns} |
                                    {c: "${:,.0f}" for c in usd if c in table.columns} |
                                    {c: "{:.2f}" for c in table.columns if c not in pct + usd}),
                 width="stretch",
                 column_config={c: st.column_config.Column(help=STAT_HELP.get(c)) for c in table.columns})
    st.caption("Hover a column name for what it means. Past results in a backtest don't predict future returns.")

    tradeoff_chart(rv.stats, lines)
    if never_sell and rv.drift is not None and not rv.drift.empty:
        fig = go.Figure()
        for m in lines:
            d = rv.drift[m].dropna()
            fig.add_scatter(x=d.index, y=d, name=name(m), mode="lines",
                            line=dict(width=3 if m == YOUR_MIX else 2, color=METHOD_COLOR[m]),
                            hovertemplate=f"{name(m)}: %{{y:.1%}} off target<extra></extra>")
        fig.update_layout(title="How far the actual mix drifted from each target (biggest holding gap)",
                          hovermode="x unified")
        chart(style(fig, pct_y=True, height=300))
        st.caption("Without selling, a holding that outruns the rest stays overweight until new money "
                   "dilutes it. Rising lines mean contributions couldn't keep up.")

    if mine:
        diversify_section(snap)
        sell_timing_section(snap)

    # --- allocation for one method
    st.markdown("##### What a strategy would hold today")
    a1, a2 = st.columns([1, 3])
    pick = a1.selectbox("Strategy", methods, index=methods.index("hrp") if "hrp" in methods else 0,
                        format_func=name, help="Also used for the simulation below.")
    a1.caption(EXPLAIN[pick])
    alloc = V.current_allocation(prices, pick, cov_model=cov, max_weight=max_w, alpha_weights=dict(alpha))
    tile(a1, "Expected yearly swing", f"{alloc.attrs['vol']:.1%}", help=STAT_HELP["Volatility"])

    fig = go.Figure()
    fig.add_bar(x=alloc.index, y=alloc["weight"], name="Share of money", marker_color=SERIES[0],
                hovertemplate="%{x}: %{y:.1%} of capital<extra></extra>")
    fig.add_bar(x=alloc.index, y=alloc["risk_share"], name="Share of risk", marker_color=SERIES[1],
                hovertemplate="%{x}: %{y:.1%} of risk<extra></extra>")
    fig.update_layout(title=f"{name(pick)}: where the money goes vs. where the risk comes from",
                      barmode="group", bargap=0.35, bargroupgap=0.08)
    chart(style(fig, pct_y=True, height=340), a2)

    if mine:
        how_to_get_there(snap, pick, alloc["weight"])

    w = rv.weights[pick]
    fig = go.Figure()
    for i, col in enumerate(w.columns):
        fig.add_scatter(x=w.index, y=w[col], name=col, mode="lines", stackgroup="w",
                        line=dict(width=2, color=PAGE),
                        fillcolor=SERIES[i % len(SERIES)] if i < len(SERIES) else NEUTRAL,
                        hovertemplate=f"{col}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title=f"{name(pick)}: how its mix changed over time", hovermode="x unified")
    chart(style(fig, pct_y=True, height=320))
    if len(w.columns) > len(SERIES):
        st.caption("Assets beyond the eighth share a neutral gray; see the table above for exact weights.")

    # --- simulation
    st.markdown("##### What could happen from here (simulation)")
    st.caption(f"Runs thousands of possible futures for the **{name(pick)}** mix, adding money every month.")
    s1, s2, s3, s4, s5 = st.columns(5)
    years = s1.slider("Years ahead", 5, 40, 20)
    initial = s2.number_input("Starting amount ($)", 0.0, 1e7, 1000.0, 100.0)
    monthly = s3.number_input("Added each month ($)", 0.0, 1e5, 200.0, 25.0)
    engine = s4.selectbox("Simulate using", ["bootstrap", "gbm"],
                          format_func={"bootstrap": "Reshuffled real history",
                                       "gbm": "Smooth bell-curve model"}.get,
                          help="Reshuffled history keeps real crashes and fat tails (bootstrap). "
                               "The bell-curve model is smoother and tends to understate crashes (GBM).")
    paths = s5.select_slider("Number of futures", [500, 1000, 2000, 5000], 2000,
                             help="More futures = steadier percentiles, slower to compute.")
    bands, summ = cached_sim(prices, tuple(alloc["weight"].items()), years, initial, monthly, paths, engine)

    yrs = bands.index / 12
    fig = go.Figure()
    fig.add_scatter(x=yrs, y=bands["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p5"], fill="tonexty", fillcolor=BAND[0], line=dict(width=0),
                    name="9 in 10 futures landed here", hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p75"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p25"], fill="tonexty", fillcolor=BAND[1], line=dict(width=0),
                    name="Middle half of futures", hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p50"], name="Typical (median)", line=dict(width=2, color=MEDIAN),
                    hovertemplate="Year %{x:.1f}<br>Median %{y:$,.0f}<extra></extra>")
    fig.add_scatter(x=yrs, y=bands["contributed"], name="Total contributed",
                    line=dict(width=2, color=NEUTRAL, dash="dash"),
                    hovertemplate="Contributed %{y:$,.0f}<extra></extra>")
    fig.update_layout(title=f"Range of outcomes: {name(pick)}", hovermode="x unified")
    fig.update_xaxes(title_text="Years")
    chart(style(fig, money_y=True, height=380))

    m1, m2, m3, m4 = st.columns(4)
    tile(m1, "You'd put in", money(summ["contributed"]))
    tile(m2, "Typical result", money(summ["p50"]), help="Half the futures ended above this, half below.")
    tile(m3, "Bad case", money(summ["p5"]), help="Only 1 future in 20 ended lower than this.")
    tile(m4, "Chance of ending below what you put in", f"{summ['prob_below_contributed']:.1%}")
    st.caption("Simulations resample the past; they are not forecasts.")

    # --- signal quality
    st.markdown("##### Do stock-picking signals work on these holdings?")
    st.caption("Each signal ranks the holdings every month. This checks whether higher-ranked ones "
               "actually did better the next month.")
    if prices.shape[1] < 5:
        st.info("This needs at least 5 holdings. Ranking 3–4 assets can only come out a handful of ways, "
                "so the result would be noise, not evidence. Add more tickers to see it.")
    else:
        roll, summary = cached_signals(prices)
        fig = go.Figure()
        for i, col in enumerate(roll.columns):
            fig.add_scatter(x=roll.index, y=roll[col], name=SIGNAL_NAME.get(col, col), mode="lines",
                            line=dict(width=2, color=SERIES[i]),
                            hovertemplate=f"{SIGNAL_NAME.get(col, col)}: %{{y:.2f}}<extra></extra>")
        fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
        fig.update_layout(title="Ranking accuracy over time (above 0 = ranked in the right order)",
                          hovermode="x unified")
        chart(style(fig, height=320))
        sig = summary.rename(index=lambda k: SIGNAL_NAME.get(k, k),
                             columns={"mean_ic": "Avg. ranking accuracy (IC)", "ic_ir": "Consistency (IC IR)",
                                      "t_stat": "Confidence (t)", "hit_rate": "Times it worked",
                                      "implied_ir": "Best-case info ratio", "n": "Readings"})
        sig.index.name = "Signal"
        st.dataframe(sig.style.format({"Avg. ranking accuracy (IC)": "{:.3f}", "Consistency (IC IR)": "{:.2f}",
                                       "Confidence (t)": "{:.1f}", "Times it worked": "{:.0%}",
                                       "Best-case info ratio": "{:.2f}", "Readings": "{:.0f}"}),
                     width="stretch", column_config={
                         "Avg. ranking accuracy (IC)": st.column_config.Column(
                             help="Information coefficient (IC): rank correlation between the signal and the "
                                  "next month's returns. 0.05 is already useful; 0 is a coin flip."),
                         "Consistency (IC IR)": st.column_config.Column(
                             help="IC IR: average IC divided by how much it varies from reading to reading. "
                                  "Above 0.5 is steady."),
                         "Confidence (t)": st.column_config.Column(
                             help="t-statistic of the average IC, corrected for overlapping monthly windows. "
                                  "Above 2 means it's unlikely to be luck."),
                         "Times it worked": st.column_config.Column(
                             help="Share of weekly readings where the IC was above 0."),
                         "Best-case info ratio": st.column_config.Column(
                             help="Fundamental law of active management: IR ≈ IC × √(holdings × 12 monthly "
                                  "rebalances). An upper bound: it assumes independent bets, shorting and no "
                                  "costs, so a long-only portfolio gets less."),
                     })
        st.caption("Readings are taken weekly on a 1-month-ahead return. With only a handful of holdings "
                   "these numbers are noisy.")


def how_to_get_there(snap, pick: str, strategy_w: pd.Series) -> None:
    """Turn a strategy's weights into concrete steps from what you hold today."""
    from portfolio_engine.brokers.manual import yahoo_symbol
    from portfolio_engine.contribute import (FREQUENCIES, path_to_target, plan_contribution,
                                             strategy_weights_for)
    st.markdown(f"##### How to get your holdings to {name(pick)}")
    b1, b2, b3 = st.columns([1, 1, 2])
    budget = b1.number_input("Budget per contribution ($)", 1.0, 1e6, 100.0, 25.0, key="reach_budget")
    freq = b2.selectbox("How often", list(FREQUENCIES), index=2, format_func=str.title, key="reach_freq")
    tol = b3.select_slider("Close enough when every holding is within", [1, 2, 3, 5], 2,
                           format_func=lambda x: f"{x} percentage points", key="reach_tol")
    weights = strategy_weights_for(snap, strategy_w.to_dict(), yahoo_symbol)
    path = path_to_target(snap, weights, budget, tolerance=tol / 100)
    nxt = plan_contribution(snap, weights, budget)

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Option A: buy only (no selling, no taxes)**")
        n = path.contributions_needed
        when = (pd.Timestamp.today() + pd.Timedelta(days=365 * n / FREQUENCIES[freq])) if n else None
        st.markdown(
            (f"- **{n} {freq} contributions** of {money(budget)} gets every holding within {tol} points "
             f"of target (about **{when:%b %Y}**, {money(n * budget)} in total)."
             if n else f"- Not within {tol} points even after 600 contributions of {money(budget)}; "
                       "try a bigger budget or Option B.") + "\n" +
            (f"- Hitting the target **exactly** by buying alone takes about "
             f"**{money(path.new_money_exact)}** of new money."
             if np.isfinite(path.new_money_exact) else
             "- It can't be hit exactly by buying alone, because the strategy holds 0% of something "
             "you own; buying only shrinks that holding's share over time.") + "\n"
            "- Each contribution goes to whatever is furthest below target, so overweight holdings "
            "simply stop getting new money until the rest catch up.")
        st.markdown(f"**Your next {money(nxt.invested)} contribution**")
        if nxt.orders.empty:
            st.write("Nothing to buy: everything is at or above target.")
        else:
            st.dataframe(nxt.orders.style.format({"dollars": "${:,.2f}", "shares": "{:.6f}",
                                                  "price": "${:,.2f}"}),
                         hide_index=True, width="stretch")
    with right.container(border=True):
        st.markdown("**Option B: rebalance now (sell and buy, no new money)**")
        if path.rebalance.empty:
            st.write("You're already at this mix.")
        else:
            st.dataframe(path.rebalance.style.format({"dollars": "${:,.2f}", "shares": "{:.6f}",
                                                      "price": "${:,.2f}"}),
                         hide_index=True, width="stretch")
            sells = path.rebalance.query("action == 'Sell'")["dollars"].sum()
            st.caption(f"Sell about {money(sells)}, then buy with the proceeds; place the sells first. "
                       "Selling a holding that's up is a taxable gain unless it's in a retirement "
                       "account. The holdings file doesn't know your cost basis, so check the tax "
                       "impact in Robinhood before selling.")
    g = path.gap
    fig = go.Figure()
    fig.add_bar(x=g["symbol"], y=g["now"], name="You now", marker_color=SERIES[0],
                hovertemplate="%{x} now: %{y:.1%}<extra></extra>")
    fig.add_bar(x=g["symbol"], y=g["target"], name=name(pick), marker_color=SERIES[1],
                hovertemplate=f"%{{x}} in {name(pick)}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title=f"Your mix vs. {name(pick)}", barmode="group", bargap=0.35, bargroupgap=0.08)
    chart(style(fig, pct_y=True, height=300))
    st.caption("Steps computed at today's prices; real prices move between contributions. Holdings "
               "with too little history for the strategy keep their current share. This shows how to "
               "reach a mix you choose. It's not a recommendation to choose it.")


@st.cache_data(show_spinner="Testing diversifiers…", ttl=3600)
def cached_diversify(holdings_items, cash, amount, start, lookback=756):
    from portfolio_engine.models import Instrument, Position, Snapshot
    pos = {}
    for sym, qty, price in holdings_items:
        inst = Instrument(sym)
        pos[inst.key] = Position(inst, qty, price)
    snap = Snapshot(cash=cash, positions=pos)
    prices, _ = V.fetch_holdings_prices([s for s, *_ in holdings_items] + list(V.DIVERSIFIERS), "SPY", start)
    hr = V.holdings_risk(snap, prices, include_cash=False, lookback=lookback)   # invested mixes; cash is the money moved
    return hr, V.diversification_view(hr, prices, amount, lookback=lookback)


def diversify_section(snap) -> None:
    st.markdown("##### Reduce exposure without giving up too much return")
    st.caption("Tests what adding new money to one fund would have done to your market exposure, "
               "return and volatility, using only buying. It's analysis of past data, not a "
               "recommendation, and I'm not a licensed advisor.")
    d1, d2, d3 = st.columns([1, 1, 2])
    amount = d1.number_input("Dollars to add (defaults to your cash on file)", 0.0, 1e7,
                             float(round(snap.cash, 2)) or 500.0, 50.0)
    years = d2.selectbox("Measure over", [3, 5, 10], index=0, format_func=lambda y: f"{y} years",
                         key="div_years", help="Longer windows include more rate and market cycles; "
                                               "funds or holdings with less history are left out.")
    if amount <= 0:
        return
    items = tuple(sorted((V._price_symbol(p.instrument), p.quantity, p.price)
                         for p in snap.positions.values() if p.instrument.asset_type.value == "STK"))
    start = f"{pd.Timestamp.today().year - years - 1}-01-01"
    try:
        hr, dv = cached_diversify(items, snap.cash, amount, start, 252 * years)
    except (DataError, ValueError) as e:
        st.error(str(e))
        return
    c = dv.candidates
    if c.empty:
        st.info("No candidate had enough history to test.")
        return
    sort_opts = c.attrs["sort options"]
    by = d3.selectbox("Rank funds by", list(sort_opts), index=1, format_func=sort_opts.get, key="div_sort")
    asc = by not in ("return change", "sharpe change")
    c = c.sort_values(by, ascending=asc, na_position="last").reset_index(drop=True)

    cur, t = dv.current, hr.table.set_index("symbol")
    top = cur["top_risk"]
    cheap = c.dropna(subset=["return cost per 0.1 beta"]).sort_values("return cost per 0.1 beta").head(3)
    most = c.sort_values("beta change").head(3)
    with st.container(border=True):
        st.markdown(
            f"- Your invested holdings: beta **{cur['beta']:.2f}**, yearly return **{cur['return']:.1%}**, "
            f"volatility **{cur['vol']:.1%}**, Sharpe **{cur['sharpe']:.2f}** over the last {years} years. **{top}** is "
            f"{t.loc[top, 'weight']:.0%} of the dollars but {cur['top_risk_share']:.0%} of the risk.\n"
            f"- **Least return given up per exposure removed:** "
            + ", ".join(f"{r.symbol} ({r['return cost per 0.1 beta']:.1%} a year per 0.10 of beta)"
                        for _, r in cheap.iterrows()) + ".\n"
            f"- **Most exposure removed:** "
            + ", ".join(f"{r.symbol} (beta {r['beta change']:+.2f}, return {r['return change']:+.1%})"
                        for _, r in most.iterrows()) + ".\n"
            f"- Each fund is tested by adding {money(amount)} of new money, no selling.")

    left, right = st.columns([3, 2])
    fig = go.Figure()
    fig.add_scatter(x=c["beta change"], y=c["return change"], mode="markers+text", text=c["symbol"],
                    textposition="top center", textfont=dict(size=11),
                    marker=dict(size=11, color=SERIES[0], line=dict(width=2, color=PAGE)),
                    customdata=c[["what it is", "beta after", "return after", "fund's own return"]].values,
                    hovertemplate="%{text} · %{customdata[0]}<br>beta %{x:+.3f} → %{customdata[1]:.2f}<br>"
                                  "yearly return %{y:+.2%} → %{customdata[2]:.1%}<br>"
                                  "fund on its own: %{customdata[3]:.1%} a year<extra></extra>",
                    showlegend=False)
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
    fig.update_layout(title=f"Adding {money(amount)}: change in market exposure vs. change in yearly return "
                            "(left = less exposure, higher = more return)")
    style(fig, pct_y=True, height=420)
    fig.update_xaxes(title_text="Change in beta to SPY", tickformat="+.2f", showgrid=True)
    fig.update_yaxes(tickformat="+.1%")
    chart(fig, left)

    c_plot = c.sort_values("vol change", ascending=False)       # biggest drop at the top
    fig = go.Figure()
    fig.add_bar(y=c_plot["symbol"], x=-c_plot["vol change"], orientation="h", marker_color=SERIES[0],
                text=[f"{-v:.1%}".replace("%", " pts") for v in c_plot["vol change"]], textposition="outside",
                cliponaxis=False, hovertemplate="%{y}: volatility −%{x:.1%}<extra></extra>", showlegend=False)
    fig.update_layout(title=f"Volatility drop (now {cur['vol']:.1%})", bargap=0.3)
    style(fig, height=420)
    fig.update_xaxes(showgrid=False, showticklabels=False,
                     range=[0, max(1e-4, float(-c_plot["vol change"].min())) * 1.25])
    fig.update_yaxes(showgrid=False, tickformat=None, nticks=len(c_plot) + 1, type="category")
    chart(fig, right)

    cols = ["symbol", "what it is", "fund's own return", "return change", "beta change",
            "return cost per 0.1 beta", "vol change", "sharpe after", "sharpe change", "corr to your mix",
            "max drawdown after", f"{top} risk share after", "effective bets after"]
    fmt = {"fund's own return": "{:.1%}", "return change": "{:+.2%}", "beta change": "{:+.3f}",
           "return cost per 0.1 beta": "{:.2%}", "vol change": "{:+.1%}", "corr to your mix": "{:.2f}",
           "max drawdown after": "{:.1%}", f"{top} risk share after": "{:.0%}", "effective bets after": "{:.1f}",
           "sharpe after": "{:.2f}", "sharpe change": "{:+.2f}"}
    st.dataframe(c[cols].style.format(fmt, na_rep="—"), hide_index=True, width="stretch",
                 column_config={
                     "return cost per 0.1 beta": st.column_config.Column(
                         help="Yearly return given up for each 0.10 of beta removed. Lower is better; "
                              "negative means it added return while cutting exposure. Blank = it didn't "
                              "reduce exposure."),
                     "fund's own return": st.column_config.Column(
                         help="The fund's yearly return over the same window, interest and dividends included."),
                     "sharpe after": st.column_config.Column(
                         help="Sharpe ratio (return per unit of volatility) of your mix with this fund added."),
                 })
    st.caption(f"All measured over the same {years}-year window with interest and dividends included. "
               "A fund's past return in one window says little about the next one.")


# ---------------------------------------------------------------- sell timing

@st.cache_data(show_spinner="Checking sell timing…", ttl=3600)
def cached_sell_timing(symbols: tuple[str, ...], years: int, rules: tuple, cash_yield: float, cost_bps: float):
    from portfolio_engine.research.timing import Rule
    start = f"{pd.Timestamp.today().year - years - 2}-01-01"        # extra year warms up the averages
    prices, missing = V.fetch_holdings_prices(list(symbols), "SPY", start)
    v = V.sell_timing_view(prices, list(symbols), years=years, rules=[Rule(*r) for r in rules],
                           cash_yield=cash_yield, cost_bps=cost_bps)
    v.excluded = sorted(set(v.excluded) | (set(missing) & set(symbols)))
    return v


def _out_spans(pos: pd.Series) -> list[tuple]:
    """(first, last) dates of each stretch spent in cash."""
    out = pos.eq(0)
    grp = (out != out.shift()).cumsum()
    return [(g.index[0], g.index[-1]) for _, g in pos[out].groupby(grp[out])]


def sell_timing_section(snap) -> None:
    from portfolio_engine.research import timing as T
    st.markdown("##### If you didn't hold everything: when would selling have paid?")
    st.caption("Two different questions. **Hindsight** finds the best day to have sold, which you can "
               "only know afterwards. **Sell rules** are rules you could have followed at the time, "
               "using only prices up to each day. Taxes on gains aren't included, which makes selling look "
               "better than it was. It's analysis of past data, not a recommendation, and I'm not a "
               "licensed advisor.")
    c1, c2, c3, c4, c5 = st.columns(5)
    years = c1.selectbox("Look back", [1, 3, 5, 10], index=2, format_func=lambda y: f"{y} years", key="timing_years")
    ma = c2.selectbox("Average for the trend rule", [50, 100, 200], index=2,
                      format_func=lambda n: f"{n} days", key="st_ma",
                      help="Sell when the price closes below its average over this many days; buy back "
                           "when it closes above.")
    stop = c3.slider("Sell after a drop from the high of", 10, 40, 20, 5, format="%d%%", key="st_stop",
                     help="Trailing stop: sell once the price falls this far from its highest close since "
                          "buying. Buy back after a 10% bounce off the lowest close since selling.")
    cash_pct = c4.number_input("Interest on cash while out (%/yr)", 0.0, 10.0, 0.0, 0.5, key="timing_cash",
                               help="What the money earns while a rule has it out of the market.")
    cost_pct = c5.number_input("Cost per sale or buy (%)", 0.0, 1.0, 0.05, 0.01, format="%.2f", key="st_cost",
                               help="Spread and slippage charged on each switch in or out.")
    syms = tuple(sorted({V._price_symbol(p.instrument) for p in snap.positions.values()
                         if p.instrument.asset_type.value == "STK"}))
    rules = (("ma", ma), ("trail", 200, stop / 100, 0.10))
    try:
        v = cached_sell_timing(syms, years, rules, cash_pct / 100, cost_pct * 100)
    except (DataError, ValueError) as e:
        st.error(str(e))
        return
    rule_objs = [T.Rule(*r) for r in rules]
    h = v.hindsight.copy()
    for col in ("held", "sold at peak", "now vs peak", "left on table", "best round trip"):
        h[col] = h[col].astype(float)
    tab = v.rules
    piv = tab.pivot(index="symbol", columns="strategy", values="return")
    best_rule = piv.idxmax(axis=1)
    beat = [(s, b) for s, b in best_rule.items() if b != "Never sell"
            and piv.loc[s, b] > piv.loc[s, "Never sell"] + 1e-9]
    worst = h.sort_values("now vs peak").iloc[0]

    with st.container(border=True):
        lines = [
            f"- From {v.start:%b %d, %Y} to {v.end:%b %d, %Y}. **{worst.symbol}** is furthest below its "
            f"high: {worst['now vs peak']:.1%} since {worst['peak date']:%b %d, %Y}. Selling that day would "
            f"have kept {worst['left on table']:.0%} more than holding to today.",
            f"- **Holding was within 5% of its best sell price** for "
            + (", ".join(h.loc[h["now vs peak"] >= -0.05, "symbol"]) or "none of your holdings") + ".",
            f"- **A sell rule beat never selling** for "
            + (", ".join(f"{s} ({b.lower()}, {piv.loc[s, b] - piv.loc[s, 'Never sell']:+.0%})" for s, b in beat)
               if beat else "none of your holdings")
            + f" out of {len(piv)}.",
        ]
        if v.excluded:
            lines.append(f"- Left out (no prices or under {years} year{'s' * (years > 1)} of history): {', '.join(v.excluded)}.")
        st.markdown("\n".join(lines))

    st.markdown("**Hindsight: the best day to have sold**")
    st.dataframe(
        h[["symbol", "held", "peak date", "sold at peak", "now vs peak", "best buy", "best sell",
           "best round trip"]].rename(columns={"held": "held to today", "sold at peak": "if sold at peak",
                                               "best round trip": "best buy→sell"})
        .style.format({"held to today": "{:+.1%}", "if sold at peak": "{:+.1%}", "now vs peak": "{:.1%}",
                       "best buy→sell": "{:+.0%}", "peak date": "{:%Y-%m-%d}", "best buy": "{:%Y-%m-%d}",
                       "best sell": "{:%Y-%m-%d}"}),
        hide_index=True, width="stretch", column_config={
            "now vs peak": st.column_config.Column(help="How far today's price is below the window's high."),
            "best buy→sell": st.column_config.Column(
                help="The single best buy-then-sell in the window: the most timing could ever have earned."),
        })

    left, right = st.columns([3, 2])
    pick = left.selectbox("Show a holding", list(h.symbol), index=list(h.symbol).index(worst.symbol),
                          key="st_pick")
    rule_pick = left.radio("Shade the days this rule was out of the market", [r.label for r in rule_objs],
                           horizontal=True, key="st_rule")
    s = v.prices[pick].dropna()
    win = s.loc[v.start:]
    row = h.set_index("symbol").loc[pick]
    pos = T.rule_in_market(s, next(r for r in rule_objs if r.label == rule_pick), v.start)
    fig = go.Figure()
    for a, b in _out_spans(pos):
        fig.add_vrect(x0=a, x1=b, fillcolor=BAND[0], line_width=0, layer="below")
    fig.add_scatter(x=win.index, y=win, mode="lines", line=dict(width=2, color=SERIES[0]), name=pick,
                    hovertemplate="%{x|%b %d, %Y}: %{y:$,.2f}<extra></extra>")
    for label, d, color in (("Best buy", row["best buy"], SERIES[2]), ("Best sell", row["best sell"], SERIES[1]),
                            ("High", row["peak date"], SERIES[1])):
        if label == "High" and d == row["best sell"]:
            continue
        fig.add_scatter(x=[d], y=[win.loc[d]], mode="markers+text", text=[label], textposition="top center",
                        marker=dict(size=11, color=color, line=dict(width=2, color=PAGE)), showlegend=False,
                        hovertemplate=f"{label}: %{{x|%b %d, %Y}} · %{{y:$,.2f}}<extra></extra>")
    fig.update_layout(title=f"{pick} price · shaded = {rule_pick.lower()} rule in cash", showlegend=False)
    chart(style(fig, height=400).update_yaxes(tickformat="$,.0f"), left)

    vs = tab[tab.strategy != "Never sell"]
    fig = go.Figure()
    for i, r in enumerate(rule_objs):
        d = vs[vs.strategy == r.label]
        fig.add_bar(y=d["symbol"], x=d["vs never sell"], orientation="h", name=r.label,
                    marker_color=SERIES[i + 1],
                    hovertemplate=f"{r.label} · %{{y}}: %{{x:+.1%}} vs. never selling<extra></extra>")
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    fig.update_layout(title="Sell rules vs. never selling (right = rule did better)", barmode="group",
                      bargap=0.3, legend=dict(orientation="h", y=-0.15))
    style(fig, height=400 + 20 * max(0, len(piv) - 6))
    fig.update_xaxes(tickformat="+.0%")
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    chart(fig, right)

    with st.expander("Every rule, every holding"):
        st.dataframe(tab.rename(columns={"return": "total return", "yearly": "yearly return"}).style.format(
            {"total return": "{:+.1%}", "yearly return": "{:+.1%}", "worst drop": "{:.1%}",
             "vs never sell": "{:+.1%}", "time invested": "{:.0%}"}),
            hide_index=True, width="stretch", column_config={
                "trades": st.column_config.Column(help="Switches in or out of the market."),
                "time invested": st.column_config.Column(help="Share of days the rule held the position."),
            })
    st.caption("Rules decide at each close and trade the next day. Every holding starts the window invested. "
               "One window and a handful of holdings is a small sample: a rule that worked here can fail next time.")


# ---------------------------------------------------------------- account tab

DEMO_CFG = {
    "targets": [{"symbol": "A00", "weight": 0.35}, {"symbol": "A01", "weight": 0.25},
                {"symbol": "A02", "weight": 0.20}, {"symbol": "A03", "weight": 0.10}],
    "cash_buffer_usd": 25, "fractional": True,
    "guardrails": {"max_order_usd": 1000, "max_run_usd": 2500, "require_market_open": False},
}


def demo_snapshot(cfg):
    from portfolio_engine.brokers.simulated import SimulatedBroker
    from portfolio_engine.models import Position
    px = synthetic_prices(5).iloc[-1]
    inst = {t.instrument.symbol: t.instrument for t in cfg.targets}
    held = [Position(inst["A00"], 12, px["A00"]), Position(inst["A01"], 3, px["A01"]),
            Position(inst["A02"], 9, px["A02"])]
    from portfolio_engine.models import Instrument
    extra = Instrument("ZZZ")
    held.append(Position(extra, 2, 41.0))
    b = SimulatedBroker(cash=850.0, positions=held,
                        prices={i.key: float(px[s]) for s, i in inst.items()})
    return b.snapshot([t.instrument for t in cfg.targets])


def manual_snapshot(cfg):
    snap, _, asof = read_holdings(cfg.broker.holdings_file, [t.instrument for t in cfg.targets])
    return snap, asof


def live_snapshot(cfg):
    from portfolio_engine.brokers.ibkr import IBKRBroker
    asyncio.set_event_loop(asyncio.new_event_loop())        # ib_async needs a loop in Streamlit's thread
    b = cfg.broker
    broker = IBKRBroker(b.host, b.port, b.client_id + 100, b.account)   # separate client id from `pe`
    broker.connect(readonly=True)
    try:
        return broker.snapshot([t.instrument for t in cfg.targets])
    finally:
        broker.disconnect()


def account_tab() -> None:
    if WEB:            # targets and the broker connection live on your own computer
        st.caption("Drift against your targets and a read-only broker connection need the local version "
                   f"([how to install]({W.SOURCE_URL})). This is what it looks like:")
        _account_body("Demo")
        return
    mode = st.radio("Source", ["Manual (holdings file)", "Demo (simulated account)",
                               "Live IBKR (read-only)"], horizontal=True)
    # Only the holdings-file view auto-refreshes; the IBKR view connects on a button press.
    every = live_every() if mode.startswith("Manual") else None
    st.fragment(run_every=every)(_account_body)(mode)


def _account_body(mode: str) -> None:
    c2 = st.container()
    manual = mode.startswith("Manual")
    if mode.startswith("Demo"):
        cfg = parse_config(DEMO_CFG)
        snap = demo_snapshot(cfg)
        c2.info("Demo data: a made-up account so you can see the layout. Nothing here is real.")
    elif manual:
        try:
            cfg = load_config(Path("config.yaml"))
            snap, asof = manual_snapshot(cfg)
        except ConfigError as e:
            st.error(str(e))
            return
        except Exception as e:     # price download failed, etc.
            st.error(f"Could not price the holdings file: {e}")
            return
        c2.info(f"From `{cfg.broker.holdings_file}` on this computer. For brokerages with no API, "
                "such as Robinhood.")
        with c2:
            asof_caption(asof)
    else:
        try:
            cfg = load_config(Path("config.yaml"))
        except ConfigError as e:
            st.error(str(e))
            return
        if not c2.button("Connect read-only to IB Gateway"):
            c2.caption(f"Will connect to {cfg.broker.host}:{cfg.broker.port}. Turn on Gateway's "
                       "Read-Only API setting first. Nothing is cached or saved.")
            return
        try:
            snap = live_snapshot(cfg)
        except Exception as e:     # connection refused, unknown symbol, etc.
            st.error(f"Could not read the account: {e}")
            if isinstance(e, (ConnectionRefusedError, OSError)):
                st.caption(f"Is IB Gateway running and logged in, with the API enabled on port "
                           f"{cfg.broker.port}? See the README's Execution section.")
            return

    av = V.account_view(cfg, snap)

    if av.halted:
        st.error("Kill switch is ON. `pe run` and `pe order` will refuse to trade. Run `pe resume` to clear.")
    k1, k2, k3, k4 = st.columns(4)
    tile(k1, "Spendable cash", money(av.cash))
    tile(k2, "Investable after buffer", money(av.investable))
    tile(k3, "Targeted holdings", money(av.drift["value $"].sum()))
    tile(k4, "Kill switch", "ON" if av.halted else "Off")

    left, right = st.columns([3, 2])
    d = av.drift
    fig = go.Figure()
    fig.add_bar(x=d["symbol"], y=d["target %"] / 100, name="Target", marker_color=SERIES[0],
                hovertemplate="%{x} target: %{y:.1%}<extra></extra>")
    fig.add_bar(x=d["symbol"], y=d["current %"] / 100, name="Current", marker_color=SERIES[1],
                hovertemplate="%{x} now: %{y:.1%}<extra></extra>")
    fig.update_layout(title="Current vs. target (share of targeted holdings + investable cash)",
                      barmode="group", bargap=0.35, bargroupgap=0.08)
    chart(style(fig, pct_y=True, height=340), left)
    right.markdown("##### Drift")
    right.dataframe(d.style.format({"target %": "{:.1f}%", "current %": "{:.1f}%", "value $": "${:,.2f}",
                                    "target $": "${:,.2f}", "gap $": "${:,.2f}"}),
                    hide_index=True, width="stretch")

    st.markdown("##### Next `pe plan` (preview only)")
    if av.next_orders.empty:
        st.write("Nothing to buy: no idle cash, or nothing below target.")
    else:
        st.dataframe(av.next_orders.style.format({"quantity": "{:.4f}", "est price": "${:,.2f}",
                                                  "est $": "${:,.2f}"}),
                     hide_index=True, width="stretch")
        if av.guardrail_msg:
            st.warning("⚠ " + av.guardrail_msg)
        else:
            st.success("✓ Guardrails would pass.")
        if manual:
            st.caption("Run `pe run --broker manual` for the list to enter in your app. "
                       "Type DONE after placing them to update the holdings file.")
        else:
            st.caption("To actually place these, run `pe run` in the terminal and type CONFIRM.")

    if not av.untargeted.empty:
        st.markdown("##### Held but not in your targets (left untouched)")
        st.dataframe(av.untargeted.style.format({"value $": "${:,.2f}"}), hide_index=True,
                     width="stretch")

    st.markdown("##### Trade history (logs/ledger.jsonl)")
    runs, fills = V.ledger_view()
    if runs.empty:
        st.write("No runs recorded yet.")
    else:
        st.dataframe(runs.iloc[::-1], hide_index=True, width="stretch")
        if not fills.empty:
            st.dataframe(fills.iloc[::-1], hide_index=True, width="stretch")


# ---------------------------------------------------------------- layout

@st.cache_data(show_spinner="Downloading price history…", ttl=3600)
def cached_holdings_prices(symbols: tuple[str, ...], benchmark: str, start: str):
    return V.fetch_holdings_prices(list(symbols), benchmark, start)


def risk_tab() -> None:
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1.2], vertical_alignment="bottom")
    if WEB:
        hf = HOLDINGS_FILE
        c1.caption("Uses the holdings at the top of the page.")
    else:
        hf = c1.text_input("Holdings file", HOLDINGS_FILE,
                           help="Same file as manual mode. Enter cash and quantities from your app.")
    bench = c2.text_input("Benchmark", "SPY").strip().upper() or "SPY"
    years = c3.selectbox("Measure over", [1, 2, 3, 5], index=2, format_func=lambda y: f"{y} years")
    with_cash = c4.toggle("Count cash", value=True,
                          help="On: cash is a holding with zero risk, so the numbers describe your whole "
                               "account. Off: only what's invested.")
    st.fragment(run_every=live_every())(_risk_body)(hf, bench, years, with_cash)


def _risk_body(hf: str, bench: str, years: int, with_cash: bool = True) -> None:
    try:
        snap, change, asof = read_holdings(hf)
    except ConfigError as e:
        st.info(str(e))
        return
    except Exception as e:
        st.error(f"Could not price the holdings file: {e}")
        return

    start = f"{pd.Timestamp.today().year - years - 1}-01-01"
    try:
        prices, _ = cached_holdings_prices(tuple(V.holdings_symbols(snap)), bench, start)
        hr = V.holdings_risk(snap, prices, benchmark=bench, lookback=252 * years, include_cash=with_cash)
    except (DataError, ImportError, ValueError) as e:
        st.error(str(e))
        return
    s = hr.stats
    scope = (f"your holdings plus {money(hr.cash)} cash" if s["cash included"] else "invested holdings only")
    st.caption(f"Covers {scope}, with today's weights held fixed, measured on daily returns from "
               f"{s['start']:%b %Y} to {s['end']:%b %Y}. Past behaviour, not a forecast.")
    asof_caption(asof)

    t0, t1, t2, t3, t4, t5 = st.columns(6)
    tile(t0, "Total value", money(hr.total_value))
    prev = hr.total_value - change
    tile(t1, "Today", f"{'+' if change >= 0 else '−'}{money(abs(change))}",
         delta=f"{change / prev:+.2%}" if prev else None)
    tile(t2, "Annual volatility", f"{s['annual vol']:.1%}",
         help=f"{bench}: {s['benchmark vol']:.1%}. Invested holdings alone: {s['invested vol']:.1%}.")
    tile(t3, f"Beta to {bench}", f"{s['beta']:.2f}",
              help=f"If {bench} moves 1%, this has tended to move about {s['beta']:.2f}%. "
                   f"Invested holdings alone: {s['invested beta']:.2f}.")
    tile(t4, f"Bad day ({s['level']:.0%} VaR)", money(s["var_1d"] * hr.measured_value),
              help=f"1 day in 20 lost at least {s['var_1d']:.2%}. Average loss on those days "
                   f"(CVaR): {s['cvar_1d']:.2%}, about {money(s['cvar_1d'] * hr.measured_value)}.")
    tile(t5, "Max drawdown", f"{s['max drawdown']:.1%}", help=f"{bench}: {s['benchmark max drawdown']:.1%}")

    r0, r1, r2, r3, r4, r5 = st.columns(6)
    tile(r0, "Yearly return", f"{s['annual return']:.1%}", help=f"{bench}: {s['benchmark return']:.1%} (CAGR).")
    tile(r1, "Sharpe ratio", f"{s['sharpe']:.2f}",
         help=f"Return per unit of volatility (cash's return taken as 0). {bench}: {s['benchmark sharpe']:.2f}.")
    tile(r2, "Sortino ratio", f"{s['sortino']:.2f}", help="Like Sharpe, but only down days count as risk.")
    tile(r3, "Alpha", f"{s['alpha']:+.1%}",
         help=f"Yearly return beyond what beta × {bench} explains (Jensen's alpha). Noisy over a few years.")
    tile(r4, "Tracking error", f"{s['tracking error']:.1%}",
         help=f"How much your yearly returns differ from {bench}'s. Active return: {s['active return']:+.1%} a year.")
    tile(r5, "Info ratio", f"{s['info ratio']:.2f}",
         help=f"Information ratio vs. {bench}: active return ÷ tracking error: how much you beat (or lagged) {bench} per unit of "
              f"difference from it. 0.5 is good, 1.0 is rare; negative = lagged.")

    t = hr.table
    left, right = st.columns(2)
    fig = go.Figure()
    fig.add_bar(x=t["symbol"], y=t["weight"], name="Share of dollars", marker_color=SERIES[0],
                hovertemplate="%{x}: %{y:.1%} of dollars<extra></extra>")
    fig.add_bar(x=t["symbol"], y=t["risk share"], name="Share of risk", marker_color=SERIES[1],
                hovertemplate="%{x}: %{y:.1%} of risk<extra></extra>")
    fig.update_layout(title="Where the money is vs. where the risk is", barmode="group",
                      bargap=0.35, bargroupgap=0.08)
    chart(style(fig, pct_y=True, height=360), left)

    g = hr.growth
    fig = go.Figure()
    fig.add_scatter(x=g.index, y=g[bench], name=bench, mode="lines", line=dict(width=2, color=NEUTRAL),
                    hovertemplate=f"{bench}: %{{y:$.2f}}<extra></extra>")
    fig.add_scatter(x=g.index, y=g["Your holdings"], name="Your holdings", mode="lines",
                    line=dict(width=2, color=SERIES[0]),
                    hovertemplate="Your holdings: %{y:$.2f}<extra></extra>")
    fig.update_layout(title=f"Growth of $1: today's mix vs. {bench}", hovermode="x unified")
    chart(style(fig, height=360).update_yaxes(tickprefix="$"), right)

    left, right = st.columns([2, 3])
    c = hr.corr
    z = c.values.copy()
    np.fill_diagonal(z, np.nan)            # a holding vs itself is always 1; blank it so it doesn't shout
    fig = go.Figure(go.Heatmap(z=z, x=c.columns, y=c.index, zmin=-1, zmax=1, colorscale=DIVERGING,
                               xgap=3, ygap=3, text=[[f"{v:.2f}" if v == v else "" for v in row] for row in z],
                               texttemplate="%{text}",
                               hoverongaps=False,
                               textfont=dict(size=12), colorbar=dict(thickness=10, len=0.8),
                               hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Correlation of daily returns")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    chart(style(fig, height=360), left)

    right.markdown("##### Per holding")
    right.dataframe(t.style.format({"value $": "${:,.2f}", "weight": "{:.1%}", "annual vol": "{:.1%}",
                                    f"beta to {bench}": "{:.2f}", f"corr to {bench}": "{:.2f}",
                                    "risk share": "{:.1%}"}, na_rep="—"),
                    hide_index=True, width="stretch")
    right.caption(f"{s['systematic share']:.0%} of the variance comes from moving with {bench}; the rest "
                  f"is specific to these companies. " +
                  (f"Cash is {1 - s['invested share']:.0%} of what's measured: it has no volatility, so it "
                   f"lowers volatility from {s['invested vol']:.1%} (invested only) to {s['annual vol']:.1%}."
                   if s["cash included"] else
                   f"Counting your {money(hr.cash)} cash would bring volatility to {s['vol with cash']:.1%} "
                   f"and beta to {s['beta with cash']:.2f}."))

    if not hr.excluded.empty:
        st.markdown("##### Not in the risk numbers")
        st.dataframe(hr.excluded.style.format({"value $": "${:,.2f}"}), hide_index=True,
                     width="stretch")
        st.caption("These count toward total value but have too little price history to measure (about 6 months is needed). "
                   "The risk figures above cover only the measured holdings.")

    with st.expander("What these mean"):
        st.markdown(
            f"- **Volatility:** typical yearly swing (one standard deviation of annual returns).\n"
            f"- **Beta:** market exposure. 1.0 moves like {bench}; above 1 amplifies it.\n"
            f"- **Sharpe / Sortino:** yearly return per unit of volatility (Sortino counts only down days).\n"
            f"- **Alpha, tracking error, info ratio:** how you did *relative to* {bench}. Info ratio is "
            f"the Sharpe ratio of the gap between you and {bench}.\n"
            f"- **Share of risk:** each holding's contribution to total variance. It's weight × how "
            f"much the holding moves with the whole portfolio, so a volatile stock can be most of "
            f"the risk without being most of the money.\n"
            f"- **VaR / CVaR:** from the actual daily returns in the window, not a normal-distribution "
            f"assumption.\n"
            f"- **Correlation:** red cells move together (little diversification); blue cells offset.")


def exposure_tab() -> None:
    from portfolio_engine.research import factors as F
    c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="bottom")
    years = c1.selectbox("Measure over", [1, 2, 3, 5], index=2, format_func=lambda y: f"{y} years",
                         key="exp_years")
    with_cash = c2.toggle("Count cash", value=True, key="exp_cash",
                          help="On: cash dilutes every exposure (whole account). Off: invested holdings only.")
    try:
        snap, _, asof = read_holdings()
    except ConfigError as e:
        st.info(str(e))
        return
    start = f"{pd.Timestamp.today().year - years - 1}-01-01"
    try:
        prices, _ = cached_holdings_prices(tuple(V.exposure_tickers(snap)), "SPY", start)
        ev = V.exposure_view(snap, prices, lookback=252 * years, include_cash=with_cash)
    except (DataError, ValueError) as e:
        st.error(str(e))
        return
    fe, L = ev.factors, ev.factors.loadings
    st.caption(f"How your holdings' daily returns moved with broad market forces, {ev.start:%b %Y} to "
               f"{ev.end:%b %Y}, with today's weights held fixed"
               + (f" and {money(snap.cash)} cash counted" if ev.invested_share < 1 else "") + ". "
               + (f"Left out (too little history): {', '.join(ev.excluded)}. " if ev.excluded else "")
               + "Past behaviour, not a forecast.")

    heavy = L[L["heavy"]]
    t1, t2, t3 = st.columns(3)
    mkt = L.set_index("factor").loc["Market"]
    tile(t1, "Market exposure", f"{mkt['loading']:.2f}×",
         help="Moves this many times the S&P 500 (SPY). Same as beta.")
    tile(t2, "Explained by these factors", f"{fe.r2:.0%}",
         help="Share of your day-to-day ups and downs these factors account for. The rest is "
              "specific to your companies.")
    top_sector = ev.sectors.index[0]
    tile(t3, "Behaves most like", f"{F.SECTORS[top_sector]} {ev.sectors.iloc[0]:.0%}",
         help="From the sector look-alike below.")

    with st.container(border=True):
        st.markdown("**Heavy exposures**" if not heavy.empty else "**No heavy exposures beyond the market**")
        lines = []
        for _, r in heavy.iterrows():
            lines.append(f"- **{r['factor']}** ({r['loading']:+.2f}): {r['meaning']}. Adds about "
                         f"**{abs(r['yearly swing']):.1%}** of yearly swing and **{r['risk share']:.0%}** of "
                         f"your risk.")
        light = L[(~L["heavy"]) & (L["t-stat"].abs() >= 2) & (L["factor"] != "Market")]
        if not light.empty:
            lines.append("- Smaller but clear tilts: " + ", ".join(
                f"{r['factor']} ({r['meaning']})" for _, r in light.iterrows()) + ".")
        lines.append(f"- **{fe.specific_share:.0%}** of your daily moves aren't explained by any factor: "
                     "that's company-specific risk from holding a few individual stocks.")
        lines.append(f"- **Alpha after factors:** {fe.alpha_annual:+.1%} a year (t {fe.alpha_t:.1f}), with "
                     f"{fe.residual_vol:.1%} of unexplained yearly swing, so an **appraisal ratio** "
                     f"(factor-adjusted info ratio) of **{fe.appraisal_ratio:.2f}**. "
                     + ("That's unlikely to be luck." if abs(fe.alpha_t) >= 2 else
                        "With |t| under 2 it can't be told apart from zero."))
        st.markdown("\n".join(lines))

    left, right = st.columns(2)
    Lp = L[L["factor"] != "Market"].iloc[::-1]
    fig = go.Figure()
    fig.add_bar(y=Lp["factor"], x=Lp["yearly swing"], orientation="h",
                marker_color=[SERIES[1] if h else SERIES[0] for h in Lp["heavy"]],
                customdata=Lp[["loading", "t-stat", "meaning"]].values,
                hovertemplate="%{y}: %{customdata[2]}<br>loading %{customdata[0]:+.2f} · t %{customdata[1]:.1f}"
                              "<br>adds %{x:+.1%} of yearly swing<extra></extra>", showlegend=False)
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    fig.update_layout(title="Style tilts on top of the market (orange = heavy)", bargap=0.35)
    style(fig, height=380)
    fig.update_xaxes(tickformat="+.0%", title_text="Yearly swing added (− = opposite direction)",
                     showgrid=True)
    fig.update_yaxes(showgrid=False, tickformat=None, nticks=len(Lp) + 1, type="category")
    chart(fig, left)

    sw = ev.sectors[ev.sectors > 0.005]
    fig = go.Figure()
    fig.add_bar(y=[F.SECTORS[s] for s in sw.index][::-1], x=sw.values[::-1], orientation="h",
                marker_color=SERIES[0], text=[f"{v:.0%}" for v in sw.values[::-1]], textposition="outside",
                cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>", showlegend=False)
    fig.update_layout(title=f"Your returns tracked this mix of sector funds (fit {ev.sector_r2:.0%})",
                      bargap=0.35)
    style(fig, height=380)
    fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, float(sw.max()) * 1.2])
    fig.update_yaxes(showgrid=False, tickformat=None, nticks=len(sw) + 1, type="category")
    chart(fig, right)

    bh = fe.by_holding
    if not bh.empty:
        fig = go.Figure(go.Heatmap(z=bh.values, x=bh.columns, y=bh.index, zmid=0, colorscale=DIVERGING,
                                   zmin=-2, zmax=2, xgap=3, ygap=3,
                                   text=[[f"{v:+.2f}" for v in row] for row in bh.values],
                                   texttemplate="%{text}", textfont=dict(size=11),
                                   colorbar=dict(thickness=10, len=0.8),
                                   hovertemplate="%{y} · %{x}: %{z:+.2f}<extra></extra>"))
        fig.update_layout(title="Which holding drives which exposure (loadings; red = positive, blue = negative)")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        chart(style(fig, height=max(300, 46 * len(bh) + 120)))

    tbl = L.drop(columns=["heavy"]).rename(columns={"factor": "Factor", "loading": "Loading",
                                                    "t-stat": "Confidence (t)", "yearly swing": "Yearly swing added",
                                                    "risk share": "Share of your risk", "meaning": "What it means"})
    st.dataframe(tbl.style.format({"Loading": "{:+.2f}", "Confidence (t)": "{:.1f}",
                                   "Yearly swing added": "{:+.1%}", "Share of your risk": "{:.1%}"}),
                 hide_index=True, width="stretch", column_config={
                     "Loading": st.column_config.Column(help="How much your returns moved per 1% move in the "
                                                             "factor. Style factors are measured on top of the market."),
                     "Confidence (t)": st.column_config.Column(help="Above 2 (or below −2) means the tilt is "
                                                                    "unlikely to be noise."),
                     "Yearly swing added": st.column_config.Column(help="Loading × how much the factor itself "
                                                                        "moves in a year."),
                 })
    with st.expander("How the factors are built"):
        st.markdown("\n".join(f"- **{k}:** {v[0]}" + (f" minus {v[1]}" if v[1] else "") for k, v in F.FACTORS.items())
                    + "\n\nStyle spreads have their own market sensitivity removed, so the Market loading "
                      "equals your beta and the rest are tilts on top of it. Low-volatility and big-tech "
                      "spreads overlap heavily with Value (correlation ~0.8) and are left out to keep the "
                      "loadings stable; tech concentration shows up in the sector look-alike instead.")


def stress_tab() -> None:
    from portfolio_engine.research import factors as F
    from portfolio_engine.research import stress as S
    c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="bottom")
    years = c1.selectbox("Measure over", [1, 2, 3, 5], index=2, format_func=lambda y: f"{y} years",
                         key="st_years")
    with_cash = c2.toggle("Count cash", value=True, key="st_cash",
                          help="On: cash doesn't move, so it softens every hit (whole account). "
                               "Off: invested holdings only.")
    try:
        snap, _, asof = read_holdings()
    except ConfigError as e:
        st.info(str(e))
        return
    start = f"{pd.Timestamp.today().year - years - 1}-01-01"
    try:
        prices, _ = cached_holdings_prices(tuple(V.exposure_tickers(snap)), "SPY", start)
        sv = V.stress_view(snap, prices, lookback=252 * years, include_cash=with_cash)
    except (DataError, ValueError) as e:
        st.error(str(e))
        return
    if sv.sectors.empty:
        st.error("No sector fund history available.")
        return

    def label(s):
        return F.SECTORS.get(s, s)

    st.caption(f"What your holdings did when a sector moved, {sv.start:%b %Y} to {sv.end:%b %Y}, with "
               f"today's weights held fixed, applied to {money(sv.value)}"
               + (" (cash included)" if sv.invested_share < 1 else "") + ". "
               + (f"Left out (too little history): {', '.join(sv.excluded)}. " if sv.excluded else "")
               + "Past behaviour, not a forecast.")

    # --- the scenario
    with st.container(border=True):
        st.markdown("**Scenario: one sector has a bad day**")
        a, b, c = st.columns([1.2, 1, 1.6], vertical_alignment="bottom")
        secs = list(sv.sectors.columns)
        pick = a.selectbox("Sector", secs, index=secs.index("XLK") if "XLK" in secs else 0,
                           format_func=lambda s: f"{label(s)} ({s})", key="st_sector")
        shock = b.slider("Sector fund moves", -10.0, 5.0, -3.0, 0.5, format="%.1f%%", key="st_shock") / 100
        mode = c.radio("Kind of day", list(S.MODES), format_func=S.MODES.get, key="st_mode",
                       help="Falls: the sector drops and, as usually happens, drags the S&P 500 with it. "
                            "Lags: money rotates out of the sector while the market as a whole stays flat.")
        sc = S.scenario(sv.rets, sv.weights, sv.sectors[pick], sv.market, shock, mode=mode, value=sv.value)

    t1, t2, t3, t4 = st.columns(4)
    tile(t1, "Expected move", f"{'+' if sc.expected >= 0 else '−'}{money(abs(sc.expected * sv.value))}",
         delta=f"{sc.expected:+.2%}", help=f"Your beta to {label(pick)} × the {shock:+.1%} move.")
    lo, hi = (sc.expected - sc.band) * sv.value, (sc.expected + sc.band) * sv.value
    sign = lambda x: f"{'+' if x >= 0 else '−'}{money(abs(x))}"           # noqa: E731
    tile(t2, "Typical range", f"{sign(lo)} to {sign(hi)}",
         help="About 2 days in 3 like this land inside this range. The spread is the part of your "
              "moves the sector doesn't explain, mostly company-specific risk.")
    tile(t3, "S&P 500 on such a day", f"{sc.market_move:+.2%}",
         help="What SPY has typically done when this sector moved this much." if mode == "falls"
              else "Held flat by definition: only the sector's own move is applied.")
    tile(t4, f"{label(pick)} explains", f"{sc.r2:.0%}",
         help="Share of your day-to-day swings this sector accounts for"
              + (" together with the market." if mode == "lags" else "."))

    tb = sc.table
    left, right = st.columns([3, 2])
    fig = go.Figure()
    fig.add_bar(y=tb["holding"], x=tb["expected $"], orientation="h", showlegend=False,
                marker_color=[SERIES[7] if v < 0 else SERIES[2] for v in tb["expected $"]],
                error_x=dict(type="data", array=tb["band $"], color=NEUTRAL, thickness=1.2, width=4),
                customdata=tb[["expected", "beta", "band $"]].values,
                hovertemplate="%{y}: %{x:$,.0f} (%{customdata[0]:+.2%})<br>beta %{customdata[1]:.2f}"
                              " · ± %{customdata[2]:$,.0f} typical spread<extra></extra>")
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    fig.update_layout(title="Expected dollar move per holding (whiskers = typical spread)", bargap=0.35)
    style(fig, height=max(280, 44 * len(tb) + 110))
    fig.update_xaxes(tickformat="$,.0f", showgrid=True)
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category", tickmode="linear", dtick=1)
    chart(fig, left)

    with right.container(border=True):
        st.markdown("##### Per holding")
        st.dataframe(tb.drop(columns=["fit"]).rename(columns={
            "holding": "Holding", "weight": "Weight", "beta": "Beta", "expected": "Move",
            "band": "± spread", "expected $": "Move $", "band $": "± $"}).style.format(
            {"Weight": "{:.1%}", "Beta": "{:+.2f}", "Move": "{:+.2%}", "± spread": "{:.2%}",
             "Move $": "${:,.0f}", "± $": "${:,.0f}"}), hide_index=True, width="stretch")
        st.caption("The holdings' ± spreads add up to more than the portfolio range: company-specific "
                   "surprises partly cancel out across holdings. That's diversification at work.")

    # --- what actually happened
    st.markdown(f"#### {label(pick)}'s 10 worst days, with today's mix")
    rp = S.replay(sv.rets, sv.weights, sv.sectors[pick], sv.market, n=10, value=sv.value)
    left, right = st.columns([2, 3])
    df = pd.concat([(sv.rets @ sv.weights).rename("you"), sv.sectors[pick].rename("sec")], axis=1).dropna()
    fig = go.Figure()
    fig.add_scatter(x=df["sec"], y=df["you"], mode="markers", name="Every day",
                    marker=dict(size=4, color=NEUTRAL, opacity=0.45),
                    hovertemplate="%{x:+.2%} sector → %{y:+.2%} you<extra></extra>")
    fig.add_scatter(x=rp["sector"], y=rp["you"], mode="markers", name="10 worst sector days",
                    marker=dict(size=9, color=SERIES[7]), text=[f"{d:%b %d, %Y}" for d in rp["date"]],
                    hovertemplate="%{text}<br>%{x:+.2%} sector → %{y:+.2%} you<extra></extra>")
    xs = np.array([df["sec"].min(), df["sec"].max()])
    beta = float(np.cov(df["you"], df["sec"])[0, 1] / df["sec"].var())
    fig.add_scatter(x=xs, y=beta * xs, mode="lines", name=f"Typical: {beta:.2f}× the sector",
                    line=dict(color=SERIES[0], width=2), hoverinfo="skip")
    fig.update_layout(title=f"Your day vs. {label(pick)}'s day")
    style(fig, height=380)
    fig.update_xaxes(tickformat="+.0%", title_text=f"{pick} daily move", showgrid=True)
    fig.update_yaxes(tickformat="+.0%", title_text="Your daily move")
    chart(fig, left)

    with right.container(border=True):
        st.dataframe(rp.rename(columns={
            "date": "Date", "sector": pick, "market": "SPY", "you": "You", "you $": "You $",
            "predicted": "Beta said", "hit hardest": "Hit hardest", "its move": "Its move"}).style.format(
            {"Date": "{:%b %d, %Y}", pick: "{:+.2%}", "SPY": "{:+.2%}", "You": "{:+.2%}",
             "You $": "${:,.0f}", "Beta said": "{:+.2%}", "Its move": "{:+.2%}"}),
            hide_index=True, width="stretch", column_config={
                "Beta said": st.column_config.Column(help="What the typical relationship predicted. When "
                                                          "'You' is much worse, the day hit harder than normal."),
                "Hit hardest": st.column_config.Column(help="The holding that cost the most dollars that day.")})
        worse = int((rp["you"] < rp["predicted"]).sum())
        st.caption(f"On {worse} of these {len(rp)} days you did worse than the beta predicted. Bad days "
                   "tend to pull everything down together, so a beta measured on normal days can "
                   "understate them.")

    # --- every sector at once
    st.markdown("#### Across all sectors")
    sens = sv.sensitivity
    left, right = st.columns(2)
    sl = sens.iloc[::-1]
    names = [label(s) for s in sl["sector"]]
    fig = go.Figure()
    fig.add_bar(y=names, x=sl["you on bad days"], orientation="h", name="You", marker_color=SERIES[0],
                hovertemplate="%{y}: you averaged %{x:+.2%}<extra></extra>")
    fig.add_scatter(y=names, x=sl["sector on bad days"], mode="markers", name="The sector itself",
                    marker=dict(symbol="line-ns", size=14, line=dict(width=2, color=SERIES[7])),
                    hovertemplate="%{y} itself: %{x:+.2%}<extra></extra>")
    fig.add_scatter(y=names, x=sl["market on bad days"], mode="markers", name="S&P 500",
                    marker=dict(symbol="circle", size=7, color=NEUTRAL),
                    hovertemplate="S&P 500: %{x:+.2%}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    fig.update_layout(title="Your average day on each sector's worst 1-in-20 days", bargap=0.35)
    style(fig, height=max(380, 30 * len(sl) + 120))
    fig.update_xaxes(tickformat="+.1%", showgrid=True)
    fig.update_yaxes(showgrid=False, type="category", tickmode="linear", dtick=1)
    chart(fig, left)

    # --- stock-specific risk
    sp = sv.specific.iloc[::-1]
    homes = sp["home sector"].map(lambda s: label(s) if isinstance(s, str) else "none")
    fig = go.Figure()
    for col, nm, color in [("market share", "Market", SERIES[0]), ("sector share", "Home sector", SERIES[3]),
                           ("specific share", "Company-specific", SERIES[7])]:
        fig.add_bar(y=sp["holding"], x=sp[col], orientation="h", name=nm, marker_color=color,
                    customdata=np.column_stack([homes, sp["specific vol"]]),
                    hovertemplate="%{y} · " + nm + ": %{x:.0%}<br>home sector: %{customdata[0]}"
                                  "<br>company-specific vol %{customdata[1]:.1%}/yr<extra></extra>")
    fig.update_layout(title="What drives each holding's ups and downs", barmode="stack", bargap=0.35)
    style(fig, height=max(380, 30 * len(sp) + 120))
    fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=True)
    fig.update_yaxes(showgrid=False, type="category", tickmode="linear", dtick=1)
    chart(fig, right)

    with st.expander("Per-holding risk split"):
        tbl = sv.specific.assign(**{"home sector": sv.specific["home sector"].map(
            lambda s: f"{label(s)} ({s})" if isinstance(s, str) else "—")})
        st.dataframe(tbl.rename(columns={
            "holding": "Holding", "annual vol": "Volatility", "market beta": "Market beta",
            "home sector": "Home sector", "sector beta": "Sector beta", "market share": "Market",
            "sector share": "Sector", "specific share": "Company-specific",
            "specific vol": "Company-specific vol"}).style.format(
            {"Volatility": "{:.1%}", "Market beta": "{:.2f}", "Sector beta": "{:+.2f}", "Market": "{:.0%}",
             "Sector": "{:.0%}", "Company-specific": "{:.0%}", "Company-specific vol": "{:.1%}"}),
            hide_index=True, width="stretch")
        st.caption("Home sector: the sector fund that explains the most of a holding's moves beyond "
                   "the market. Sector beta is measured on that fund's move after the market's part is "
                   "taken out. Company-specific risk is what neither explains: earnings, news, lawsuits.")
    with st.expander("How this works"):
        st.markdown(
            "- **Expected move:** your beta to the sector fund × the shock. *Falls* uses the plain beta, "
            "which includes the market drag that usually comes with a big sector day. *Lags* takes the "
            "market's part out of the sector's move and holds the S&P 500 flat.\n"
            "- **Typical range:** ± one standard deviation of what the sector doesn't explain, about "
            "2 days in 3. Tail days can go well beyond it.\n"
            "- **Worst days:** real history, not a model. The gap from 'Beta said' shows how much worse "
            "crash days are than an average relationship suggests.\n"
            "- **Bad-day averages:** for each sector, the 5% of days it did worst, and what you, the "
            "sector and the S&P 500 averaged on them.")


@st.cache_data(show_spinner="Loading the market…", ttl=3600)
def cached_market_history(symbols: tuple[str, ...]):
    from portfolio_engine import market as M
    return M.history(list(symbols))


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def cached_sector_weights():
    from portfolio_engine import market as M
    return M.sector_weights()


@st.cache_data(show_spinner="Mapping all S&P 500 companies…", ttl=6 * 3600)
def cached_index_map():
    from portfolio_engine import market as M
    return M.index_map(cached_sector_weights())


@st.cache_data(show_spinner="Loading a year of prices for every company…", ttl=3600)
def cached_bulk_history(symbols: tuple[str, ...]):
    from portfolio_engine import market as M
    return M.bulk_history(list(symbols), "1y")


@st.cache_data(show_spinner=False, ttl=45)
def cached_bulk_recent(symbols: tuple[str, ...]):
    """Latest price and previous close for every company; refreshed with the live timer."""
    from portfolio_engine import market as M
    c = M.bulk_history(list(symbols), "5d").dropna(how="all")
    out = {}
    for sym in c.columns:
        col = c[sym].dropna()
        if len(col) >= 2:
            out[sym] = (float(col.iloc[-1]), float(col.iloc[-2]))
    return out


@st.cache_data(show_spinner=False, ttl=60)
def cached_intraday(symbols: tuple[str, ...], period: str):
    from portfolio_engine import market as M
    try:
        return M.intraday(list(symbols), period)
    except Exception:
        return pd.DataFrame()


def _pct(v) -> str:
    return "" if v != v else f"{v:+.2%}"


UP, DOWN = ("#2fd05f", "#f0483e") if DARK else ("#0e9f3e", "#d92d20")
SPARK_DAYS = {"1D": 10, "1W": 7, "1M": 31, "3M": 92, "YTD": None, "1Y": 366}   # calendar days of trend line


def _spark(closes: pd.Series, period: str, intra: pd.DataFrame | None = None) -> list[float]:
    """Trend-line points for one row over the selected period. Today and 1 week use
    intraday prices when available, like Robinhood; longer periods use daily closes."""
    if intra is not None and not intra.empty and closes.name in intra.columns:
        pts = intra[closes.name].dropna()
        if len(pts) > 2:
            return [float(v) for v in pts.values]
    c = closes.dropna()
    if c.empty:
        return []
    days = SPARK_DAYS[period]
    start = pd.Timestamp(c.index[-1].year, 1, 1) if days is None else c.index[-1] - pd.Timedelta(days=days)
    return [float(v) for v in c.loc[start:].values]


PERIOD_LABEL = {"1D": "Today", "1W": "1 week", "1M": "1 month", "3M": "3 months", "YTD": "This year",
                "1Y": "1 year"}

# Robinhood-style rows, drawn as HTML (a table widget always looks like a spreadsheet).
ROW_CSS = """
<style>
.rh-list{border-radius:18px;border:1px solid rgba(128,128,128,.18);overflow:hidden}
.rh-row{display:flex;align-items:center;gap:16px;padding:14px 18px;
        border-bottom:1px solid rgba(128,128,128,.12)}
.rh-row:last-child{border-bottom:none}
.rh-name{flex:1 1 40%;min-width:0}
.rh-name b{display:block;font-size:1.02rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rh-name span{opacity:.6;font-size:.85rem}
.rh-own{display:inline-block;margin-left:8px;padding:1px 8px;border-radius:999px;font-size:.72rem;
        font-weight:700;background:rgba(128,128,128,.16);opacity:1!important}
.rh-spark{flex:0 0 120px}
.rh-right{flex:0 0 132px;text-align:right}
.rh-price{font-weight:700;font-size:1.02rem}
.rh-pill{display:inline-block;margin-top:4px;min-width:74px;text-align:center;padding:3px 10px;
         border-radius:999px;color:#fff;font-weight:700;font-size:.85rem}
.rh-extra{flex:0 0 70px;text-align:right;opacity:.6;font-size:.85rem}
.rh-big{font-size:2.4rem;font-weight:800;line-height:1.1;margin-top:-4px}
.rh-chg{font-weight:700;font-size:1.05rem}
.rh-bar{display:flex;gap:3px;width:100%;border-radius:14px;overflow:hidden;margin:6px 0 2px}
.rh-seg{min-width:2px;display:flex;flex-direction:column;justify-content:center;align-items:center;
        overflow:hidden;white-space:nowrap;line-height:1.15;font-size:.8rem;padding:0 4px}
.rh-seg b,.rh-seg i{max-width:100%;overflow:hidden;text-overflow:ellipsis;font-style:normal}
.rh-seg b{font-size:.86rem}
.rh-bar.big .rh-seg{font-size:.85rem}.rh-bar.big .rh-seg b{font-size:.95rem}
.rh-sec{display:flex;justify-content:space-between;align-items:baseline;margin-top:14px}
.rh-sec b{font-size:1rem}.rh-sec span{font-weight:700}
.rh-sub{opacity:.6;font-size:.82rem;margin-left:8px;font-weight:500}
.rh-contrib{display:flex;align-items:center;gap:12px;padding:10px 16px;
            border-bottom:1px solid rgba(128,128,128,.12)}
.rh-contrib:last-child{border-bottom:none}
.rh-contrib .who{flex:0 0 150px;min-width:0}
.rh-contrib .who b{display:block}.rh-contrib .who span{opacity:.6;font-size:.8rem;white-space:nowrap;
        overflow:hidden;text-overflow:ellipsis;display:block}
.rh-contrib .track{flex:1;height:10px;border-radius:999px;background:rgba(128,128,128,.12);overflow:hidden}
.rh-contrib .fill{height:100%;border-radius:999px}
.rh-contrib .pts{flex:0 0 78px;text-align:right;font-weight:700}
</style>
"""


def _svg_spark(points: list[float], color: str, w: int = 120, h: int = 36) -> str:
    if len(points) < 2:
        return ""
    lo, hi = min(points), max(points)
    span = (hi - lo) or 1.0
    xs = [i * (w - 4) / (len(points) - 1) + 2 for i in range(len(points))]
    ys = [h - 3 - (v - lo) / span * (h - 6) for v in points]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}'>"
            f"<polyline points='{path}' fill='none' stroke='{color}' stroke-width='2.2' "
            "stroke-linejoin='round' stroke-linecap='round'/></svg>")


def _row(name: str, ticker: str, price: float, change: float, spark: list[float],
         owned: bool = False, extra: str = "") -> str:
    import html
    up = change != change or change >= 0
    color = UP if up else DOWN
    chg = "—" if change != change else f"{change:+.2%}"
    own = "<span class='rh-own'>You own</span>" if owned else ""
    extra_html = f"<div class='rh-extra'>{extra}</div>" if extra else ""
    return (f"<div class='rh-row'><div class='rh-name'><b>{html.escape(name)}</b>"
            f"<span>{html.escape(ticker)}</span>{own}</div>"
            f"<div class='rh-spark'>{_svg_spark(spark, color)}</div>{extra_html}"
            f"<div class='rh-right'><div class='rh-price'>${price:,.2f}</div>"
            f"<div class='rh-pill' style='background:{color}'>{chg}</div></div></div>")


NEUTRAL_FILL = "#3a3a36" if DARK else "#e4e3dd"


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


# Heat colors for the map and sector bars: small move -> big move. Every stop is already a clear
# green or red, so tiles never fade through grey/brown the way a grey-to-color blend does.
RAMP_UP = (["#1d6b52", "#14905f", "#16b46c", "#34dd8b"] if DARK
           else ["#b9ecd0", "#6fd49e", "#22b06b", "#0b8a4c"])
RAMP_DOWN = (["#7d2c43", "#ad3250", "#d93d58", "#ff5d6c"] if DARK
             else ["#fbc4c4", "#f4888c", "#e24653", "#bf1f35"])


def _ramp(ret: float, lim: float) -> tuple[int, int, int]:
    t = min(1.0, abs(ret) / lim) if lim > 0 else 1.0
    stops = [_hex(c) for c in (RAMP_UP if ret >= 0 else RAMP_DOWN)]
    x = t * (len(stops) - 1)
    i = min(int(x), len(stops) - 2)
    f = x - i
    return tuple(round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1]))


def _shade(ret: float, lim: float) -> tuple[str, str]:
    """Background and text color for a piece of a bar: deeper green/red for bigger moves."""
    if ret != ret:
        return NEUTRAL_FILL, "inherit"
    rgb = _ramp(ret, lim)
    light_tile = not DARK and min(1.0, abs(ret) / lim if lim > 0 else 1.0) < 0.4
    return "#%02x%02x%02x" % rgb, ("#1f2a24" if light_tile else "#ffffff")


SHORT_SECTOR = {"Technology": "Tech", "Consumer discretionary": "Discretionary", "Communication": "Comms",
                "Consumer staples": "Staples", "Health care": "Health", "Real estate": "Real estate",
                "Industrials": "Industrial", "Financials": "Finance", "Utilities": "Utilities",
                "Materials": "Materials", "Energy": "Energy"}


def _bar(seg: pd.DataFrame, lim: float, *, big: bool = False, show_from: float = 0.06,
         height: int = 52, tip=None, short=None) -> str:
    """One rounded proportional bar: each piece's width is its share, its color its move."""
    import html
    parts = []
    for _, r in seg.iterrows():
        bg, fg = _shade(r["ret"], lim)
        chg = "" if r["ret"] != r["ret"] else f"{r['ret']:+.2%}"
        inner = (f"<b>{html.escape(str(short(r['label']) if short else r['label']))}</b><i>{chg}</i>"
                 if r["share"] >= show_from else "")
        title = html.escape(tip(r) if tip else f"{r['label']} · {r['share']:.1%} · {chg}")
        parts.append(f"<div class='rh-seg' title='{title}' style='flex:{r['share']:.5f} 1 0;"
                     f"background:{bg};color:{fg}'>{inner}</div>")
    return (f"<div class='rh-bar{' big' if big else ''}' style='height:{height}px'>"
            + "".join(parts) + "</div>")


INK_TEXT = "#e4e2db" if DARK else "#2d2c29"


MAP_TEMPLATE = Path(__file__).with_name("market_map.html")


def _num(v):
    return None if v is None or v != v else float(v)


def market_map_data(m: pd.DataFrame, rets: pd.DataFrame, period: str, weights: dict, lim: float) -> dict:
    """Everything the map component draws: sectors, their companies, and the colors to use."""
    from portfolio_engine import market as M
    sectors = []
    for f in sorted(M.SECTOR_FUNDS, key=lambda x: -weights.get(x, 0)):
        w, d = weights.get(f, 0), m[m["fund"] == f]
        if w <= 0 or d.empty:
            continue
        name_, r = M.SECTOR_FUNDS[f][0], rets.loc[f, period]
        names = dict(zip(d["symbol"], d["name"]))
        kids = []
        for _, c in M.segments(d, "weight", period, "symbol", min_share=0.0015, max_named=120).iterrows():
            many = c["count"] > 1
            kids.append({"id": f"{f}/{c['label']}", "label": c["label"], "weight": float(c["share"]),
                         "ret": _num(c["ret"]),
                         "name": f"{c['label']} smaller companies" if many else names.get(c["label"], c["label"]),
                         "tip": [f"{c['label'] if not many else 'Group'} · {c['share']:.1%} of {name_}",
                                 ("avg " if many else "") + (_pct(c["ret"]) or "no price")]})
        sectors.append({"id": f, "label": name_, "short": SHORT_SECTOR.get(name_, name_), "weight": float(w),
                        "ret": _num(r), "name": name_, "children": kids,
                        "tip": [f"{w:.1%} of the S&P 500 · {len(d)} companies",
                                f"{_pct(r)} {PERIOD_LABEL[period].lower()}", "Click to break it down"]})
    return {"sectors": sectors, "spx": _num(rets.loc["SPY", period]), "lim": float(lim),
            "up": UP, "down": DOWN, "neutral": NEUTRAL_FILL, "ink": INK_TEXT, "dark": DARK,
            "ramp_up": RAMP_UP, "ramp_down": RAMP_DOWN}


def _market_map(m: pd.DataFrame, rets: pd.DataFrame, period: str, weights: dict, lim: float,
                height: int = 560) -> None:
    """Smooth, rounded sector map (custom HTML/JS): click a sector and it glides open into its
    companies; colors ease between refreshes instead of snapping."""
    import json

    data = market_map_data(m, rets, period, weights, lim)
    page = MAP_TEMPLATE.read_text()
    page = (page.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
                .replace("__HEIGHT__", str(height)).replace("__PAGE__", PAGE)
                .replace("__INK__", INK_TEXT).replace("__MUTED__", "rgba(127,127,127,.95)"))
    st.markdown("#### Market map")
    st.iframe(page, height=height + 4)      # our own template, never user-supplied HTML


def _breakdown(m: pd.DataFrame, rets: pd.DataFrame, period: str, weights: dict) -> None:
    """Whole market → sectors → companies → who moved it, as proportional bars."""
    from portfolio_engine import market as M
    lim = max(0.004, float(np.nanpercentile(np.abs(m[period].dropna()), 70))) if m[period].notna().any() else 0.01
    spx = rets.loc["SPY", period]
    _market_map(m, rets, period, weights, lim)
    st.markdown("#### Sector breakdown")
    st.caption(f"Each sector's bar is split into its companies by size. The S&P 500 is {_pct(spx)} "
               f"{PERIOD_LABEL[period].lower()}. Hover any piece for details.")

    funds = sorted(M.SECTOR_FUNDS, key=lambda f: -weights.get(f, 0))
    html_ = ROW_CSS

    # 2) each sector, by company
    for f in funds:
        d = m[m["fund"] == f]
        if d.empty:
            continue
        # every company big enough to see gets its own piece; only hairline-thin ones merge
        cs = M.segments(d, "weight", period, "symbol", min_share=0.004, max_named=60)
        names = dict(zip(d["symbol"], d["name"]))
        r_sec = rets.loc[f, period]
        html_ += (f"<div class='rh-sec'><b>{M.SECTOR_FUNDS[f][0]}<span class='rh-sub'>"
                  f"{weights.get(f, 0):.0%} of the market · {len(d)} companies</span></b>"
                  f"<span style='color:{UP if r_sec >= 0 else DOWN}'>{_pct(r_sec)}</span></div>")
        html_ += _bar(cs, lim, height=48, show_from=0.07,
                      tip=lambda r, names=names, f=f: (f"{names.get(r['label'], r['label'])} ({r['label']}) · "
                                                       f"{r['share']:.1%} of {f} · {_pct(r['ret'])}"
                                                       if r["count"] == 1 else
                                                       f"{r['label']} smaller companies · {r['share']:.1%} of {f} · "
                                                       f"avg {_pct(r['ret'])}"))
    st.markdown(html_, unsafe_allow_html=True)

    # 3) individual contributors: who moved the index
    c = M.contributions(m, period)
    if c.empty:
        return
    st.markdown("#### What moved the market")
    total = c["contribution"].sum()
    st.caption(f"Contribution = a company's share of the S&P 500 × its move, in percentage points of the "
               f"index. All companies together: ≈{total * 100:+.2f} pts vs. the S&P 500's actual "
               f"{spx * 100:+.2f}% (sizes are approximate: the sector funds cap their biggest holdings).")
    top, bottom = c.head(6), c.tail(6).iloc[::-1]
    scale = float(max(top["contribution"].abs().max(), bottom["contribution"].abs().max(), 1e-9))

    def rows(df):
        out = []
        for _, r in df.iterrows():
            col = UP if r["contribution"] >= 0 else DOWN
            out.append(f"<div class='rh-contrib'><div class='who'><b>{r['symbol']}</b><span>{r['name']}</span></div>"
                       f"<div class='track'><div class='fill' style='width:{abs(r['contribution']) / scale * 100:.0f}%;"
                       f"background:{col}'></div></div>"
                       f"<div class='rh-pill' style='background:{col};margin-top:0'>{_pct(r[period])}</div>"
                       f"<div class='pts' style='color:{col}'>{r['contribution'] * 100:+.2f} pts</div></div>")
        return ROW_CSS + "<div class='rh-list'>" + "".join(out) + "</div>"

    l, r_ = st.columns(2)
    l.markdown("**Pushed it up**")
    l.markdown(rows(top[top["contribution"] > 0]) if (top["contribution"] > 0).any() else "Nothing up.",
               unsafe_allow_html=True)
    r_.markdown("**Dragged it down**")
    r_.markdown(rows(bottom[bottom["contribution"] < 0]) if (bottom["contribution"] < 0).any() else "Nothing down.",
                unsafe_allow_html=True)


def _rows(rows: list[str], where=st) -> None:
    where.markdown(ROW_CSS + "<div class='rh-list'>" + "".join(rows) + "</div>", unsafe_allow_html=True)


def _price_chart(closes: pd.Series, period: str, label: str, intra: pd.DataFrame | None = None,
                 prev_close: float | None = None, height=320):
    """One clean line, green if up over the period and red if down, like Robinhood.
    The dotted line is where the period started (yesterday's close for Today)."""
    if intra is not None and not intra.empty and label in intra.columns and intra[label].notna().sum() > 2:
        c = intra[label].dropna()
        base = prev_close if period == "1D" and prev_close else float(c.iloc[0])
        when = "%b %d, %I:%M %p"
    else:
        days = SPARK_DAYS[period] or (closes.index[-1] - pd.Timestamp(closes.index[-1].year, 1, 1)).days
        c = closes.dropna().loc[closes.index[-1] - pd.Timedelta(days=max(days, 10)):]
        base = float(c.iloc[0])
        when = "%b %d, %Y"
    color = UP if c.iloc[-1] >= base else DOWN
    fig = go.Figure()
    fig.add_scatter(x=list(range(len(c))), y=c.values, mode="lines", line=dict(width=2.5, color=color),
                    customdata=c.index, showlegend=False,
                    hovertemplate="$%{y:,.2f}<br>%{customdata|" + when + "}<extra></extra>")
    fig.add_hline(y=base, line=dict(color=NEUTRAL, width=1, dash="dot"))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=8, b=0), hovermode="x",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, size=12))
    fig.update_xaxes(visible=False)          # even spacing: no overnight/weekend gaps, like Robinhood
    fig.update_yaxes(visible=False)
    st.plotly_chart(fig, width="stretch", theme="streamlit", config={"displayModeBar": False})


def market_tab() -> None:
    from portfolio_engine import market as M
    period = st.segmented_control("Period", list(M.PERIODS), default="1D", key="mkt_period",
                                  label_visibility="collapsed") or "1D"
    st.fragment(run_every=live_every())(_market_body)(period)


def _market_body(period: str) -> None:
    from portfolio_engine import market as M
    from portfolio_engine.brokers.manual import yahoo_symbol
    funds = list(M.SECTOR_FUNDS)
    syms = tuple(list(M.INDICES) + funds)
    try:
        hist = cached_market_history(syms)
        quotes, asof = cached_quotes(tuple(sorted(syms)))
    except Exception as e:
        st.error(f"Could not load market data: {e}")
        return
    rets = M.period_returns(hist, quotes)
    weights = cached_sector_weights()
    intra = cached_intraday(syms, period)

    pick = st.session_state.get("mkt_open")
    if pick in M.SECTOR_FUNDS:
        _sector_page(pick, period, rets, hist, weights, yahoo_symbol, asof, intra, quotes)
        return

    try:
        m = cached_index_map()
        members = tuple(sorted(m["symbol"].unique()))
        mh = cached_bulk_history(members)
        mq = cached_bulk_recent(members)
        m = m.join(M.period_returns(mh[[c for c in members if c in mh.columns]], mq), on="symbol")
        _breakdown(m, rets, period, weights)
    except Exception as e:
        st.warning(f"Market breakdown unavailable right now: {e}")

    st.markdown("#### Markets")
    _rows([_row(label, sym, rets.loc[sym, "price"], rets.loc[sym, period], _spark(hist[sym], period, intra))
           for sym, label in M.INDICES.items()])

    st.markdown("#### Sectors")
    order = sorted(funds, key=lambda f: -weights.get(f, 0))
    for f in order:
        row, btn = st.columns([14, 1], vertical_alignment="center", gap="small")
        share = weights.get(f)
        _rows([_row(M.SECTOR_FUNDS[f][0], f, rets.loc[f, "price"], rets.loc[f, period],
                    _spark(hist[f], period, intra),
                    extra=f"{share:.0%} of S&P" if share else "")], row)
        if btn.button("", icon=":material/chevron_right:", key=f"open_{f}", type="tertiary",
                      help=f"See every company in {M.SECTOR_FUNDS[f][0]}"):
            st.session_state["mkt_open"] = f
            st.rerun(scope="fragment")
    asof_caption(asof)


def _sector_page(pick, period, rets, hist, weights, yahoo_symbol, asof, intra=None, quotes=None) -> None:
    from portfolio_engine import market as M
    name_ = M.SECTOR_FUNDS[pick][0]
    if st.button("All sectors", icon=":material/arrow_back:", type="tertiary", key="mkt_back"):
        st.session_state.pop("mkt_open", None)
        st.rerun(scope="fragment")
    try:
        m = cached_index_map()
        d = m[m["fund"] == pick].copy()
        members = tuple(sorted(d["symbol"].unique()))
        mh = cached_bulk_history(members)
        mq = cached_bulk_recent(members)
        mintra = cached_intraday(members, period)
    except Exception as e:
        st.error(f"Could not load {name_} companies: {e}")
        return
    mr = M.period_returns(mh[[c for c in members if c in mh.columns]], mq)
    d = d.join(mr, on="symbol")
    try:
        mine = {yahoo_symbol(p.instrument) for p in read_holdings()[0].positions.values()}
    except Exception:
        mine = set()
    d["you own"] = d["symbol"].isin(mine)

    ch = rets.loc[pick, period]
    color = UP if ch >= 0 else DOWN
    st.markdown(ROW_CSS + f"<div style='opacity:.7;font-weight:600'>{name_} · {pick}</div>"
                f"<div class='rh-big'>${rets.loc[pick, 'price']:,.2f}</div>"
                f"<div class='rh-chg' style='color:{color}'>{ch:+.2%} "
                f"<span style='opacity:.65;font-weight:500'>{PERIOD_LABEL[period].lower()}</span></div>",
                unsafe_allow_html=True)
    _price_chart(hist[pick], period, pick, intra,
                 prev_close=(quotes or {}).get(pick, (None, None))[1])

    up = int((d[period] > 0).sum())
    owned = d[d["you own"]]["symbol"].tolist()
    c1, c2, c3, c4 = st.columns(4)
    tile(c1, "Companies", f"{len(d)}")
    tile(c2, f"Up {PERIOD_LABEL[period].lower()}", f"{up} of {d[period].notna().sum()}")
    share = weights.get(pick)
    tile(c3, "Share of the S&P 500", f"{share:.1%}" if share else "—")
    tile(c4, "You own", ", ".join(owned) if owned else "none")

    st.markdown(f"#### Companies in {name_}")
    f1, f2 = st.columns([3, 1])
    q = f1.text_input("Search", placeholder="Search by name or ticker", key=f"mkt_search_{pick}",
                      label_visibility="collapsed").strip().lower()
    sort = f2.selectbox("Sort", ["Biggest", "Best", "Worst"], key="mkt_sort", label_visibility="collapsed")
    if q:
        d = d[d["symbol"].str.lower().str.contains(q) | d["name"].str.lower().str.contains(q)]
    d = d.sort_values({"Biggest": "weight", "Best": period, "Worst": period}[sort],
                      ascending=sort == "Worst", na_position="last")
    rows = [_row(r["name"], r["symbol"], r["price"], r[period],
                 _spark(mh[r["symbol"]], period, mintra) if r["symbol"] in mh.columns else [],
                 owned=bool(r["you own"]), extra=f"{r['weight']:.1%}")
            for _, r in d.iterrows() if r["price"] == r["price"]]
    with st.container(height=640, border=False):
        _rows(rows)
    st.caption(f"{len(rows)} companies. The grey number is each company's weight in {pick}. Holdings from the "
               "fund issuer's daily list; prices from Yahoo Finance (can be ~15 min delayed). Information, "
               "not a recommendation.")
    asof_caption(asof)


def contribute_tab() -> None:
    from portfolio_engine.brokers.manual import yahoo_symbol
    from portfolio_engine.contribute import (DAYS_BETWEEN, FREQUENCIES, METHODS, NEEDS_HISTORY,
                                             STAT_OF, past_return_stats, plan_contribution,
                                             schedule_test, target_weights)
    try:
        snap, _, asof = read_holdings()
    except ConfigError as e:
        st.info(str(e))
        return
    except Exception as e:
        st.error(f"Could not price the holdings file: {e}")
        return

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1.6, 1])
        budget = c1.number_input("Budget per contribution ($)", 1.0, 1e6, 100.0, 25.0)
        freq = c2.selectbox("How often", list(FREQUENCIES), index=2, format_func=str.title)
        n = c3.number_input("Number of contributions", 1, 520, 12, 1)
        method = c4.selectbox("Split it by", [m for m in METHODS if not (WEB and m == "targets")],
                              format_func=METHODS.get,
                              help="Each contribution buys whatever is furthest below its target, "
                                   "so the mix drifts toward the target without selling.")
        whole = c5.toggle("Whole shares only", value=False,
                          help="Off: fractional amounts, entered in Robinhood as dollar orders.")

    returns, cfg_targets = None, None
    if method in NEEDS_HISTORY:
        start = f"{pd.Timestamp.today().year - 4}-01-01"
        try:
            px, _ = cached_holdings_prices(tuple(V.holdings_symbols(snap)), "SPY", start)
            returns = px.pct_change().iloc[-756:]
        except (DataError, ValueError) as e:
            st.error(str(e))
            return
    if method == "targets":
        try:
            cfg_targets = load_config(Path("config.yaml")).targets
        except ConfigError as e:
            st.error(str(e))
            return
    try:
        weights, left_out = target_weights(snap, method, returns=returns, symbol_of=yahoo_symbol,
                                           config_targets=cfg_targets)
    except ValueError as e:
        st.error(str(e))
        return
    plan = plan_contribution(snap, weights, budget, repeats=int(n), fractional=not whole)

    per_year = FREQUENCIES[freq]
    end = pd.Timestamp.today() + pd.Timedelta(days=365 * n / per_year)
    t1, t2, t3, t4 = st.columns(4)
    tile(t1, f"Each {freq.removesuffix('ly') if freq != 'biweekly' else 'two weeks'}", money(plan.invested),
         help=f"{money(plan.left_over)} left over from rounding" if plan.left_over >= 1 else None)
    tile(t2, "Contributions", f"{int(n)} × {freq}")
    tile(t3, "Total", money(budget * n))
    tile(t4, "Done around", f"{end:%b %Y}")
    asof_caption(asof)
    if left_out:
        st.caption(f"{', '.join(left_out)} has too little price history for a history-based split, so it "
                   f"keeps its current share.")
    if method in ("returns", "return_per_risk"):
        held = [c for c in dict.fromkeys(V.holdings_symbols(snap)) if c in returns.columns]
        stats = past_return_stats(returns[held].dropna(axis=1, thresh=126).dropna())
        st.caption("Past 3 years, per year: " + " · ".join(
            f"**{s}** {row['return']:+.1%} return, {row['vol']:.0%} volatility, "
            f"{row['return_per_risk']:.2f} per unit of risk"
            for s, row in stats.sort_values(STAT_OF[method], ascending=False).iterrows())
            + ". Holdings that lost money get no new money. Chasing past winners concentrates the mix, "
              "and past returns don't predict future ones; this is analysis, not advice.")

    left, right = st.columns([2, 3])
    with left.container(border=True):
        st.markdown(f"##### Next contribution: {money(plan.invested)}")
        if plan.orders.empty:
            st.write("Nothing to buy: every holding is at or above its target. Try a larger budget.")
        else:
            st.dataframe(plan.orders.style.format({"dollars": "${:,.2f}", "shares": "{:.6f}",
                                                   "price": "${:,.2f}"}),
                         hide_index=True, width="stretch")
            st.caption("In Robinhood, buy each as a dollar amount; the share count is what that buys "
                       "at the current price. Holdings at or above target get nothing this time.")
    a = plan.after
    col_after = f"after {int(n)}"
    fig = go.Figure()
    for i, (col, label) in enumerate([("weight now", "Now"), ("target", "Target"),
                                      (col_after, f"After {int(n)} contributions")]):
        fig.add_bar(x=a["symbol"], y=a[col], name=label, marker_color=SERIES[i],
                    hovertemplate=f"%{{x}} {label.lower()}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title=f"Where your mix goes ({METHODS[method].lower()}, at today's prices)",
                      barmode="group", bargap=0.3, bargroupgap=0.08)
    chart(style(fig, pct_y=True, height=360), right)

    # ---- frequency question, answered on history
    st.markdown("##### Weekly, monthly, or all at once?")
    st.caption("Tests every starting month since 2012 on your current mix (holdings with enough "
               "history). Past data with hindsight built in, not a forecast or advice.")
    d1, d2 = st.columns(2)
    total = d1.number_input("Amount from savings to put in ($)", 100.0, 1e7, float(budget * n), 100.0)
    months = d2.selectbox("Spread it over", [3, 6, 12], index=1, format_func=lambda m: f"{m} months")
    try:
        px, _ = holdings_research_prices(tuple(V.holdings_symbols(snap)), (), "2012-01-01")
    except (DataError, ValueError) as e:
        st.error(str(e))
        return
    vals = {V._price_symbol(p.instrument): p.value for p in snap.positions.values()}
    w = pd.Series({k: v for k, v in vals.items() if k in px.columns})
    port = px[w.index].pct_change().dropna() @ (w / w.sum())
    try:
        res = schedule_test(port, total, int(months))
    except ValueError as e:
        st.info(str(e))
        return
    r = res.set_index("schedule")
    l, rgt = st.columns([3, 2])
    fig = go.Figure()
    fig.add_bar(x=r.index.str.title(), y=r["median gain $"], name="Typical (median) gain",
                marker_color=SERIES[0], hovertemplate="%{x}: %{y:$,.0f} typical<extra></extra>")
    fig.add_bar(x=r.index.str.title(), y=r["bad case (5th pct) $"], name="Bad case (5th percentile)",
                marker_color=SERIES[1], hovertemplate="%{x}: %{y:$,.0f} in a bad stretch<extra></extra>")
    fig.update_layout(title=f"{money(total)} put in over {months} months: gain at the end",
                      barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
    chart(style(fig, money_y=True, height=340), l)
    with rgt.container(border=True):
        wk, mo = r.loc["weekly"], r.loc["monthly"]
        st.markdown(
            f"- **Weekly vs monthly:** typical difference **{money(abs(wk['median gain $'] - mo['median gain $']))}** "
            f"on {money(total)}. Frequency barely matters.\n"
            f"- **All at once vs spread out:** the lump sum ended ahead of monthly in "
            f"**{mo['lump sum ahead']:.0%}** of {res.attrs['windows']} starting months, because markets "
            f"rose more often than not.\n"
            f"- **Spreading out** mainly lowers regret risk: if prices drop right after you start, "
            f"most of your money buys in lower.\n"
            f"- **Before any of this:** keep enough cash to cover expenses until your income starts, "
            f"plus an emergency cushion. Invest only what you won't need soon.")
    st.dataframe(res.style.format({"median gain $": "${:,.0f}", "bad case (5th pct) $": "${:,.0f}",
                                   "lump sum ahead": lambda v: "" if v != v else f"{v:.0%}"}),
                 hide_index=True, width="stretch")


# ---------------------------------------------------------------- demo tab

def _short_money(x: float) -> str:
    """$950 · $9,800 · $48.2k · $1.25M: compact enough to ride on a line end."""
    a = abs(x)
    trim = lambda t: t.rstrip("0").rstrip(".") if "." in t else t      # noqa: E731  $10.0k -> $10k
    return (f"${trim(f'{x / 1e6:,.2f}')}M" if a >= 1e6 else f"${trim(f'{x / 1e3:,.1f}')}k" if a >= 1e4
            else f"${x:,.0f}")


def _log_ticks(lo: float, hi: float, fmt, offset: float = 0.0) -> tuple[list[float], list[str]]:
    """Round-number ticks for a log axis spanning lo..hi, about 4 to 7 of them: 1-2-5 steps
    over a short range, 1-3 or powers of ten over a long one. offset=1 is for growth
    multiples, putting the ticks at round % changes (growth = 1 + 10%, 1 + 100%, ...)."""
    decades = np.log10(hi / lo)
    mults = (1, 2, 5) if decades <= 2 else (1, 3) if decades <= 3.5 else (1,)
    if offset:                                   # round % changes from +10% up, plus 0% and drops
        small = decades <= 0.8                   # over a longer range, ±10–30% ticks pile up around 0%
        cands = ([1.0, 0.5, 0.25, 0.1] + ([0.9, 0.75] if small else [])
                 + [1 + m * 10.0 ** e for e in range(-1 if small else 0, 7) for m in mults])
    else:
        e0, e1 = int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1
        cands = [m * 10.0 ** e for e in range(e0, e1) for m in mults]
    vals = sorted(v for v in set(cands) if lo <= v <= hi)
    return vals, [fmt(v) for v in vals]


def _pct_tick(growth: float) -> str:
    chg = growth - 1
    return "0%" if abs(chg) < 1e-9 else f"{chg:+,.0%}"


# The replay: Plotly's frame animation can only jump a whole month at a time (and its
# buttons barely style), so the chart is drawn once by Python and animated by a player bar
# of its own (st.iframe, same-origin with the dashboard). The player runs a 60fps loop:
# each screen frame it slides every visible line to the current fractional month, eases the
# value axes toward the range of what's visible so far, and grows the time axis.
SPEEDS = {"0.5×": 0.5, "1×": 1, "2×": 2, "4×": 4}
MONTHS_PER_SEC = 9                     # 1× speed

PLAYER_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box;margin:0}
html,body{background:transparent;font-family:"Source Sans Pro","Source Sans",-apple-system,sans-serif;
  color:__INK__;overflow:hidden}
.bar{display:flex;align-items:center;gap:14px;height:56px;padding:0 4px}
#pp{flex:0 0 40px;height:40px;border-radius:50%;border:none;background:__ACCENT__;cursor:pointer;
  display:grid;place-items:center;transition:transform .12s ease,filter .12s ease}
#pp:hover{filter:brightness(1.1)} #pp:active{transform:scale(.94)}
#pp svg{width:16px;height:16px;fill:#fff}
#when{flex:0 0 72px;font-weight:700;font-size:15px;font-variant-numeric:tabular-nums}
input[type=range]{flex:1;-webkit-appearance:none;appearance:none;height:6px;border-radius:99px;cursor:pointer;
  background:linear-gradient(to right,__ACCENT__ var(--p,0%),__TRACK__ var(--p,0%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;border-radius:50%;
  background:#fff;border:3px solid __ACCENT__;box-shadow:0 1px 3px rgba(0,0,0,.3)}
input[type=range]::-moz-range-thumb{width:12px;height:12px;border-radius:50%;background:#fff;
  border:3px solid __ACCENT__}
.speed{flex:0 0 auto;display:flex;padding:3px;border-radius:99px;background:__TRACK__}
.speed button{border:none;background:transparent;color:__INK__;opacity:.7;font:inherit;font-weight:600;
  font-size:13px;padding:5px 11px;border-radius:99px;cursor:pointer}
.speed button:hover{opacity:1}
.speed button.on{background:__CARD__;opacity:1;box-shadow:0 1px 2px rgba(0,0,0,.25)}
</style></head><body><div class="bar">
<button id="pp" aria-label="Play"></button>
<span id="when"></span>
<input id="scrub" type="range" min="0" max="__LAST__" step="any" value="__LAST__" aria-label="Month">
<div class="speed" role="group" aria-label="Speed">__SPEEDS__</div>
</div><script>
const ID = "__ID__", S = __SPEC__, RATE = __RATE__;
const P = window.parent, N = S.x.length, LOG = S.log, DAY = 864e5;
const ICON = {play: '<svg viewBox="0 0 16 16"><path d="M4 2.5v11l9.5-5.5z"/></svg>',
              pause: '<svg viewBox="0 0 16 16"><path d="M3.5 2h3v12h-3zM9.5 2h3v12h-3z"/></svg>',
              again: '<svg viewBox="0 0 16 16"><path d="M8 2.5a5.5 5.5 0 1 0 5.4 6.5h-1.7A3.9 3.9 0 1 1 8 4.1V6l3-2.75L8 .5z"/></svg>'};
const pp = document.getElementById("pp"), scrub = document.getElementById("scrub"),
      when = document.getElementById("when");
const au = v => LOG ? Math.log10(Math.max(v, 1e-9)) : v;        // data -> axis units
const ua = v => LOG ? Math.pow(10, v) : v;                        // axis units -> data
// running min/max of every line, so each frame's range is O(lines), not O(points)
for (const L of S.lines) {
  let lo = Infinity, hi = -Infinity; L.lo = []; L.hi = [];
  for (const v of L.y) { if (v != null && (!LOG || v > 0)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
                         L.lo.push(lo); L.hi.push(hi); }
}
const lineOf = Object.fromEntries(S.lines.map(L => [L.i, L]));
let t = N - 1, playing = false, speed = 1, last = null, axis = null, dirty = true, busy = false, sig = "";

function chartDiv() {
  return [...P.document.querySelectorAll(".js-plotly-plot")].find(d => d.layout && d.layout.meta === ID);
}
const shown = (gd, i) => { const v = gd.data[i] && gd.data[i].visible; return v === undefined || v === true; };
const at = (arr, k, f) => k >= N - 1 ? arr[N - 1] : arr[k] + (arr[k + 1] - arr[k]) * f;
function money(x) {
  const a = Math.abs(x), trim = s => s.includes(".") ? s.replace(/\.?0+$/, "") : s;
  if (a >= 1e6) return "$" + trim((x / 1e6).toFixed(2)) + "M";
  if (a >= 1e4) return "$" + trim((x / 1e3).toFixed(1)) + "k";
  return "$" + Math.round(x).toLocaleString("en-US");
}
const pct = v => { const c = (LOG ? v - 1 : v) * 100; return (c >= 0 ? "+" : "") +
                   Math.round(c).toLocaleString("en-US") + "%"; };

function render(gd, dt) {
  const k = Math.min(Math.floor(t), N - 1), f = k >= N - 1 ? 0 : t - k, tail = f > 1e-6;
  const xt = at(S.x, k, f), xs = S.x.slice(0, k + 1); if (tail) xs.push(xt);
  const idx = [], X = [], Y = [], CD = [], TX = [];
  const want = {1: [Infinity, -Infinity], 2: [Infinity, -Infinity]};
  for (const L of S.lines) {
    if (!shown(gd, L.i)) continue;
    const yt = at(L.y, k, f), ys = L.y.slice(0, k + 1); if (tail) ys.push(yt);
    idx.push(L.i); X.push(xs); Y.push(ys); TX.push(undefined);
    if (L.cd) { const c = L.cd.slice(0, k + 1); if (tail) c.push(at(L.cd, k, f)); CD.push(c); }
    else CD.push(undefined);
    const w = want[L.row];
    if (isFinite(L.lo[k])) { w[0] = Math.min(w[0], au(L.lo[k]), au(yt)); w[1] = Math.max(w[1], au(L.hi[k]), au(yt)); }
  }
  // value axes: what's visible so far, padded; eased so they glide instead of jumping
  const target = {};
  for (const row of [1, 2]) {
    let [lo, hi] = want[row];
    if (!isFinite(lo)) { lo = au(LOG ? 1 : 0); hi = lo + 1; }
    if (!LOG) lo = Math.min(lo, row === 1 ? 0 : 0);
    if (!LOG && row === 2) lo = 0;
    const span = Math.max(hi - lo, LOG ? 0.05 : Math.abs(hi) * 0.05 + 1e-9);
    target[row] = [lo - (row === 2 && !LOG ? 0 : 0.06 * span), hi + (row === 1 ? 0.24 : 0.12) * span];
  }
  const ease = dt == null || !axis ? 1 : 1 - Math.exp(-dt / 0.22);
  axis = axis || {1: target[1], 2: target[2]};
  for (const row of [1, 2]) axis[row] = axis[row].map((v, j) => v + (target[row][j] - v) * ease);
  const span = Math.max(xt - S.x[0], 365 * DAY), x0 = S.x[0] - span * 0.02, x1 = S.x[0] + span * 1.22;
  // line-end dots and values, nudged apart so they don't overprint
  for (const row of [1, 2]) {
    const tags = S.tags.filter(T => T.row === row && shown(gd, lineOf[T.line].i));
    const vals = tags.map(T => at(lineOf[T.line].y, k, f));
    const gap = (axis[row][1] - axis[row][0]) * 0.065, pos = vals.map(au);
    const order = pos.map((_, j) => j).sort((a, b) => pos[a] - pos[b]);
    for (let j = 1; j < order.length; j++) pos[order[j]] = Math.max(pos[order[j]], pos[order[j - 1]] + gap);
    tags.forEach((T, j) => {
      idx.push(T.dot, T.text); X.push([xt], [xt + span * 0.015]); Y.push([vals[j]], [ua(pos[j])]);
      CD.push(undefined, undefined); TX.push(undefined, [T.fmt === "pct" ? pct(vals[j]) : money(vals[j])]);
    });
  }
  idx.push(S.readout); X.push([x0 + span * 0.012]); Y.push([ua(axis[1][1])]); CD.push(undefined);
  TX.push([S.headlines[k]]);
  // Types restated every time: new x/y data makes Plotly re-guess axis types, and epoch-ms
  // numbers would otherwise turn the time axis into plain numbers (and log into linear).
  const yt = LOG ? "log" : "linear";
  const lay = {"xaxis.range": [x0, x1], "xaxis2.range": [x0, x1], "xaxis.type": "date", "xaxis2.type": "date",
               "yaxis.range": axis[1], "yaxis2.range": axis[2], "yaxis.type": yt, "yaxis2.type": yt};
  busy = true;
  return P.Plotly.update(gd, {x: X, y: Y, customdata: CD, text: TX}, lay, idx).finally(() => { busy = false; });
}

function paint() {
  const k = Math.min(Math.floor(t + 1e-9), N - 1);
  when.textContent = S.labels[k];
  scrub.value = t;
  scrub.style.setProperty("--p", (N > 1 ? 100 * t / (N - 1) : 0) + "%");
  const atEnd = t >= N - 1 - 1e-9;
  pp.innerHTML = playing ? ICON.pause : atEnd ? ICON.again : ICON.play;
  pp.setAttribute("aria-label", playing ? "Pause" : atEnd ? "Replay" : "Play");
}
function loop(now) {
  const dt = last == null ? 0 : Math.min((now - last) / 1000, 0.1);
  last = now;
  const gd = chartDiv();
  if (gd && P.Plotly) {
    if (playing) { t = Math.min(t + dt * RATE * speed, N - 1); if (t >= N - 1) playing = false; paint(); }
    const s2 = S.lines.map(L => shown(gd, L.i) ? 1 : 0).join("");
    if (s2 !== sig) { sig = s2; dirty = true; }
    // keep easing for a moment after stopping so the axes settle
    if (!busy && (playing || dirty || settling > 0)) { render(gd, dirty && !playing ? null : dt); dirty = false;
                                                     settling = playing ? 20 : settling - 1; }
  }
  requestAnimationFrame(loop);
}
let settling = 0;
function toggle() {
  if (playing) { playing = false; paint(); return; }
  if (t >= N - 1 - 1e-9) { t = 0; axis = null; dirty = true; }
  playing = true; paint();
}
pp.onclick = toggle;
scrub.oninput = () => { playing = false; t = +scrub.value; axis = null; dirty = true; paint(); };
document.querySelectorAll(".speed button").forEach(b => b.onclick = () => {
  speed = +b.dataset.s;
  document.querySelectorAll(".speed button").forEach(x => x.classList.toggle("on", x === b));
});
document.addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); toggle(); } });
paint(); requestAnimationFrame(loop);
</script></body></html>"""


def _player_html(chart_id: str, spec: dict) -> str:
    card, track = ("#262624", "#33332f") if DARK else ("#ffffff", "#e6e4dd")
    speeds = "".join(f'<button data-s="{mult:g}"{" class=on" if mult == 1 else ""}>{name}</button>'
                     for name, mult in SPEEDS.items())
    return (PLAYER_HTML.replace("__ID__", chart_id).replace("__SPEC__", json.dumps(spec, separators=(",", ":")))
            .replace("__LAST__", str(len(spec["x"]) - 1)).replace("__RATE__", str(MONTHS_PER_SEC))
            .replace("__SPEEDS__", speeds).replace("__INK__", INK_TEXT).replace("__ACCENT__", SERIES[0])
            .replace("__TRACK__", track).replace("__CARD__", card))


def _growth_animation(g: pd.DataFrame, a: str, b: str, lump: bool = True, log: bool = False,
                      chart_id: str = "growth-demo") -> tuple[go.Figure, dict]:
    """The replay chart (drawn at its end state) plus the spec its player bar animates:
    price change on top, account dollars below, values riding the line ends, a month/value
    readout top-left. The player (_player_html) finds the chart by `chart_id` (layout.meta)."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.38, 0.62], vertical_spacing=0.09,
                        subplot_titles=("Price change since the start", "What your account is worth"))
    holdings = [c for c in g.columns if c.startswith("chg:") and c[4:] != b]   # benchmark has its own line
    if len(holdings) < 2:                 # a single ticker is already the main line
        holdings = []
    show_each = len(holdings) <= 5
    # On a log axis the price panel plots growth multiples (1 + change), labelled as % change.
    plot = g.copy()
    pct_cols = [c for c in g.columns if c.endswith("_price_chg") or c.startswith("chg:")]
    if log:
        plot[pct_cols] = plot[pct_cols] + 1
    plot[pct_cols] = plot[pct_cols].round(5)
    money_cols = [c for c in plot.columns if c not in pct_cols]
    plot[money_cols] = plot[money_cols].round(2)
    # epoch ms (far smaller than date strings); via Timedelta so it's right whatever unit pandas stores
    ms = ((g.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)).astype("int64").tolist()
    lines = [  # (column, label, color, dash, row)
        *[(c, f"{c[4:]} price", SERIES[2 + i % 6], "solid", 1) for i, c in enumerate(holdings)],
        ("asset_price_chg", f"{a} price", SERIES[0], "solid", 1),
        ("bench_price_chg", f"{b} price", SERIES[1], "solid", 1),
        ("contributed", "Put in (your money)", NEUTRAL, "solid", 2),
        ("asset_dca", f"{a}, invested monthly", SERIES[0], "solid", 2),
        ("bench_dca", f"{b}, invested monthly", SERIES[1], "solid", 2),
        *([("asset_lump", f"{a}, all on day one", SERIES[0], "dot", 2),
           ("bench_lump", f"{b}, all on day one", SERIES[1], "dot", 2)] if lump else []),
    ]
    color_of = {c: col for c, _, col, *_ in lines}
    tagged = {1: ["asset_price_chg", "bench_price_chg"],                     # line ends that get a label
              2: ["asset_dca", "bench_dca", *(["asset_lump", "bench_lump"] if lump else []), "contributed"]}
    spec_lines, line_no = [], {}
    for col, label, color, dash, row in lines:
        put_in, each = col == "contributed", col.startswith("chg:")
        line_no[col] = len(fig.data)
        ys, cd = plot[col].tolist(), (g[col].round(4).tolist() if row == 1 else None)
        fig.add_scatter(x=ms, y=ys, customdata=cd, name=label, legendgroup=col, mode="lines", row=row, col=1,
                        opacity=0.55 if each else 1, visible=True if not each or show_each else "legendonly",
                        line=dict(color=color, width=1.5 if put_in or each else 2.2, dash=dash,
                                  shape="hv" if put_in else "linear"),
                        hovertemplate=f"{label}: " + ("%{customdata:+.1%}" if row == 1 else "%{y:$,.0f}")
                                      + "<extra></extra>")
        spec_lines.append({"i": line_no[col], "row": row, "y": ys, "cd": cd})
    # A dot on each tagged line end + its value beside it, in the line's legend group, so
    # clicking the line's legend name hides its label too.
    spec_tags = []
    for row in (1, 2):
        for c in tagged[row]:
            dot = len(fig.data)
            fig.add_scatter(x=[], y=[], mode="markers", row=row, col=1, legendgroup=c, showlegend=False,
                            hoverinfo="skip", marker=dict(size=7, color=color_of[c], line=dict(width=0)))
            fig.add_scatter(x=[], y=[], mode="text", row=row, col=1, legendgroup=c, showlegend=False,
                            hoverinfo="skip", textposition="middle right", cliponaxis=False,
                            textfont=dict(size=12, color=color_of[c]))
            spec_tags.append({"line": line_no[c], "dot": dot, "text": dot + 1, "row": row,
                              "fmt": "pct" if row == 1 else "money"})
    readout = len(fig.data)
    fig.add_scatter(x=[], y=[], mode="text", row=1, col=1, showlegend=False, hoverinfo="skip",
                    textposition="bottom right", cliponaxis=False, textfont=dict(size=14, color=INK_TEXT))

    if log:
        p_vals = plot[["asset_price_chg", "bench_price_chg", *holdings]].to_numpy()
        d_vals = plot[tagged[2]].to_numpy()
        fig.update_yaxes(type="log", row=1, col=1, **dict(zip(("tickvals", "ticktext"), _log_ticks(
            float(p_vals[p_vals > 0].min()) * 0.8, float(p_vals.max()) * 1.5, _pct_tick, offset=1.0))))
        fig.update_yaxes(type="log", row=2, col=1, **dict(zip(("tickvals", "ticktext"), _log_ticks(
            float(d_vals[d_vals > 0].min()) * 0.8, float(d_vals.max()) * 1.5, _short_money))))
        fig.add_hline(y=1, line=dict(color=NEUTRAL, width=1), row=1, col=1)
    else:
        fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1), row=1, col=1)
    fig.update_layout(hovermode="x unified", title_text="", meta=chart_id)
    style(fig, height=700)
    if not log:                            # after style(), which resets tick formats
        fig.update_yaxes(tickformat="+,.0%", row=1, col=1)
        fig.update_yaxes(tickformat="$,.0f", row=2, col=1)
    fig.update_layout(legend=dict(y=-0.06), margin=dict(t=30, b=20))
    fig.update_xaxes(type="date")
    if log:
        fig.update_yaxes(tickformat=None)

    def headline(r) -> str:
        return (f"<b>{r.name:%b %Y}</b>   put in {money(r['contributed'])}   ·   {a} {money(r['asset_dca'])}"
                f"   ·   {b} {money(r['bench_dca'])}")

    spec = {"x": ms, "labels": [f"{d:%b %Y}" for d in g.index],
            "headlines": [headline(r) for _, r in g.iterrows()],
            "log": log, "lines": spec_lines, "tags": spec_tags, "readout": readout}
    return fig, spec


def _pick_holdings(vals: pd.Series) -> pd.Series | None:
    """Let the viewer switch holdings in or out of the replay. Shares shown are of today's
    value; the picked ones are scaled back up to 100%."""
    order = vals.sort_values(ascending=False)
    share = order / order.sum()
    picked = st.multiselect(
        "Holdings in the replay", list(order.index), default=list(order.index),
        format_func=lambda t: f"{t} · {share[t]:.0%}",
        key="demo_pick_" + "_".join(sorted(order.index)),        # fresh picker when the list changes
        help="Remove a holding to see the replay without it. The rest are scaled back up to 100%.")
    if not picked:
        st.info("Pick at least one holding to replay.")
        return None
    return order[picked]


def demo_holdings_mix(bench: str, start: pd.Timestamp, offline: bool):
    """Today's holdings mix as weights by price symbol, plus their prices from `start`.
    Holdings with no price history at the start are left out and named on screen, with
    the start date that would include them. Returns None when nothing usable is left."""
    snap, _, _ = read_holdings()
    vals = pd.Series({V._price_symbol(p.instrument): p.value for p in snap.positions.values()})
    vals = vals[vals > 0].groupby(level=0).sum()
    if vals.empty:
        st.info("Your holdings file has no positions to replay. Switch to **One ticker** above.")
        return None
    if offline:
        vals = _pick_holdings(vals)
        return None if vals is None else (vals / vals.sum(), None)
    px, missing = cached_holdings_prices(tuple(vals.index), bench, f"{start:%Y-%m-%d}")
    first = px.apply(lambda c: c.first_valid_index())
    late = {t: first[t] for t in vals.index if t in px.columns and first[t] is not None
            and first[t] > start + pd.Timedelta(days=31)}
    out = sorted((set(missing) & set(vals.index)) | {t for t in vals.index if t not in px.columns})
    keep = vals.drop(list(late) + out, errors="ignore")
    if keep.empty:
        st.info("None of your holdings have prices back to this start date. Try a later start.")
        return None
    left_share = 1 - keep.sum() / vals.sum()              # unpriced only, not ones the viewer removed
    keep = _pick_holdings(keep)
    if keep is None:
        return None
    w = keep / keep.sum()
    st.caption("Your mix today, replayed from the start date: " + " · ".join(
        f"**{t}** {x:.0%}" for t, x in w.sort_values(ascending=False).items())
        + ". Uses today's split for every buy, not what you actually bought when; cash isn't included. "
          "This flatters the past: what's big in your account today is often big because it already grew.")
    if late or out:
        bits = [f"{t} (trading since {d:%b %Y})" for t, d in sorted(late.items(), key=lambda kv: kv[1])]
        bits += [f"{t} (no price data)" for t in out]
        latest_ok = pd.Timestamp.today() - pd.Timedelta(days=90)          # the Start picker's limit
        need = max(late.values()) if late else None
        hint = ("" if need is None else f" Start on {need:%b %Y} or later to include them all."
                if need <= latest_ok else " The newest is too recent to replay yet.")
        st.caption(f"Left out, {left_share:.0%} of your holdings by value: {', '.join(bits)}. "
                   f"The rest is scaled up to 100%.{hint}")
    return w, px


def demo_tab() -> None:
    st.caption("Replays history month by month: how the price moved against a benchmark, what you put in, "
               "what regular investing compounded into, and what the same total would have done if "
               "invested all on day one. Past data, not a forecast or advice.")
    with st.container(border=True):
        mode = st.radio("Invest in", ["My holdings", "One ticker"], horizontal=True, key="demo_mode",
                        help="My holdings: each dollar is split the way your holdings file is split today.")
        c1, c2, c3, c4, c5 = st.columns(5)
        asset = (c1.text_input("Ticker", "QQQ", key="demo_asset").strip().upper() if mode == "One ticker"
                 else "Your holdings")
        bench = c2.text_input("Benchmark", "SPY", key="demo_bench").strip().upper()
        start = c3.date_input("Start", pd.Timestamp("2015-01-01"), min_value=pd.Timestamp("1995-01-01"),
                              max_value=pd.Timestamp.today() - pd.Timedelta(days=90), key="demo_start")
        initial = c4.number_input("Starting amount ($)", 0.0, 1e8, 1000.0, 100.0, key="demo_initial")
        monthly = c5.number_input("Then each month ($)", 0.0, 1e7, 200.0, 25.0, key="demo_monthly")
        o1, o2, o3 = st.columns([1.2, 1, 1])
        log = o3.segmented_control("Value axis", ["Linear", "Log"], default="Linear", key="demo_scale_v2",
                                   help="Both follow the replay as it grows. Log: every doubling takes the same "
                                        "height, so $1k → $2k looks as big as $100k → $200k.")
        show_lump = o1.toggle("Show all-on-day-one lines", value=True, key="demo_lump",
                              help="The lump sum starts with the whole total invested, so early on it sets "
                                   "the scale. Turn off to let the monthly-investing race fill the chart.")
        offline = o2.toggle("Use offline sample data", value=False, key="demo_offline",
                            help="Made-up prices (no download) for trying the demo without internet.")
    if not asset or not bench or asset == bench:
        st.info("Pick two different tickers.")
        return
    mix, hold_px = asset, None                           # what growth_demo invests in
    if mode == "My holdings":
        try:
            got = demo_holdings_mix(bench, pd.Timestamp(start), offline)
        except ConfigError as e:
            st.info(f"{e} Or switch to **One ticker** above.")
            return
        except (DataError, ValueError) as e:
            st.error(str(e))
            return
        if got is None:
            return
        mix, hold_px = got
    if initial + monthly <= 0:
        st.info("Put in a starting amount or a monthly amount.")
        return
    try:
        tickers = list(dict.fromkeys([*(mix.index if isinstance(mix, pd.Series) else [mix]), bench]))
        if offline:
            px = synthetic_prices(len(tickers), n_days=252 * 10, seed=7, start=str(start))
            px.columns = tickers
        elif isinstance(mix, pd.Series):
            px = hold_px
        else:
            px = load_prices(tuple(tickers), str(start), 0)
        g = V.growth_demo(px, mix, bench, initial=initial, monthly=monthly)
    except (DataError, ImportError, ValueError) as e:
        st.error(str(e))
        return

    end, total = g.iloc[-1], g.attrs["total"]
    t1, t2, t3, t4 = st.columns(4)
    tile(t1, "You put in", money(total), help=f"{money(initial)} to start + {money(monthly)} × "
                                              f"{round((total - initial) / monthly) if monthly else 0} months")
    for t, col, tk in [(t2, "asset_dca", asset), (t3, "bench_dca", bench)]:
        tile(t, f"{tk}, invested monthly", money(end[col]), delta=f"{end[col] / total - 1:+.0%} on your money")
    lump_gap = end["asset_lump"] - end["asset_dca"]
    tile(t4, f"{asset}, all on day one", money(end["asset_lump"]),
         delta=f"{'+' if lump_gap >= 0 else '−'}{money(abs(lump_gap))} vs monthly",
         help="The same total, invested on the first day instead of spread out. Usually ahead when "
              "prices rose, because every dollar had longer to compound.")

    flags = f"{show_lump}{log}".encode()
    chart_id = "growth-" + hashlib.md5(pd.util.hash_pandas_object(g).values.tobytes() + flags).hexdigest()[:10]
    with st.container(border=True):
        fig, spec = _growth_animation(g, asset, bench, lump=show_lump, log=log == "Log", chart_id=chart_id)
        st.plotly_chart(fig, width="stretch", theme="streamlit", config={"displayModeBar": False})
        st.iframe(_player_html(chart_id, spec), height=60)
    st.caption("Change speed any time, even mid-replay; drag the bar to jump to a month; space plays and "
               "pauses. Click a name in the legend to hide or show its line.")

    years = (g.index[-1] - g.index[0]).days / 365.25
    a_in = "your holdings" if mode == "My holdings" else asset      # mid-sentence name
    better = asset if end["asset_dca"] >= end["bench_dca"] else bench
    with st.container(border=True):
        st.markdown(
            f"- **Price:** {asset} {end['asset_price_chg']:+.0%} vs {bench} {end['bench_price_chg']:+.0%} "
            f"over {years:.1f} years.\n"
            f"- **Compounding:** you put in {money(total)}; investing monthly turned it into "
            f"{money(end['asset_dca'])} in {a_in} and {money(end['bench_dca'])} in {bench}. "
            f"{better} came out ahead by {money(abs(end['asset_dca'] - end['bench_dca']))}.\n"
            f"- **Lump sum vs monthly:** all on day one would have ended at {money(end['asset_lump'])} in "
            f"{a_in} ({'+' if lump_gap >= 0 else '−'}{money(abs(lump_gap))}) and {money(end['bench_lump'])} "
            f"in {bench} ({'+' if end['bench_lump'] >= end['bench_dca'] else '−'}"
            f"{money(abs(end['bench_lump'] - end['bench_dca']))}). Lump sum assumes you had the whole "
            f"{money(total)} on day one; monthly investing is what most people can actually do.")

    # Tax lots are per security: offer the benchmark, or each holding at its share of every buy.
    w = g.attrs["weights"].sort_values(ascending=False)
    choices = {t if len(w) == 1 else f"{t} ({wt:.0%} of each buy)": (t, initial * wt, monthly * wt)
               for t, wt in w.items()}
    choices[bench if len(w) == 1 else f"{bench} (benchmark, all of each buy)"] = (bench, initial, monthly)
    withdraw_section(px, choices)


def _tax_curve(w: dict, fraction: float) -> go.Figure:
    c = w["curve"].assign(pulled=lambda d: d["fraction"] * w["value"])
    fig = go.Figure()
    for col, label, color, dash in [("fifo", "Oldest lots first (broker default)", NEUTRAL, "dot"),
                                    ("tax_aware", "Cheapest-tax lots first", SERIES[0], "solid")]:
        fig.add_scatter(x=c["pulled"], y=c[col], name=label, mode="lines",
                        line=dict(color=color, width=2.2, dash=dash),
                        hovertemplate=f"{label}: %{{y:$,.0f}} tax<extra></extra>")
    fig.add_vline(x=fraction * w["value"], line=dict(color=SERIES[1], width=1.5, dash="dash"),
                  annotation_text=f"take out {fraction:.0%}", annotation_position="top left")
    style(fig, height=320, money_y=True)
    fig.update_layout(title_text="Tax owed vs how much you take out", hovermode="x unified")
    fig.update_xaxes(tickformat="$,.0f", title_text="Amount taken out")
    return fig


def withdraw_section(px: pd.DataFrame, choices: dict[str, tuple[str, float, float]]) -> None:
    """`choices` maps a label to (price column, starting amount, monthly amount)."""
    st.subheader("Taking money out: what you'd keep after tax")
    st.caption("Every monthly buy is its own tax lot with its own cost and date. **Emergency** sells "
               "everything today. **Efficient** raises most of it by selling the lots that cost the "
               "least tax first (losers to offset gains, then long-held lots), and leaves the "
               "expensive-to-sell lots invested. Assumes a taxable brokerage account and US-style "
               "rules; rough numbers, not tax advice.")
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.2, 1, 1, 1, 1.6])
        label = c1.selectbox("Account in", list(choices), key="wd_account",
                             help="Tax lots are tracked per security. For your holdings, each one is "
                                  "shown at its share of every monthly buy.")
        which, initial, monthly = choices[label]
        ordinary = c2.number_input("Income tax rate", 0.0, 0.6, 0.24, 0.01, format="%.2f", key="wd_ord",
                                   help="Your federal bracket. Gains on lots held a year or less are taxed at this.")
        lt = c3.number_input("Long-term gains rate", 0.0, 0.3, 0.15, 0.01, format="%.2f", key="wd_lt",
                             help="Federal rate on lots held over a year: 0%, 15% or 20% for most people.")
        state = c4.number_input("State tax rate", 0.0, 0.15, 0.05, 0.005, format="%.3f", key="wd_state")
        fraction = c5.slider("Efficient: take out", 5, 100, 85, 5, format="%d%%", key="wd_frac",
                             help="Share of the account to raise in the efficient plan.") / 100
    rates = V.TaxRates(ordinary=ordinary, long_term=lt, state=state)
    w = V.withdraw_analysis(px[which], initial=initial, monthly=monthly, rates=rates, fraction=fraction)
    em, ef, ff = w["emergency"], w["efficient"], w["fifo_same"]

    t1, t2, t3, t4 = st.columns(4)
    tile(t1, f"{which} account today", money(w["value"]),
         delta=f"{money(w['value'] - w['basis'])} gain on {money(w['basis'])} put in", delta_color="off")
    tile(t2, "Emergency: cash in hand", money(em["cash"]),
         delta=f"-{money(em['tax'])} tax ({em['tax'] / max(em['proceeds'], 1):.1%})",
         delta_color="normal" if em["tax"] > 0 else "off",
         help="Sell every lot today. Short-term gains taxed as income, long-term at the gains rate, "
              "losses netted against gains.")
    tile(t3, f"Efficient: take out {fraction:.0%}", money(ef["cash"]),
         delta=f"-{money(ef['tax'])} tax ({ef['tax'] / max(ef['proceeds'], 1):.1%})",
         delta_color="normal" if ef["tax"] > 0 else "off",
         help=f"Cash in hand from raising {money(ef['proceeds'])} with the cheapest-tax lots. "
              f"{money(w['value'] - ef['proceeds'])} stays invested.")
    saved = ff["tax"] - ef["tax"]
    tile(t4, "Tax saved by picking lots", money(saved),
         delta=f"vs selling oldest first ({money(ff['tax'])} tax)", delta_color="off",
         help="Same amount taken out, but your broker's default (first in, first out) sells the oldest, "
              "most-grown lots first. Choose 'specific lot' when you place the sale to get this.")

    chart(_tax_curve(w, fraction))

    per_dollar_em = em["tax"] / max(em["proceeds"], 1)
    per_dollar_ef = ef["tax"] / max(ef["proceeds"], 1)
    left_tax = em["tax"] - ef["tax"]
    notes = [
        f"- **Emergency:** selling all {money(em['proceeds'])} costs {money(em['tax'])} "
        f"({per_dollar_em:.1%} of it), leaving **{money(em['cash'])}** in hand.",
        f"- **Efficient:** taking out {fraction:.0%} ({money(ef['proceeds'])}) costs {money(ef['tax'])} "
        f"({per_dollar_ef:.1%}), leaving **{money(ef['cash'])}** in hand and "
        f"{money(w['value'] - ef['proceeds'])} still invested. The lots left behind would cost about "
        f"{money(max(left_tax, 0))} more tax to sell, which is why they're last.",
    ]
    if ef["loss_deducted"] > 0:
        notes.append(f"- **Losses used:** the sale nets to a loss; {money(ef['loss_deducted'])} comes off "
                     f"your other income (about {money(ef['deduction_value'])} back at filing)"
                     + (f", and {money(ef['loss_carryforward'])} carries to next year." if
                        ef["loss_carryforward"] > 0 else "."))
    if w["soon_long_saving"] > 1:
        notes.append(f"- **Waiting helps:** {money(w['soon_long_gain'])} of short-term gain turns long-term "
                     f"within 90 days, which would save about {money(w['soon_long_saving'])} if you can wait.")
    notes.append("- **Wash sales:** selling at a loss doesn't count if you buy the same fund within 30 "
                 "days before or after, so pause the monthly buys around a loss sale.")
    with st.container(border=True):
        st.markdown("\n".join(notes))

    with st.expander("Which lots each plan sells"):
        lots = w["lots"].copy()
        sold = dict(ef["lots"])
        lots["efficient sells"] = [sold.get(i, 0.0) for i in lots.index]
        st.dataframe(
            lots[["bought", "cost", "value", "gain", "term", "tax_per_dollar", "efficient sells"]]
            .rename(columns={"tax_per_dollar": "tax per $ sold"}),
            column_config={
                "bought": st.column_config.DateColumn("Bought", format="MMM YYYY"),
                "cost": st.column_config.NumberColumn("Cost", format="$%.0f"),
                "value": st.column_config.NumberColumn("Worth now", format="$%.0f"),
                "gain": st.column_config.NumberColumn("Gain", format="$%.0f"),
                "term": st.column_config.TextColumn("Held"),
                "tax per $ sold": st.column_config.NumberColumn(format="percent"),
                "efficient sells": st.column_config.ProgressColumn("Efficient sells", format="percent",
                                                                   min_value=0, max_value=1),
            }, hide_index=True, width="stretch")


# ---------------------------------------------------------------- what-if (hypothetical holdings)

REAL, DRAFT = "My holdings", "Draft"
WI_COLS = ["symbol", "type", "quantity"]
WI_STATS = {   # key -> (label, formatter, higher is better? None = neither)
    "total value": ("Total value", money, None),
    "annual return": ("Yearly return", lambda v: f"{v:.1%}", True),
    "annual vol": ("Volatility", lambda v: f"{v:.1%}", False),
    "sharpe": ("Sharpe ratio", lambda v: f"{v:.2f}", True),
    "sortino": ("Sortino ratio", lambda v: f"{v:.2f}", True),
    "max drawdown": ("Worst drop", lambda v: f"{v:.1%}", True),
    "beta": ("Beta", lambda v: f"{v:.2f}", None),
    "alpha": ("Alpha", lambda v: f"{v:+.1%}", True),
    "tracking error": ("Tracking error", lambda v: f"{v:.1%}", None),
    "var_1d": ("Bad day (95% VaR)", lambda v: f"{v:.2%}", False),
    "effective bets": ("Effective bets", lambda v: f"{v:.1f}", True),
}


def _wi_load(rows: list[dict], cash: float, name: str = "") -> None:
    """Put rows in the editor. Bumping the version gives the editor a fresh key, so it
    shows the new rows instead of keeping its own edits of the old ones."""
    ss = st.session_state
    ss.wi_base = pd.DataFrame(rows, columns=WI_COLS)
    ss.wi_cash, ss.wi_name = float(cash), name
    ss.wi_ver = ss.get("wi_ver", 0) + 1


def _wi_price_fn(real):
    """Price shares like the rest of the dashboard: your holdings file's own prices
    (live quotes, or its `prices:` overrides) where it has them, live quotes otherwise."""
    known = real.prices if real else {}

    def price(instruments):
        out = {i.key: known[i.key] for i in instruments if known.get(i.key)}
        rest = [i for i in instruments if i.key not in out]
        if rest:
            try:
                out.update(_quote_prices(rest))
            except Exception:          # offline / yfinance missing: unpriced rows are reported, not fatal
                pass
        return out
    return price


def _wi_color(name: str, order: list[str]) -> str:
    if name == REAL:
        return SERIES[0]
    if name == DRAFT:
        return SERIES[1]
    return SERIES[2 + order.index(name) % (len(SERIES) - 2)]


def whatif_tab() -> None:
    ss = st.session_state
    if "wi_scen" not in ss:
        try:
            ss.wi_scen = V.load_scenarios()
        except Exception as e:      # malformed file: start fresh rather than break the tab
            st.warning(f"Could not read `{V.SCENARIO_FILE}`: {e}")
            ss.wi_scen = {}
    try:
        real, _, _ = read_holdings()
    except Exception:
        real = None
    if "wi_base" not in ss or list(ss.wi_base.columns) != WI_COLS:     # also resets a draft from before shares
        _wi_load(V.snapshot_rows(real) if real else [], real.cash if real else 0.0)
    price_fn = _wi_price_fn(real)

    st.caption("Build hypothetical portfolios and compare them with your real holdings on the same history. "
               "Enter shares; they're priced at the latest quote (delayed about 15 minutes). "
               + ("Saved in this browser only; your" if WEB else
                  f"Saved to `{V.SCENARIO_FILE}` on this computer; your")
               + " holdings file is never touched and nothing is traded.")

    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown("##### Start from")
        b1, b2 = st.columns(2)
        if b1.button("My holdings", width="stretch", disabled=real is None,
                     help="Copy today's holdings and cash, then change what you like."):
            _wi_load(V.snapshot_rows(real), real.cash)
            st.rerun()
        if b2.button("Blank", width="stretch"):
            _wi_load([], 0.0)
            st.rerun()
        if ss.wi_scen:
            pick = st.selectbox("Saved scenario", list(ss.wi_scen), index=None, placeholder="Open a saved one…")
            if pick and st.button(f"Open “{pick}”", width="stretch"):
                s = ss.wi_scen[pick]
                _wi_load(s["positions"], s["cash"], pick)
                st.rerun()

    ver = ss.wi_ver
    with left:
        st.markdown("##### Draft" + (f" (from “{ss.wi_name}”)" if ss.wi_name else ""))
        edited = st.data_editor(
            ss.wi_base, key=f"wi_ed_{ver}", num_rows="dynamic", hide_index=True, width="stretch",
            column_config={
                "symbol": st.column_config.TextColumn("Symbol", required=True,
                                                      help="Ticker as Yahoo Finance knows it, e.g. VTI or BRK.B."),
                "type": st.column_config.SelectboxColumn("Type", options=list(V.SCENARIO_TYPES),
                                                         default="Stock / ETF", required=True),
                "quantity": st.column_config.NumberColumn("Shares", min_value=0.0, step=0.0001, format="plain",
                                                          required=True, help="Fractional shares are fine."),
            })
        cash = st.number_input("Cash", min_value=0.0, value=float(ss.wi_cash), step=100.0, format="%.2f",
                               key=f"wi_cash_{ver}")
    draft_rows = [r for r in edited.to_dict("records") if r.get("symbol") and (r.get("quantity") or 0) > 0]
    draft = V.scenario_snapshot(draft_rows, cash, price_fn)
    invested = sum(p.value for p in draft.positions.values())
    with left:
        if draft.positions:
            priced = pd.DataFrame([{"symbol": p.instrument.symbol, "shares": p.quantity,
                                    "price": p.price or np.nan, "value $": p.value or np.nan,
                                    "weight": p.value / invested if invested else np.nan}
                                   for p in draft.positions.values()])
            with st.expander(f"Priced: {money(invested)} invested + {money(draft.cash)} cash = "
                             f"{money(invested + draft.cash)}"):
                st.dataframe(priced.style.format({"shares": "{:,.4f}", "price": "${:,.2f}", "value $": "${:,.2f}",
                                                  "weight": "{:.1%}"}, na_rep="no price"),
                             hide_index=True, width="stretch")
        unpriced = [p.instrument.symbol for p in draft.positions.values() if not p.price]
        if unpriced:
            st.warning(f"No current price for {', '.join(unpriced)}: check the symbol. Left out of the numbers.")
        st.caption("Add a row at the bottom; select rows to delete them.")

    with right:
        st.markdown("##### Save draft")
        nm = st.text_input("Name", value=ss.wi_name, key=f"wi_nm_{ver}", placeholder="e.g. Add bonds",
                           label_visibility="collapsed").strip()
        s1, s2 = st.columns(2)
        if s1.button("Save", type="primary", width="stretch", disabled=not nm or not draft.positions):
            ss.wi_scen[nm] = {"cash": draft.cash, "positions": [{k: r[k] for k in WI_COLS} for r in draft_rows]}
            V.save_scenarios(ss.wi_scen)
            ss.wi_name = nm
            st.toast(f"Saved “{nm}”")
            st.rerun()                     # so the saved-scenario picker above lists it
        if s2.button("Delete", width="stretch", disabled=nm not in ss.wi_scen):
            del ss.wi_scen[nm]
            V.save_scenarios(ss.wi_scen)
            st.toast(f"Deleted “{nm}”")
            st.rerun()

    st.divider()
    saved = list(ss.wi_scen)
    options = ([REAL] if real else []) + [DRAFT] + saved
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1], vertical_alignment="bottom")
    chosen = c1.multiselect("Compare", options, default=[o for o in (REAL, DRAFT) if o in options],
                            help="Draft is what's in the editor right now, saved or not.")
    bench = c2.text_input("Benchmark", "SPY", key="wi_bench").strip().upper() or "SPY"
    years = c3.selectbox("Measure over", [1, 2, 3, 5, 10, 15, 20, 0], index=2, key="wi_years",
                         format_func=lambda y: f"{y} years" if y else "Max",
                         help="Max goes back as far as every holding in a portfolio has prices.")
    with_cash = c4.toggle("Count cash", value=True, key="wi_with_cash",
                          help="On: cash is a zero-risk holding, so it calms every number. Off: invested dollars only.")

    snaps = {}
    for n in chosen:
        if n == REAL:
            snaps[n] = real
        elif n == DRAFT:
            snaps[n] = draft
        else:
            snaps[n] = V.scenario_snapshot(ss.wi_scen[n]["positions"], ss.wi_scen[n]["cash"], price_fn)
    snaps = {n: s for n, s in snaps.items() if s.positions}
    if not snaps:
        st.info("Add at least one holding to the draft, or pick a portfolio to compare.")
        return

    symbols = sorted({sym for s in snaps.values() for sym in V.holdings_symbols(s)})
    start = f"{pd.Timestamp.today().year - years - 1}-01-01" if years else "1990-01-01"
    try:
        prices, missing = cached_holdings_prices(tuple(symbols), bench, start)
        cmp = V.compare_scenarios(snaps, prices, benchmark=bench, lookback=252 * (years or 40),
                                  include_cash=with_cash)
    except (DataError, ImportError, ValueError) as e:
        st.error(str(e))
        return
    if missing:
        st.warning(f"No price history for {', '.join(missing)}: check the spelling. Those rows are left out.")
    for n, why in cmp.failed.items():
        st.warning(f"{n}: {why}")
    if not cmp.risks:
        return
    names = list(cmp.risks)
    color = {n: _wi_color(n, saved) for n in names}

    # Headline: first non-real portfolio vs. the real one
    base = REAL if REAL in names else None
    others = [n for n in names if n != base]
    if base and others:
        if len(others) > 1:
            h1, h2 = st.columns([1, 2], vertical_alignment="bottom")
            focus = h1.selectbox("Highlight", others, key="wi_focus", label_visibility="collapsed")
            h2.markdown(f"##### vs. {base}")
        else:
            focus = others[0]
            st.markdown(f"##### {focus} vs. {base}")
        a, b = cmp.stats.loc[focus], cmp.stats.loc[base]
        cols = st.columns(6)
        for col, k in zip(cols, ["annual return", "annual vol", "sharpe", "max drawdown", "beta", "effective bets"]):
            label, fmt, better = WI_STATS[k]
            d = a[k] - b[k]
            dtxt = (f"{d:+.2f}" if k in ("sharpe", "beta", "effective bets") else f"{d * 100:+.1f} pts")
            if dtxt.lstrip("+-").startswith(("0.00", "0.0 ")):
                dtxt = None              # rounds to zero: no arrow
            tile(col, label, fmt(a[k]), delta=dtxt,
                 delta_color="off" if better is None else ("normal" if better else "inverse"),
                 help=f"{base}: {fmt(b[k])}")

    tbl = pd.DataFrame({WI_STATS[k][0]: [WI_STATS[k][1](cmp.stats.loc[n, k]) if pd.notna(cmp.stats.loc[n, k]) else "—"
                                         for n in names] for k in cmp.stats.columns}, index=names).T
    tbl.index.name = f"vs. {bench}"
    st.dataframe(tbl, width="stretch", height=35 * (len(tbl) + 1) + 3)     # every row, no inner scroll
    windows = {n: (hr.stats["start"], hr.stats["end"]) for n, hr in cmp.risks.items()}
    note = ("Each is measured on daily returns with its weights held fixed, back to the youngest holding's "
            "first price. ")
    if len(set(windows.values())) > 1:
        note += "Windows differ: " + "; ".join(f"{n} from {s:%b %Y}" for n, (s, _) in windows.items()) + ". "
    short = {n: v for n, v in cmp.limited_by.items()
             if not years or v[1] > pd.Timestamp.today() - pd.DateOffset(years=years) + pd.Timedelta(days=30)}
    if short:
        note += ("Starts where the youngest holding's prices start: " if not years else
                 "Shorter than you picked, because of the youngest holding: ") + "; ".join(
            f"{n}: {sym}, from {d:%b %Y}" for n, (sym, d) in short.items()) + ". "
    st.caption(note + "Effective bets = how many equally risky holdings the risk is really spread over. "
               "Past behaviour, not a forecast.")

    left, right = st.columns(2)
    g = cmp.growth
    fig = go.Figure()
    fig.add_scatter(x=g.index, y=g[bench], name=bench, mode="lines", line=dict(width=1.5, color=NEUTRAL, dash="dot"),
                    hovertemplate=f"{bench}: %{{y:$.2f}}<extra></extra>")
    for n in names:
        fig.add_scatter(x=g.index, y=g[n], name=n, mode="lines", line=dict(width=2, color=color[n]),
                        hovertemplate=f"{n}: %{{y:$.2f}}<extra></extra>")
    log = float(g.max().max()) / max(float(g.min().min()), 1e-9) > 5    # big growth: equal height per doubling
    fig.update_layout(title="Growth of $1, same start for all" + (" (log scale)" if log else ""),
                      hovermode="x unified")
    style(fig, height=380).update_yaxes(tickprefix="$")
    if log:
        lo, hi = float(g.min().min()), float(g.max().max())
        ticks = [m * 10 ** e for e in range(-1, 6) for m in (1, 2, 5) if lo / 1.5 <= m * 10 ** e <= hi * 1.5]
        fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"${t:,g}" for t in ticks], tickprefix="")
    chart(fig, left)

    s = cmp.stats
    fig = go.Figure()
    for n in names:
        fig.add_scatter(x=[s.loc[n, "annual vol"]], y=[s.loc[n, "annual return"]], mode="markers+text", name=n,
                        text=[n], textposition="top center", textfont=dict(size=11), showlegend=False,
                        marker=dict(size=13, color=color[n], line=dict(width=2, color=PAGE)),
                        hovertemplate=f"{n}<br>Volatility %{{x:.1%}}<br>Yearly return %{{y:.1%}}<extra></extra>")
    hr0 = next(iter(cmp.risks.values()))
    fig.add_scatter(x=[hr0.stats["benchmark vol"]], y=[hr0.stats["benchmark return"]], mode="markers+text",
                    text=[bench], textposition="top center", textfont=dict(size=11), showlegend=False,
                    marker=dict(size=10, color=NEUTRAL, symbol="diamond"),
                    hovertemplate=f"{bench}<br>Volatility %{{x:.1%}}<br>Yearly return %{{y:.1%}}<extra></extra>")
    fig.update_layout(title="Return vs. volatility (up and to the left is better)")
    style(fig, pct_y=True, height=380)
    fig.update_xaxes(title_text="Volatility", tickformat=".0%", showgrid=True)
    chart(fig, right)

    w = cmp.weights
    fig = go.Figure()
    for n in names:
        fig.add_bar(x=w.index, y=w[n], name=n, marker_color=color[n],
                    hovertemplate=f"{n} · %{{x}}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title="Share of dollars by holding", barmode="group", bargap=0.3, bargroupgap=0.06)
    chart(style(fig, pct_y=True, height=360))

    with st.expander("Per-holding risk for each portfolio"):
        for n in names:
            st.markdown(f"**{n}**")
            t = cmp.risks[n].table
            st.dataframe(t.style.format({"value $": "${:,.2f}", "weight": "{:.1%}", "annual vol": "{:.1%}",
                                         f"beta to {bench}": "{:.2f}", f"corr to {bench}": "{:.2f}",
                                         "risk share": "{:.1%}"}, na_rep="—"), hide_index=True, width="stretch")


# ---------------------------------------------------------------- predictions tab

@st.cache_data(show_spinner="Listing every company in the universe…", ttl=6 * 3600)
def cached_universe(name: str) -> pd.DataFrame:
    from portfolio_engine import market as M
    return M.universe(name)


@st.cache_data(show_spinner="Downloading 5 years of prices for every company (about 20–40 s)…", ttl=6 * 3600)
def cached_universe_prices(symbols: tuple[str, ...]) -> pd.DataFrame:
    from portfolio_engine import market as M
    return M.chunked_history(list(symbols), "5y")


@st.cache_data(show_spinner="Ranking every stock and checking past accuracy…", ttl=6 * 3600)
def cached_predictions(prices: pd.DataFrame, universe: pd.DataFrame, weights: tuple, horizon: int):
    return V.prediction_rows(prices, universe, dict(weights), horizon)


def predictions_tab() -> None:
    from portfolio_engine import market as M
    st.markdown("#### Rank every stock on the alpha signals")
    st.caption("Scores each company against all the others on price signals, then checks how well that "
               "ranking has predicted the next month on these same stocks. Research output, not advice: "
               "a forecast here is a return *relative to the other stocks*, not a prediction that a stock will rise.")
    c1, c2, c3 = st.columns([2, 3, 1], vertical_alignment="bottom")
    uni_name = c1.selectbox("Universe", list(M.UNIVERSES), index=1, key="pred_universe",
                            format_func={"sp500": "S&P 500 (~500 stocks)", "sp1500": "S&P 1500 (~1,500 stocks)"}.get,
                            help="S&P 1500 adds mid and small caps to the S&P 500.")
    sigs = c2.multiselect("Signals (equal weight)", list(SIGNAL_NAME), default=["momentum"],
                          format_func=lambda k: SIGNAL_NAME[k], key="pred_signals")
    horizon = c3.selectbox("Horizon", [5, 21, 63], index=1, key="pred_horizon",
                           format_func=lambda d: {5: "1 week", 21: "1 month", 63: "3 months"}[d])
    if not sigs:
        st.info("Pick at least one signal.")
        return
    if not st.session_state.get("pred_run"):
        st.caption("Scoring ~1,500 stocks downloads 5 years of prices for each, so it runs only when you ask.")
        if st.button("Score the universe", type="primary", key="pred_go"):
            st.session_state["pred_run"] = True
            st.rerun()
        return

    try:
        uni = cached_universe(uni_name)
        px = cached_universe_prices(tuple(uni["symbol"]))
    except Exception as e:
        st.error(f"Could not load the universe: {e}")
        return
    table, info = cached_predictions(px, uni, tuple((s, 1.0) for s in sigs), horizon)
    if table.empty:
        st.warning("Fewer than 3 stocks had a year of price history, so there is nothing to rank.")
        return

    m1, m2, m3, m4 = st.columns(4)
    tile(m1, "Stocks scored", f"{info['scored']:,}",
         help=f"{info['dropped_short_history']} skipped for having under a year of prices.")
    tile(m2, "Past ranking accuracy (IC)", f"{info.get('hist_mean_ic', float('nan')):.3f}",
         help="Rank correlation between the score and the following returns on these stocks, "
              "averaged over the past ~4 years. 0.05 is useful; 0 is a coin flip.")
    tile(m3, "Confidence (t)", f"{info.get('hist_t_stat', float('nan')):.1f}",
         help="Above 2 means the accuracy is unlikely to be luck.")
    tile(m4, "Right direction", f"{info.get('hist_hit_rate', float('nan')):.0%}",
         help="Share of past readings where the ranking was better than random.")
    t = info.get("hist_t_stat", 0.0)
    if info["ic_used"] == 0:
        st.warning("These signals have **not** ranked these stocks well in the past, so every forecast is "
                   "shrunk to 0%. The order below is what the signals say, but history gives no reason to trust it.")
    elif not np.isfinite(t) or abs(t) < 2:
        st.info("The ranking has been slightly better than random, but not by enough to rule out luck "
                "(t below 2). Forecasts are shrunk to match that weak record.")

    q = st.text_input("Find a stock", key="pred_q", placeholder="Ticker or company name").strip()
    show = table
    if q:
        hit = table["symbol"].str.contains(q, case=False, regex=False) | \
            table["name"].str.contains(q, case=False, regex=False)
        show = table[hit]
    zcols = [c for c in table.columns if c.startswith("z_")]
    cols = ["rank", "symbol", "name", "sector", "percentile", "score", "raw_score", "forecast", "vol_ann"] + zcols
    fmt = {"score": "{:+.2f}", "raw_score": "{:+.2f}", "forecast": "{:+.2%}", "vol_ann": "{:.0%}", **{c: "{:+.2f}" for c in zcols}}
    hz = {5: "1 week", 21: "1 month", 63: "3 months"}[horizon]
    st.dataframe(show[cols].style.format(fmt), hide_index=True, width="stretch", height=560,
                 column_config={
                     "percentile": st.column_config.ProgressColumn(
                         "Percentile", min_value=0, max_value=1, format="percent",
                         help="Share of the universe this stock ranks above."),
                     "score": st.column_config.Column(
                         "Score", help="Blended z-score, capped at ±3: 0 is average, +2 is near the top."),
                     "raw_score": st.column_config.Column(
                         "Uncapped", help="The same score without the ±3 cap. Only used to order stocks "
                                          "tied at the cap; the forecast uses the capped score."),
                     "forecast": st.column_config.Column(
                         f"vs. others, next {hz}",
                         help="Expected return relative to the universe = past IC × volatility × score."),
                     "vol_ann": st.column_config.Column("Volatility", help="Annualized, last 3 months."),
                     **{c: st.column_config.Column(SIGNAL_NAME[c[2:]].split(" (")[0]) for c in zcols},
                 })
    st.download_button("Download all rows (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"predictions_{uni_name}_{info['asof']:%Y-%m-%d}.csv", mime="text/csv")
    st.caption(f"As of {info['asof']:%Y-%m-%d}. Past accuracy uses today's members of the index, so stocks "
               "that were dropped or went bankrupt are missing (survivorship bias), which tends to flatter it.")


h1, h2, h3 = st.columns([5, 1, 1], vertical_alignment="bottom")
h1.title("Portfolio Engine")
if not WEB:
    h2.toggle("Live prices", value=True, key="live_on",
              help="Re-prices your holdings file on a timer (Holdings risk and Account tabs).")
    h3.selectbox("Refresh every", [15, 30, 60, 300], index=1, key="live_every",
                 format_func=lambda s: f"{s}s" if s < 60 else f"{s // 60} min",
                 disabled=not st.session_state.get("live_on", True))
    st.caption("Local and view-only. Runs on 127.0.0.1; there is no button that places orders.")
else:
    st.caption(f"Runs entirely in your browser on daily prices. View-only, not investment advice. "
               f"[Source code]({W.SOURCE_URL})")
    W.holdings_panel()
tab_m, tab_p, tab_r, tab_k, tab_w, tab_e, tab_s, tab_c, tab_d, tab_a = st.tabs(
    ["Market", "Predictions", "Research", "Holdings risk", "What-if", "Exposure", "Sector stress", "Contribute", "Demo", "Account"])
with tab_m:
    market_tab()
with tab_p:
    predictions_tab()
with tab_r:
    research_tab()
with tab_k:
    risk_tab()
with tab_w:
    whatif_tab()
with tab_e:
    exposure_tab()
with tab_s:
    stress_tab()
with tab_c:
    contribute_tab()
with tab_d:
    demo_tab()
with tab_a:
    account_tab()
