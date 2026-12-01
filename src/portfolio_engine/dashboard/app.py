"""Streamlit dashboard. Launch with `pe dashboard` (binds to 127.0.0.1 only).

View-only by design: there is no button that places orders.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio_engine.config import ConfigError, load_config, parse_config
from portfolio_engine.dashboard import views as V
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
}
STAT_HELP = {
    "Yearly return": "Average growth per year, compounded (CAGR).",
    "Volatility": "Typical yearly swing. Lower = smoother ride.",
    "Return per risk": "Sharpe ratio: return divided by volatility. Higher is better; 1+ is strong.",
    "Return per downside risk": "Sortino ratio: like Sharpe, but only counts drops as risk.",
    "Worst drop": "Largest fall from a peak to a low (max drawdown).",
    "Return per worst drop": "Calmar ratio: yearly return divided by the worst drop.",
    "Bad day": "1 day in 20 lost at least this much (95% VaR).",
    "Very bad day (avg.)": "Average loss on those worst 1-in-20 days (CVaR).",
    "Traded per year": "How much of the portfolio was bought/sold per year. 1.0 = all of it once.",
    "Market exposure (beta)": "How much it moved with the S&P 500 (SPY). 1.0 = one-for-one; 0.5 = half as much.",
    "Ended with": "Account value at the end, contributions included.",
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


@st.cache_data(ttl=10, show_spinner=False)
def cached_quotes(symbols: tuple[str, ...]):
    """Latest price + previous close. Short TTL so each live refresh gets fresh data."""
    from portfolio_engine.brokers.manual import yfinance_quotes
    return yfinance_quotes(list(symbols)), pd.Timestamp.now()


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
    return st.session_state.get("live_every", 30) if st.session_state.get("live_on", True) else None


def asof_caption(asof) -> None:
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
    tile(t3, f"Best return per risk · {name(best)}", f"{rv.stats.loc[best, 'Sharpe']:.2f}",
         help=STAT_HELP["Return per risk"])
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
    pct = [STAT_NAME[c] for c in ("CAGR", "Vol", "MaxDD", "VaR95", "CVaR95", "Avg. drift")]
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
                             columns={"mean_ic": "Avg. ranking accuracy", "ic_ir": "Consistency",
                                      "hit_rate": "Months it worked", "n": "Months tested"})
        sig.index.name = "Signal"
        st.dataframe(sig.style.format({"Avg. ranking accuracy": "{:.3f}", "Consistency": "{:.2f}",
                                       "Months it worked": "{:.0%}", "Months tested": "{:.0f}"}),
                     width="stretch", column_config={
                         "Avg. ranking accuracy": st.column_config.Column(
                             help="Information coefficient (IC): correlation between the ranking and next "
                                  "month's returns. 0.05 is already useful; 0 is a coin flip."),
                         "Consistency": st.column_config.Column(
                             help="IC IR: average accuracy divided by how much it varies. Above 0.5 is steady."),
                     })
        st.caption("With only a handful of holdings these numbers are noisy.")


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
    asc = by != "return change"
    c = c.sort_values(by, ascending=asc, na_position="last").reset_index(drop=True)

    cur, t = dv.current, hr.table.set_index("symbol")
    top = cur["top_risk"]
    cheap = c.dropna(subset=["return cost per 0.1 beta"]).sort_values("return cost per 0.1 beta").head(3)
    most = c.sort_values("beta change").head(3)
    with st.container(border=True):
        st.markdown(
            f"- Your invested holdings: beta **{cur['beta']:.2f}**, yearly return **{cur['return']:.1%}**, "
            f"volatility **{cur['vol']:.1%}** over the last {years} years. **{top}** is "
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
            "return cost per 0.1 beta", "vol change", "corr to your mix", "max drawdown after",
            f"{top} risk share after", "effective bets after"]
    fmt = {"fund's own return": "{:.1%}", "return change": "{:+.2%}", "beta change": "{:+.3f}",
           "return cost per 0.1 beta": "{:.2%}", "vol change": "{:+.1%}", "corr to your mix": "{:.2f}",
           "max drawdown after": "{:.1%}", f"{top} risk share after": "{:.0%}", "effective bets after": "{:.1f}"}
    st.dataframe(c[cols].style.format(fmt, na_rep="—"), hide_index=True, width="stretch",
                 column_config={
                     "return cost per 0.1 beta": st.column_config.Column(
                         help="Yearly return given up for each 0.10 of beta removed. Lower is better; "
                              "negative means it added return while cutting exposure. Blank = it didn't "
                              "reduce exposure."),
                     "fund's own return": st.column_config.Column(
                         help="The fund's yearly return over the same window, interest and dividends included."),
                 })
    st.caption(f"All measured over the same {years}-year window with interest and dividends included. "
               "A fund's past return in one window says little about the next one.")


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
            f"- **Share of risk:** each holding's contribution to total variance. It's weight × how "
            f"much the holding moves with the whole portfolio, so a volatile stock can be most of "
            f"the risk without being most of the money.\n"
            f"- **VaR / CVaR:** from the actual daily returns in the window, not a normal-distribution "
            f"assumption.\n"
            f"- **Correlation:** red cells move together (little diversification); blue cells offset.")


def contribute_tab() -> None:
    from portfolio_engine.brokers.manual import yahoo_symbol
    from portfolio_engine.contribute import (DAYS_BETWEEN, FREQUENCIES, METHODS, plan_contribution,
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
        method = c4.selectbox("Split it by", list(METHODS), format_func=METHODS.get,
                              help="Each contribution buys whatever is furthest below its target, "
                                   "so the mix drifts toward the target without selling.")
        whole = c5.toggle("Whole shares only", value=False,
                          help="Off: fractional amounts, entered in Robinhood as dollar orders.")

    returns, cfg_targets = None, None
    if method in ("risk_parity", "min_var"):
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
        st.caption(f"{', '.join(left_out)} has too little price history for a risk-based split, so it "
                   f"keeps its current share.")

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


h1, h2, h3 = st.columns([5, 1, 1], vertical_alignment="bottom")
h1.title("Portfolio Engine")
h2.toggle("Live prices", value=True, key="live_on",
          help="Re-prices your holdings file on a timer (Holdings risk and Account tabs).")
h3.selectbox("Refresh every", [15, 30, 60, 300], index=1, key="live_every",
             format_func=lambda s: f"{s}s" if s < 60 else f"{s // 60} min",
             disabled=not st.session_state.get("live_on", True))
st.caption("Local and view-only. Runs on 127.0.0.1; there is no button that places orders.")
tab_r, tab_k, tab_c, tab_a = st.tabs(["Research", "Holdings risk", "Contribute", "Account"])
with tab_r:
    research_tab()
with tab_k:
    risk_tab()
with tab_c:
    contribute_tab()
with tab_a:
    account_tab()
