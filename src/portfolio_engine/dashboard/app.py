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

def research_tab() -> None:
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([3, 1.2, 1.2, 1, 1])
        has_holdings = Path(HOLDINGS_FILE).exists()
        sources = (["My holdings"] if has_holdings else []) + ["Tickers", "Synthetic demo"]
        src = c1.radio("Data", sources, horizontal=True, label_visibility="collapsed")
        mine = src == "My holdings"
        if mine:
            extra = tuple(t.strip().upper() for t in c1.text_input(
                "Also test (optional, space-separated)", "",
                help="Add tickers to the backtest alongside your holdings, e.g. BND GLD.").split() if t.strip())
            synthetic = 0
            tickers = ()
        elif src == "Tickers":
            tickers = tuple(t.strip().upper() for t in
                            c1.text_input("Tickers (space-separated)", "SPY TLT GLD").split() if t.strip())
            synthetic = 0
        else:
            synthetic = c1.slider("Synthetic assets", 3, 15, 8)
            tickers = ()
        start = str(c2.date_input("Start", pd.Timestamp("2012-01-01")))
        fixed = ()
        cov = c3.selectbox("Risk model", list(COV_MODELS), index=list(COV_MODELS).index("ledoit_wolf"))
        rebalance = c4.selectbox("Rebalance", ["M", "Q", "W"], format_func=
                                 {"M": "Monthly", "Q": "Quarterly", "W": "Weekly"}.get)
        cost = c5.number_input("Cost (bps)", 0.0, 100.0, 5.0, 1.0)
        c6, c7 = st.columns([3, 2])
        methods = c6.multiselect("Optimizers", list(OPTIMIZERS), default=list(OPTIMIZERS))
        max_w = c7.slider("Max weight per asset", 0.1, 1.0, 1.0, 0.05)

    if not methods:
        st.info("Pick at least one optimizer.")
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
        note = (f"Backtesting your holdings ({', '.join(mix)}) from {prices.index[0]:%b %Y}, the first date "
                f"they all traded. **{YOUR_MIX}** keeps today's dollar weights fixed.")
        if skipped:
            note += f" Left out (not enough history): {', '.join(skipped)}."
        st.caption(note + " Backtesting the mix you hold today has hindsight built in: you picked "
                   "these partly because of how they did.")
    elif not methods or (src == "Tickers" and len(tickers) < 2):
        st.info("Pick at least two tickers and one optimizer.")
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
    rv = cached_research(prices, tuple(methods), cov, max_w, 252, rebalance, cost, alpha, fixed)
    lines = [YOUR_MIX] * bool(fixed) + methods

    # --- headline tiles
    best = rv.stats["Sharpe"].idxmax()
    shallow = rv.stats["MaxDD"].idxmax()
    t1, t2, t3, t4 = st.columns(4)
    tile(t1, "Period", f"{rv.equity.index[0]:%Y}–{rv.equity.index[-1]:%Y}")
    tile(t2, "Assets", f"{prices.shape[1]}")
    tile(t3, f"Best Sharpe · {best}", f"{rv.stats.loc[best, 'Sharpe']:.2f}")
    tile(t4, f"Shallowest drawdown · {shallow}", f"{rv.stats.loc[shallow, 'MaxDD']:.1%}")

    # --- growth + drawdown
    left, right = st.columns(2)
    fig = go.Figure()
    for m in lines:
        fig.add_scatter(x=rv.equity.index, y=rv.equity[m], name=m, mode="lines",
                        line=dict(width=3 if m == YOUR_MIX else 2, color=METHOD_COLOR[m]),
                        hovertemplate=f"{m}: %{{y:$.2f}}<extra></extra>")
    fig.update_layout(title="Growth of $1 (log scale: equal % moves look equal)", hovermode="x unified")
    chart(style(fig, money_y=False).update_yaxes(type="log", tickprefix="$"), left)

    fig = go.Figure()
    for m in lines:
        fig.add_scatter(x=rv.drawdown.index, y=rv.drawdown[m], name=m, mode="lines",
                        line=dict(width=3 if m == YOUR_MIX else 2, color=METHOD_COLOR[m]),
                        hovertemplate=f"{m}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title="Drawdown from peak", hovermode="x unified")
    chart(style(fig, pct_y=True), right)

    # --- stats table
    st.markdown("##### Performance")
    pct = ["CAGR", "Vol", "MaxDD", "VaR95", "CVaR95"]
    st.dataframe(rv.stats.style.format({c: "{:.1%}" for c in pct} |
                                       {c: "{:.2f}" for c in rv.stats.columns if c not in pct}),
                 width="stretch")
    st.caption("Past performance in a backtest does not predict future returns.")

    if mine:
        diversify_section(snap)

    # --- allocation for one method
    st.markdown("##### Allocation")
    a1, a2 = st.columns([1, 3])
    pick = a1.selectbox("Method", methods, index=methods.index("hrp") if "hrp" in methods else 0)
    alloc = V.current_allocation(prices, pick, cov_model=cov, max_weight=max_w, alpha_weights=dict(alpha))
    tile(a1, "Expected annual vol", f"{alloc.attrs['vol']:.1%}")
    if alloc.attrs["uses_forecasts"]:
        a1.caption("This method relies on return forecasts, which are noisy.")

    fig = go.Figure()
    fig.add_bar(x=alloc.index, y=alloc["weight"], name="Weight", marker_color=SERIES[0],
                hovertemplate="%{x}: %{y:.1%} of capital<extra></extra>")
    fig.add_bar(x=alloc.index, y=alloc["risk_share"], name="Share of risk", marker_color=SERIES[1],
                hovertemplate="%{x}: %{y:.1%} of risk<extra></extra>")
    fig.update_layout(title=f"Today's {pick} weights vs. where the risk comes from",
                      barmode="group", bargap=0.35, bargroupgap=0.08)
    chart(style(fig, pct_y=True, height=340), a2)

    w = rv.weights[pick]
    fig = go.Figure()
    for i, col in enumerate(w.columns):
        fig.add_scatter(x=w.index, y=w[col], name=col, mode="lines", stackgroup="w",
                        line=dict(width=2, color=PAGE),
                        fillcolor=SERIES[i % len(SERIES)] if i < len(SERIES) else NEUTRAL,
                        hovertemplate=f"{col}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title=f"{pick} weights at each rebalance", hovermode="x unified")
    chart(style(fig, pct_y=True, height=320))
    if len(w.columns) > len(SERIES):
        st.caption("Assets beyond the eighth share a neutral gray; see the table above for exact weights.")

    # --- simulation
    st.markdown("##### Monte Carlo with monthly contributions")
    s1, s2, s3, s4, s5 = st.columns(5)
    years = s1.slider("Years", 5, 40, 20)
    initial = s2.number_input("Starting amount ($)", 0.0, 1e7, 1000.0, 100.0)
    monthly = s3.number_input("Monthly contribution ($)", 0.0, 1e5, 200.0, 25.0)
    engine = s4.selectbox("Engine", ["bootstrap", "gbm"],
                          format_func={"bootstrap": "Bootstrap history", "gbm": "Normal (GBM)"}.get)
    paths = s5.select_slider("Paths", [500, 1000, 2000, 5000], 2000)
    bands, summ = cached_sim(prices, tuple(alloc["weight"].items()), years, initial, monthly, paths, engine)

    yrs = bands.index / 12
    fig = go.Figure()
    fig.add_scatter(x=yrs, y=bands["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p5"], fill="tonexty", fillcolor=BAND[0], line=dict(width=0),
                    name="5th–95th percentile", hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p75"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p25"], fill="tonexty", fillcolor=BAND[1], line=dict(width=0),
                    name="25th–75th percentile", hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p50"], name="Median", line=dict(width=2, color=MEDIAN),
                    hovertemplate="Year %{x:.1f}<br>Median %{y:$,.0f}<extra></extra>")
    fig.add_scatter(x=yrs, y=bands["contributed"], name="Total contributed",
                    line=dict(width=2, color=NEUTRAL, dash="dash"),
                    hovertemplate="Contributed %{y:$,.0f}<extra></extra>")
    fig.update_layout(title=f"Range of outcomes using today's {pick} weights", hovermode="x unified")
    fig.update_xaxes(title_text="Years")
    chart(style(fig, money_y=True, height=380))

    m1, m2, m3, m4 = st.columns(4)
    tile(m1, "Contributed", money(summ["contributed"]))
    tile(m2, "Median outcome", money(summ["p50"]))
    tile(m3, "Bad case (5th pct)", money(summ["p5"]))
    tile(m4, "Chance below contributed", f"{summ['prob_below_contributed']:.1%}")
    st.caption("Simulations resample the past; they are not forecasts.")

    # --- signal quality
    st.markdown("##### Alpha signal quality")
    if prices.shape[1] < 5:
        st.info("Signal quality needs at least 5 assets. Ranking 3–4 assets gives an IC that can only "
                "take a handful of values, which is noise, not evidence. Add more tickers to see it.")
    else:
        roll, summary = cached_signals(prices)
        fig = go.Figure()
        for i, col in enumerate(roll.columns):
            fig.add_scatter(x=roll.index, y=roll[col], name=col, mode="lines",
                            line=dict(width=2, color=SERIES[i]),
                            hovertemplate=f"{col}: %{{y:.2f}}<extra></extra>")
        fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
        fig.update_layout(title="Rolling information coefficient (signal vs. next month's returns)",
                          hovermode="x unified")
        chart(style(fig, height=320))
        st.dataframe(summary.style.format({"mean_ic": "{:.3f}", "ic_ir": "{:.2f}", "hit_rate": "{:.0%}",
                                           "n": "{:.0f}"}), width="stretch")
        st.caption("IC above zero means the signal ranked assets in the right order. With few assets it is noisy.")


@st.cache_data(show_spinner="Testing diversifiers…", ttl=3600)
def cached_diversify(holdings_items, cash, amount, start):
    from portfolio_engine.models import Instrument, Position, Snapshot
    pos = {}
    for sym, qty, price in holdings_items:
        inst = Instrument(sym)
        pos[inst.key] = Position(inst, qty, price)
    snap = Snapshot(cash=cash, positions=pos)
    prices, _ = V.fetch_holdings_prices([s for s, *_ in holdings_items] + list(V.DIVERSIFIERS), "SPY", start)
    hr = V.holdings_risk(snap, prices)
    return hr, V.diversification_view(hr, prices, amount)


def diversify_section(snap) -> None:
    st.markdown("##### Diversify your holdings")
    st.caption("Tests what adding one fund would have done to your risk over the last 3 years. "
               "It's analysis of past data, not a recommendation, and I'm not a licensed advisor.")
    amount = st.number_input("Dollars to add (defaults to your cash on file)", 0.0, 1e7,
                             float(round(snap.cash, 2)) or 500.0, 50.0)
    if amount <= 0:
        return
    items = tuple(sorted((V._price_symbol(p.instrument), p.quantity, p.price)
                         for p in snap.positions.values() if p.instrument.asset_type.value == "STK"))
    start = f"{pd.Timestamp.today().year - 4}-01-01"
    try:
        hr, dv = cached_diversify(items, snap.cash, amount, start)
    except (DataError, ValueError) as e:
        st.error(str(e))
        return
    cur, t = dv.current, hr.table.set_index("symbol")
    top = cur["top_risk"]
    with st.container(border=True):
        st.markdown(
            f"- **{top}** is **{t.loc[top, 'weight']:.0%} of your dollars but {cur['top_risk_share']:.0%} of "
            f"your risk.**\n"
            f"- Your risk is spread over the equivalent of **{cur['effective_bets']:.1f}** equally risky "
            f"holdings (out of {len(t)}).\n"
            f"- Beta **{cur['beta']:.2f}**: these holdings have amplified S&P 500 moves"
            f"{'' if cur['beta'] > 1 else ' less than one-for-one'}.\n"
            + (f"- Funds that barely moved with your mix (correlation under 0.2) cut volatility the "
               f"most: {', '.join(dv.candidates.query('`corr to your mix` < 0.2')['symbol'].head(4))}."
               if not dv.candidates.empty else ""))

    c = dv.candidates
    if c.empty:
        st.info("No candidate had enough history to test.")
        return
    left, right = st.columns([3, 2])
    c_plot = c.iloc[::-1]                                     # best at the top of a horizontal bar chart
    fig = go.Figure()
    fig.add_bar(y=c_plot["symbol"] + " · " + c_plot["what it is"], x=-c_plot["vol change"],
                orientation="h", marker_color=SERIES[0], name="Volatility reduction",
                text=[f"{-v:.1%}".replace("%", " pts") for v in c_plot["vol change"]], textposition="outside",
                cliponaxis=False,
                customdata=c_plot[["vol after", "beta after", "corr to your mix"]].values,
                hovertemplate="%{y}<br>volatility %{customdata[0]:.1%} after (now " + f"{cur['vol']:.1%}" +
                              ")<br>beta %{customdata[1]:.2f} · corr to your mix %{customdata[2]:.2f}"
                              "<extra></extra>")
    fig.update_layout(title=f"Adding {money(amount)} to one fund: how much annual volatility drops "
                            f"(now {cur['vol']:.1%})", showlegend=False, bargap=0.3)
    style(fig, height=max(360, 26 * len(c_plot) + 80))
    fig.update_xaxes(showgrid=False, showticklabels=False,
                     range=[0, max(1e-4, float(-c_plot["vol change"].min())) * 1.18])
    fig.update_yaxes(showgrid=False, tickformat=None, nticks=len(c_plot) + 1, type="category")
    chart(fig, left)

    reb = dv.rebalanced
    vols = reb.attrs["vol"]
    names = {"current": f"Current ({vols['current']:.1%} vol)",
             "risk_parity": f"Risk parity ({vols['risk_parity']:.1%})",
             "min_var": f"Minimum variance ({vols['min_var']:.1%})"}
    fig = go.Figure()
    for i, col in enumerate(reb.columns):
        fig.add_bar(x=reb.index, y=reb[col], name=names[col], marker_color=SERIES[i],
                    hovertemplate=f"%{{x}}: %{{y:.1%}} ({names[col]})<extra></extra>")
    fig.update_layout(title="Or reweight what you already own", barmode="group", bargap=0.3,
                      bargroupgap=0.08)
    chart(style(fig, pct_y=True, height=max(360, 26 * len(c_plot) + 80)), right)
    right.caption("Risk parity gives each holding an equal share of risk. Getting there means selling "
                  "some winners, which can trigger taxes. Adding new money to the underweights "
                  "moves you toward it without selling.")

    fmt = {"corr to your mix": "{:.2f}", "vol after": "{:.1%}", "vol change": "{:+.1%}",
           "beta after": "{:.2f}", "max drawdown after": "{:.1%}",
           f"{top} risk share after": "{:.0%}", "effective bets after": "{:.1f}"}
    st.dataframe(c.style.format(fmt), hide_index=True, width="stretch")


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
    c1, c2, c3 = st.columns([2, 1, 1])
    hf = c1.text_input("Holdings file", HOLDINGS_FILE,
                       help="Same file as manual mode. Enter cash and quantities from your app.")
    bench = c2.text_input("Benchmark", "SPY").strip().upper() or "SPY"
    years = c3.selectbox("Measure over", [1, 2, 3, 5], index=2, format_func=lambda y: f"{y} years")
    st.fragment(run_every=live_every())(_risk_body)(hf, bench, years)


def _risk_body(hf: str, bench: str, years: int) -> None:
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
        hr = V.holdings_risk(snap, prices, benchmark=bench, lookback=252 * years)
    except (DataError, ImportError, ValueError) as e:
        st.error(str(e))
        return
    s = hr.stats
    st.caption(f"Today's holdings with today's weights held fixed, measured on daily returns from "
               f"{s['start']:%b %Y} to {s['end']:%b %Y}. Past behaviour, not a forecast.")
    asof_caption(asof)

    t0, t1, t2, t3, t4, t5 = st.columns(6)
    tile(t0, "Total value", money(hr.total_value))
    prev = hr.total_value - change
    tile(t1, "Today", f"{'+' if change >= 0 else '−'}{money(abs(change))}",
         delta=f"{change / prev:+.2%}" if prev else None)
    tile(t2, "Annual volatility", f"{s['annual vol']:.1%}", help=f"{bench}: {s['benchmark vol']:.1%}")
    tile(t3, f"Beta to {bench}", f"{s['beta']:.2f}",
              help=f"If {bench} moves 1%, these holdings have tended to move about {s['beta']:.2f}%.")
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
                                    "risk share": "{:.1%}"}),
                    hide_index=True, width="stretch")
    right.caption(f"{s['systematic share']:.0%} of the variance comes from moving with {bench}; the rest "
                  f"is specific to these companies. Including {money(hr.cash)} cash: volatility "
                  f"{s['vol with cash']:.1%}, beta {s['beta with cash']:.2f}.")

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
