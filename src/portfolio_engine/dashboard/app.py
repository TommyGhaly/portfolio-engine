"""Streamlit dashboard. Launch with `pe dashboard` (binds to 127.0.0.1 only).

View-only by design: there is no button that places orders.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio_engine.config import ConfigError, load_config, parse_config
from portfolio_engine.dashboard import views as V
from portfolio_engine.research.data import DataError, download, synthetic_prices
from portfolio_engine.research.optimize import OPTIMIZERS
from portfolio_engine.research.risk import COV_MODELS

# ---------------------------------------------------------------- palette (validated reference instance)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
METHOD_COLOR = {m: SERIES[i] for i, m in enumerate(OPTIMIZERS)}      # fixed by entity, never by rank
BLUE = {"100": "#cde2fb", "200": "#9ec5f4", "300": "#6da7ec", "450": "#2a78d6", "600": "#184f95"}
NEUTRAL = "#8a8983"

st.set_page_config(page_title="Portfolio Engine", page_icon="📈", layout="wide")


def style(fig: go.Figure, *, height: int = 380, pct_y: bool = False, money_y: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=40, b=8), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=INK2, size=12), hoverlabel=dict(bgcolor="white", font_color=INK),
        # legend below the plot so it can never cover data
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, font=dict(color=INK2),
                    bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_traces(selector=dict(type="bar"), marker_cornerradius=4)
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK2),
                     tickformat=".0%" if pct_y else ("$,.0f" if money_y else None))
    return fig


def money(x: float) -> str:
    return f"${x:,.0f}"


# ---------------------------------------------------------------- cached loaders

@st.cache_data(show_spinner="Downloading prices…", ttl=3600)
def load_prices(tickers: tuple[str, ...], start: str, synthetic: int) -> pd.DataFrame:
    if synthetic:
        return synthetic_prices(synthetic)
    return download(list(tickers), start=start)


@st.cache_data(show_spinner="Running backtests…")
def cached_research(prices, methods, cov, max_w, lookback, rebalance, cost, alpha):
    return V.research_view(prices, list(methods), cov_model=cov, max_weight=max_w, lookback=lookback,
                           rebalance=rebalance, cost_bps=cost, alpha_weights=dict(alpha))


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
        src = c1.radio("Data", ["Tickers", "Synthetic demo"], horizontal=True, label_visibility="collapsed")
        if src == "Tickers":
            tickers = tuple(t.strip().upper() for t in
                            c1.text_input("Tickers (space-separated)", "SPY TLT GLD").split() if t.strip())
            synthetic = 0
        else:
            synthetic = c1.slider("Synthetic assets", 3, 15, 8)
            tickers = ()
        start = str(c2.date_input("Start", pd.Timestamp("2012-01-01")))
        cov = c3.selectbox("Risk model", list(COV_MODELS), index=list(COV_MODELS).index("ledoit_wolf"))
        rebalance = c4.selectbox("Rebalance", ["M", "Q", "W"], format_func=
                                 {"M": "Monthly", "Q": "Quarterly", "W": "Weekly"}.get)
        cost = c5.number_input("Cost (bps)", 0.0, 100.0, 5.0, 1.0)
        c6, c7 = st.columns([3, 2])
        methods = c6.multiselect("Optimizers", list(OPTIMIZERS), default=list(OPTIMIZERS))
        max_w = c7.slider("Max weight per asset", 0.1, 1.0, 1.0, 0.05)

    if not methods or (src == "Tickers" and len(tickers) < 2):
        st.info("Pick at least two tickers and one optimizer.")
        return
    try:
        prices = load_prices(tickers, start, synthetic)
    except (DataError, ImportError) as e:
        st.error(str(e))
        return
    if len(prices) < 300:
        st.warning("Need at least ~300 trading days of history for a 1-year lookback.")
        return

    alpha = (("momentum", 1.0),)
    rv = cached_research(prices, tuple(methods), cov, max_w, 252, rebalance, cost, alpha)

    # --- headline tiles
    best = rv.stats["Sharpe"].idxmax()
    shallow = rv.stats["MaxDD"].idxmax()
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Period", f"{rv.equity.index[0]:%Y}–{rv.equity.index[-1]:%Y}")
    t2.metric("Assets", f"{prices.shape[1]}")
    t3.metric(f"Best Sharpe · {best}", f"{rv.stats.loc[best, 'Sharpe']:.2f}")
    t4.metric(f"Shallowest drawdown · {shallow}", f"{rv.stats.loc[shallow, 'MaxDD']:.1%}")

    # --- growth + drawdown
    left, right = st.columns(2)
    fig = go.Figure()
    for m in methods:
        fig.add_scatter(x=rv.equity.index, y=rv.equity[m], name=m, mode="lines",
                        line=dict(width=2, color=METHOD_COLOR[m]),
                        hovertemplate=f"{m}: %{{y:$.2f}}<extra></extra>")
    fig.update_layout(title="Growth of $1", hovermode="x unified")
    left.plotly_chart(style(fig, money_y=False).update_yaxes(tickprefix="$"), use_container_width=True)

    fig = go.Figure()
    for m in methods:
        fig.add_scatter(x=rv.drawdown.index, y=rv.drawdown[m], name=m, mode="lines",
                        line=dict(width=2, color=METHOD_COLOR[m]),
                        hovertemplate=f"{m}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title="Drawdown from peak", hovermode="x unified")
    right.plotly_chart(style(fig, pct_y=True), use_container_width=True)

    # --- stats table
    st.markdown("##### Performance")
    pct = ["CAGR", "Vol", "MaxDD", "VaR95", "CVaR95"]
    st.dataframe(rv.stats.style.format({c: "{:.1%}" for c in pct} |
                                       {c: "{:.2f}" for c in rv.stats.columns if c not in pct}),
                 use_container_width=True)
    st.caption("Past performance in a backtest does not predict future returns.")

    # --- allocation for one method
    st.markdown("##### Allocation")
    a1, a2 = st.columns([1, 3])
    pick = a1.selectbox("Method", methods, index=methods.index("hrp") if "hrp" in methods else 0)
    alloc = V.current_allocation(prices, pick, cov_model=cov, max_weight=max_w, alpha_weights=dict(alpha))
    a1.metric("Expected annual vol", f"{alloc.attrs['vol']:.1%}")
    if alloc.attrs["uses_forecasts"]:
        a1.caption("This method relies on return forecasts, which are noisy.")

    fig = go.Figure()
    fig.add_bar(x=alloc.index, y=alloc["weight"], name="Weight", marker_color=SERIES[0],
                hovertemplate="%{x}: %{y:.1%} of capital<extra></extra>")
    fig.add_bar(x=alloc.index, y=alloc["risk_share"], name="Share of risk", marker_color=SERIES[1],
                hovertemplate="%{x}: %{y:.1%} of risk<extra></extra>")
    fig.update_layout(title=f"Today's {pick} weights vs. where the risk comes from",
                      barmode="group", bargap=0.35, bargroupgap=0.08)
    a2.plotly_chart(style(fig, pct_y=True, height=340), use_container_width=True)

    w = rv.weights[pick]
    fig = go.Figure()
    for i, col in enumerate(w.columns):
        fig.add_scatter(x=w.index, y=w[col], name=col, mode="lines", stackgroup="w",
                        line=dict(width=0.5, color=SURFACE),
                        fillcolor=SERIES[i % len(SERIES)] if i < len(SERIES) else NEUTRAL,
                        hovertemplate=f"{col}: %{{y:.1%}}<extra></extra>")
    fig.update_layout(title=f"{pick} weights at each rebalance", hovermode="x unified")
    st.plotly_chart(style(fig, pct_y=True, height=320), use_container_width=True)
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
    fig.add_scatter(x=yrs, y=bands["p5"], fill="tonexty", fillcolor=BLUE["100"], line=dict(width=0),
                    name="5th–95th percentile", hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p75"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p25"], fill="tonexty", fillcolor=BLUE["200"], line=dict(width=0),
                    name="25th–75th percentile", hoverinfo="skip")
    fig.add_scatter(x=yrs, y=bands["p50"], name="Median", line=dict(width=2, color=BLUE["600"]),
                    hovertemplate="Year %{x:.1f}<br>Median %{y:$,.0f}<extra></extra>")
    fig.add_scatter(x=yrs, y=bands["contributed"], name="Total contributed",
                    line=dict(width=2, color=INK2, dash="dash"),
                    hovertemplate="Contributed %{y:$,.0f}<extra></extra>")
    fig.update_layout(title=f"Range of outcomes using today's {pick} weights", hovermode="x unified")
    fig.update_xaxes(title_text="Years", title_font=dict(color=INK2))
    st.plotly_chart(style(fig, money_y=True, height=380), use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Contributed", money(summ["contributed"]))
    m2.metric("Median outcome", money(summ["p50"]))
    m3.metric("Bad case (5th pct)", money(summ["p5"]))
    m4.metric("Chance below contributed", f"{summ['prob_below_contributed']:.1%}")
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
        st.plotly_chart(style(fig, height=320), use_container_width=True)
        st.dataframe(summary.style.format({"mean_ic": "{:.3f}", "ic_ir": "{:.2f}", "hit_rate": "{:.0%}",
                                           "n": "{:.0f}"}), use_container_width=True)
        st.caption("IC above zero means the signal ranked assets in the right order. With few assets it is noisy.")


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
    from portfolio_engine.brokers.manual import ManualBroker
    b = ManualBroker(cfg.broker.holdings_file)
    b.connect(readonly=True)
    try:
        return b.snapshot([t.instrument for t in cfg.targets])
    finally:
        b.disconnect()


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
    c1, c2 = st.columns([2, 3])
    mode = c1.radio("Source", ["Demo (simulated account)", "Manual (holdings file)",
                               "Live IBKR (read-only)"], horizontal=True)
    manual = mode.startswith("Manual")
    if mode.startswith("Demo"):
        cfg = parse_config(DEMO_CFG)
        snap = demo_snapshot(cfg)
        c2.info("Demo data: a made-up account so you can see the layout. Nothing here is real.")
    elif manual:
        try:
            cfg = load_config(Path("config.yaml"))
            snap = manual_snapshot(cfg)
        except ConfigError as e:
            st.error(str(e))
            return
        except Exception as e:     # price download failed, etc.
            st.error(f"Could not price the holdings file: {e}")
            return
        c2.info(f"From `{cfg.broker.holdings_file}` on this computer, priced at the latest close. "
                "For brokerages with no API, such as Robinhood.")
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
    k1.metric("Spendable cash", money(av.cash))
    k2.metric("Investable after buffer", money(av.investable))
    k3.metric("Targeted holdings", money(av.drift["value $"].sum()))
    k4.metric("Kill switch", "ON" if av.halted else "Off")

    left, right = st.columns([3, 2])
    d = av.drift
    fig = go.Figure()
    fig.add_bar(x=d["symbol"], y=d["target %"] / 100, name="Target", marker_color=SERIES[0],
                hovertemplate="%{x} target: %{y:.1%}<extra></extra>")
    fig.add_bar(x=d["symbol"], y=d["current %"] / 100, name="Current", marker_color=SERIES[1],
                hovertemplate="%{x} now: %{y:.1%}<extra></extra>")
    fig.update_layout(title="Current vs. target (share of targeted holdings + investable cash)",
                      barmode="group", bargap=0.35, bargroupgap=0.08)
    left.plotly_chart(style(fig, pct_y=True, height=340), use_container_width=True)
    right.markdown("##### Drift")
    right.dataframe(d.style.format({"target %": "{:.1f}%", "current %": "{:.1f}%", "value $": "${:,.2f}",
                                    "target $": "${:,.2f}", "gap $": "${:,.2f}"}),
                    hide_index=True, use_container_width=True)

    st.markdown("##### Next `pe plan` (preview only)")
    if av.next_orders.empty:
        st.write("Nothing to buy: no idle cash, or nothing below target.")
    else:
        st.dataframe(av.next_orders.style.format({"quantity": "{:.4f}", "est price": "${:,.2f}",
                                                  "est $": "${:,.2f}"}),
                     hide_index=True, use_container_width=True)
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
                     use_container_width=True)

    st.markdown("##### Trade history (logs/ledger.jsonl)")
    runs, fills = V.ledger_view()
    if runs.empty:
        st.write("No runs recorded yet.")
    else:
        st.dataframe(runs.iloc[::-1], hide_index=True, use_container_width=True)
        if not fills.empty:
            st.dataframe(fills.iloc[::-1], hide_index=True, use_container_width=True)


# ---------------------------------------------------------------- layout

st.title("Portfolio Engine")
st.caption("Local and view-only. Runs on 127.0.0.1; there is no button that places orders.")
tab_r, tab_a = st.tabs(["Research", "Account"])
with tab_r:
    research_tab()
with tab_a:
    account_tab()
