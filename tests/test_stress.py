"""Sector stress on synthetic data where the true betas are known. No network."""
import numpy as np
import pandas as pd
import pytest

from portfolio_engine.dashboard import views as V
from portfolio_engine.models import Instrument, Position, Snapshot
from portfolio_engine.research import factors as F
from portfolio_engine.research import stress as S

N = 900


@pytest.fixture(scope="module")
def world():
    """SPY, two sector funds that load on it, and three stocks:
    TECH1 = 1.0·market + 1.5·tech-specific, BANK1 = 0.9·market + 1.2·fin-specific, SOLO = noise."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2021-01-01", periods=N)
    m = rng.normal(0.0004, 0.01, N)
    tech_x, fin_x = rng.normal(0, 0.008, N), rng.normal(0, 0.008, N)
    r = pd.DataFrame({
        "SPY": m,
        "XLK": 1.2 * m + tech_x,
        "XLF": 1.0 * m + fin_x,
        "TECH1": 1.0 * m + 1.5 * tech_x + rng.normal(0, 0.006, N),
        "BANK1": 0.9 * m + 1.2 * fin_x + rng.normal(0, 0.006, N),
        "SOLO": rng.normal(0, 0.015, N),
    }, index=idx)
    return r


def test_neutral_sector_is_uncorrelated_with_market(world):
    ns = S.neutral(world["XLK"], world["SPY"])
    assert abs(np.corrcoef(ns, world["SPY"])[0, 1]) < 1e-10


def test_lags_scenario_recovers_planted_sector_beta(world):
    rets = world[["TECH1", "BANK1", "SOLO"]]
    w = pd.Series({"TECH1": 0.5, "BANK1": 0.3, "SOLO": 0.2})
    sc = S.scenario(rets, w, world["XLK"], world["SPY"], -0.03, mode="lags", value=10_000)
    t = sc.table.set_index("holding")
    assert t.loc["TECH1", "beta"] == pytest.approx(1.5, abs=0.1)        # tech-specific loading
    assert abs(t.loc["BANK1", "beta"]) < 0.15 and abs(t.loc["SOLO", "beta"]) < 0.15
    assert sc.market_move == 0.0
    assert t.loc["TECH1", "expected $"] == pytest.approx(t.loc["TECH1", "expected"] * 0.5 * 10_000)
    assert sc.expected == pytest.approx(t["expected $"].sum() / 10_000, abs=1e-3)   # linear in weights
    assert t.index[0] == "TECH1"                                           # sorted worst first


def test_falls_scenario_carries_the_market_along(world):
    rets = world[["TECH1", "BANK1"]]
    w = pd.Series({"TECH1": 0.5, "BANK1": 0.5})
    sc = S.scenario(rets, w, world["XLK"], world["SPY"], -0.03, mode="falls")
    t = sc.table.set_index("holding")
    assert sc.market_move < -0.01                    # a tech crash usually means a down market
    assert t.loc["BANK1", "expected"] < -0.005       # so banks fall too, through the market
    assert 0 < sc.r2 < 1 and sc.band > 0
    # the portfolio band is smaller than the sum of holding bands: residuals diversify
    assert sc.band < (t["band"] * t["weight"]).sum()


def test_replay_picks_the_worst_sector_days(world):
    rets = world[["TECH1", "SOLO"]]
    w = pd.Series({"TECH1": 0.6, "SOLO": 0.4})
    rp = S.replay(rets, w, world["XLK"], world["SPY"], n=5, value=1000)
    assert list(rp["date"]) == list(world["XLK"].nsmallest(5).index)
    assert rp["sector"].is_monotonic_increasing
    row = rp.iloc[0]
    assert row["you"] == pytest.approx((world.loc[row["date"], ["TECH1", "SOLO"]] * w).sum())
    assert row["you $"] == pytest.approx(row["you"] * 1000)


def test_sensitivity_ranks_the_sector_you_hold(world):
    port = 0.7 * world["TECH1"] + 0.3 * world["SOLO"]
    sv = S.sensitivity(port, world[["XLK", "XLF"]], world["SPY"])
    assert list(sv["sector"]) == ["XLK", "XLF"]                  # worst bad-day average first
    xlk = sv.set_index("sector").loc["XLK"]
    assert xlk["lag beta"] == pytest.approx(0.7 * 1.5, abs=0.12)
    assert xlk["bad days"] == pytest.approx(0.05 * N, abs=2)


def test_specific_risk_finds_home_sector_and_shares_add_up(world):
    sp = S.specific_risk(world[["TECH1", "BANK1", "SOLO"]], world[["XLK", "XLF"]], world["SPY"])
    t = sp.set_index("holding")
    assert t.loc["TECH1", "home sector"] == "XLK"
    assert t.loc["BANK1", "home sector"] == "XLF"
    assert pd.isna(t.loc["SOLO", "home sector"])         # nothing beats the market alone
    assert t.loc["SOLO", "specific share"] > 0.95
    shares = t[["market share", "sector share", "specific share"]].sum(axis=1)
    assert np.allclose(shares, 1.0)
    assert t.loc["TECH1", "sector beta"] == pytest.approx(1.5, abs=0.1)


def test_stress_view_from_a_snapshot(world):
    px = 100 * (1 + world).cumprod()
    for t in F.SECTORS:                                  # other sector funds: just noise
        if t not in px:
            px[t] = 100 * (1 + np.random.default_rng(hash(t) % 2**32).normal(0, 0.01, N)).cumprod()
    snap = Snapshot(positions={
        "TECH1": Position(Instrument("TECH1"), quantity=10, price=600.0),
        "BANK1": Position(Instrument("BANK1"), quantity=10, price=300.0),
    }, cash=1000.0)
    sv = V.stress_view(snap, px, lookback=756, include_cash=True)
    assert sv.value == pytest.approx(10_000)
    assert sv.weights.sum() == pytest.approx(0.9)
    assert set(sv.specific["holding"]) == {"TECH1", "BANK1"}
    assert {"XLK", "XLF"} <= set(sv.sensitivity["sector"])
