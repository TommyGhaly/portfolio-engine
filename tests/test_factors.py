"""Factor model on synthetic data where the true exposures are known. No network."""
import numpy as np
import pandas as pd
import pytest

from portfolio_engine.research import factors as F


def make_prices(n=800, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    syms = F.factor_tickers() + ["XLK", "XLF"]
    r = pd.DataFrame(rng.normal(0.0003, 0.01, (n, len(syms))), index=idx, columns=syms)
    return 100 * (1 + r).cumprod(), r


def test_factor_returns_are_market_neutral_spreads():
    px, _ = make_prices()
    f = F.factor_returns(px)
    assert list(f.columns) == list(F.FACTORS)
    for name in ("Size", "Value", "Momentum", "Quality"):          # spreads: no market beta left
        beta = np.cov(f[name], f["Market"])[0, 1] / f["Market"].var()
        assert abs(beta) < 1e-10


def test_recovers_known_loadings():
    px, _ = make_prices()
    f = F.factor_returns(px)
    rng = np.random.default_rng(1)
    true = {"Market": 1.3, "Value": -0.5, "Commodities": 0.2}
    port = sum(true[k] * f[k] for k in true) + rng.normal(0, 0.002, len(f))
    fe = F.factor_exposure(pd.Series(port, index=f.index), pd.DataFrame({"P": port}, index=f.index), f)
    L = fe.loadings.set_index("factor")
    for k, v in true.items():
        assert L.loc[k, "loading"] == pytest.approx(v, abs=0.05)
    assert abs(L.loc["Gold", "loading"]) < 0.05                       # not exposed
    assert L.loc["Market", "heavy"] and L.loc["Value", "heavy"]
    assert not L.loc["Gold", "heavy"]
    assert fe.r2 > 0.9
    assert L["risk share"].sum() == pytest.approx(fe.r2, abs=0.02)    # factor shares add up to R²
    assert fe.by_holding.loc["P", "Market"] == pytest.approx(1.3, abs=0.05)
    assert abs(fe.alpha_t) < 3                                         # no alpha was built in
    assert fe.residual_vol == pytest.approx(0.002 * np.sqrt(252), rel=0.1)
    assert fe.appraisal_ratio == pytest.approx(fe.alpha_annual / fe.residual_vol)


def test_style_analysis_finds_the_mix():
    _, r = make_prices()
    port = 0.7 * r["XLK"] + 0.3 * r["XLF"]
    w, r2 = F.style_analysis(port, r[["XLK", "XLF", "GLD", "IEF"]])
    assert w["XLK"] == pytest.approx(0.7, abs=0.02) and w["XLF"] == pytest.approx(0.3, abs=0.02)
    assert w.sum() == pytest.approx(1) and (w >= 0).all()
    assert r2 > 0.99
