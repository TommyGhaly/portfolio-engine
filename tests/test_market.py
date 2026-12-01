"""Market-view return math. No network."""
import pandas as pd
import pytest

from portfolio_engine import market as M


def closes():
    idx = pd.bdate_range("2025-01-02", "2026-06-30")
    # AAA rises $1 per business day from $100; BBB is flat at $50
    return pd.DataFrame({"AAA": [100.0 + i for i in range(len(idx))], "BBB": 50.0}, index=idx)


def test_period_returns_use_close_on_or_before_period_start():
    c = closes()
    today = c.index[-1]
    r = M.period_returns(c, today=today)
    last = c["AAA"].iloc[-1]
    ytd_base = c["AAA"].loc[:"2025-12-31"].iloc[-1]
    assert r.loc["AAA", "YTD"] == pytest.approx(last / ytd_base - 1)
    m1 = c["AAA"].loc[:today - pd.DateOffset(months=1)].iloc[-1]
    assert r.loc["AAA", "1M"] == pytest.approx(last / m1 - 1)
    assert r.loc["AAA", "1D"] == pytest.approx(last / c["AAA"].iloc[-2] - 1)
    assert (r.loc["BBB", list(M.PERIODS)] == 0).all()


def test_live_quotes_override_today():
    c = closes()
    r = M.period_returns(c, quotes={"AAA": (200.0, 190.0)}, today=c.index[-1])
    assert r.loc["AAA", "price"] == 200.0
    assert r.loc["AAA", "1D"] == pytest.approx(200 / 190 - 1)
    assert r.loc["BBB", "price"] == 50.0                 # no quote -> last close


def test_sector_map_covers_all_eleven():
    assert len(M.SECTOR_FUNDS) == 11
    assert {"XLK", "XLF", "XLV"} <= set(M.SECTOR_FUNDS)
