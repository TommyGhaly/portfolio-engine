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


def issuer_sheet(rows):
    """Mimic the issuer's spreadsheet: header lines, then a Name/Ticker/.../Weight table."""
    head = [["Fund Name:", "Some Sector SPDR ETF", None, None, None],
            ["Ticker Symbol:", "XLK", None, None, None],
            [None, None, None, None, None],
            ["Name", "Ticker", "Identifier", "SEDOL", "Weight"]]
    return pd.DataFrame(head + rows)


def test_parse_fund_holdings_keeps_stocks_and_normalizes():
    raw = issuer_sheet([["APPLE INC", "AAPL", "x", "y", 30.0],
                        ["BERKSHIRE HATHAWAY INC CL B", "BRK.B", "x", "y", 10.0],
                        ["US DOLLAR", "CASH_USD", "x", "y", 1.0],          # cash line: dropped
                        ["E-MINI FUTURE", "-", "x", "y", 0.5],             # futures: dropped
                        [None, None, None, None, None]])
    h = M.parse_fund_holdings(raw)
    assert h["symbol"].tolist() == ["AAPL", "BRK-B"]                       # Yahoo-style ticker
    assert h["weight"].sum() == pytest.approx(1)
    assert h.loc[0, "weight"] == pytest.approx(0.75)


def test_index_map_scales_by_sector_weight_and_falls_back():
    def fake(fund):
        if fund == "XLE":
            raise OSError("offline")                                        # this fund's file is unreachable
        return pd.DataFrame({"symbol": [f"{fund}1", f"{fund}2"], "name": ["a", "b"], "weight": [0.6, 0.4]})

    orig = M.top_holdings
    M.top_holdings = lambda fund, n=10: pd.DataFrame({"symbol": ["XOM"], "name": ["Exxon"], "weight": [0.2]})
    try:
        w = {f: 1 / 11 for f in M.SECTOR_FUNDS}
        m = M.index_map(w, holdings_fn=fake)
    finally:
        M.top_holdings = orig
    assert set(m["fund"]) == set(M.SECTOR_FUNDS)                            # every sector present
    assert m["index_weight"].sum() == pytest.approx(1)
    xlk1 = m.set_index("symbol").loc["XLK1"]
    assert xlk1["index_weight"] == pytest.approx(0.6 / 11)
    assert m.set_index("symbol").loc["XOM", "weight"] == pytest.approx(1)  # fallback renormalized


def test_contributions_add_up_to_the_index_move():
    m = pd.DataFrame({"symbol": ["A", "B", "C"], "name": ["a", "b", "c"], "sector": ["x"] * 3,
                      "index_weight": [0.5, 0.3, 0.2], "1D": [0.02, -0.01, 0.0]})
    c = M.contributions(m, "1D")
    assert c["symbol"].tolist() == ["A", "C", "B"]                        # biggest lift first
    assert c.loc[0, "contribution"] == pytest.approx(0.01)
    assert c["contribution"].sum() == pytest.approx(0.5 * 0.02 - 0.3 * 0.01)


def test_segments_merge_small_pieces():
    d = pd.DataFrame({"sym": list("ABCDE"), "w": [50, 30, 15, 3, 2], "r": [0.01, -0.02, 0.0, 0.04, -0.02]})
    seg = M.segments(d, "w", "r", "sym", min_share=0.05)
    assert seg["label"].tolist() == ["A", "B", "C", "+2 more"]
    assert seg["share"].sum() == pytest.approx(1)
    other = seg.iloc[-1]
    assert other["count"] == 2 and other["share"] == pytest.approx(0.05)
    assert other["ret"] == pytest.approx((0.04 * 3 - 0.02 * 2) / 5)        # weighted average move
