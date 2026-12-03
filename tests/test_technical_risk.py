"""Session 6: technical rules, the daily rule backtest, the luck test and the loss numbers.

Synthetic prices with answers checked by hand.
"""

import numpy as np
import pandas as pd
import pytest

from engine import risk
from engine import technical as T


def _px(values, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(np.asarray(values, dtype=float), index=idx, name="X")


def test_sma_and_ema_seeds():
    p = _px([1, 2, 3, 4, 5, 6])
    assert np.isnan(T.sma(p, 3).iloc[1])
    assert T.sma(p, 3).iloc[2] == pytest.approx(2.0)
    e = T.ema(p, 3)  # alpha 0.5, seeded with mean(1,2,3) = 2 at row 2
    assert np.isnan(e.iloc[1])
    assert e.iloc[2] == pytest.approx(2.0)
    assert e.iloc[3] == pytest.approx(0.5 * 4 + 0.5 * 2)
    z = T.ema(p, 3, seed="zero")  # the trap: starts at 0.5*1 = 0.5
    assert z.iloc[0] == pytest.approx(0.5)
    flat = _px([100.0] * 60)
    z200 = T.ema(flat, 200, seed="zero")  # after 60 days still far below a flat price of 100
    assert z200.iloc[-1] < 50
    assert (flat > z200).all()  # 'price above EMA' stuck on


def test_rsi_extremes_and_known_value():
    up = _px(np.arange(1, 30))
    assert T.rsi(up, 14).dropna().eq(100).all()
    # window 2, changes +1, -1, +2: seed ag = (1+0)/2 = .5, al = (0+1)/2 = .5 -> 50 at row 2;
    # row 3: ag = (.5*1 + 2)/2 = 1.25, al = (.5*1 + 0)/2 = .25 -> 100 - 100/(1+5) = 83.33
    p = _px([10, 11, 10, 12])
    r = T.rsi(p, 2)
    assert r.iloc[2] == pytest.approx(50.0)
    assert r.iloc[3] == pytest.approx(100 - 100 / 6)


def test_trend_filter_daily_and_monthly():
    vals = [10] * 5 + [12] * 5 + [8] * 5
    p = _px(vals)
    e = T.trend_filter(p, 5)
    assert np.isnan(e.iloc[3])
    assert e.iloc[5] == 1.0  # 12 > mean(10,10,10,10,12)
    assert e.iloc[10] == 0.0  # 8 < average
    # monthly check: decisions only on month-ends, carried forward
    idx = pd.bdate_range("2020-01-01", "2020-04-30")
    p2 = pd.Series(np.linspace(100, 140, len(idx)), index=idx)
    m = T.trend_filter(p2, 5, check="monthly")
    jan_end = idx[idx.month == 1][-1]
    assert np.isnan(m.loc[:jan_end].iloc[:-1]).all()
    assert m.loc[jan_end] == 1.0


def test_vol_target_caps_and_steps():
    rng = np.random.default_rng(0)
    p = _px(100 * np.cumprod(1 + rng.normal(0, 0.02, 400)))  # ~32% vol
    e = T.vol_target(p, target=0.12, lookback=63, check="daily")
    vals = e.dropna()
    assert vals.max() <= 1.0
    assert np.allclose((vals * 10) % 1, 0, atol=1e-9)  # 10% steps
    assert vals.median() == pytest.approx(0.3, abs=0.11)


def test_buy_the_dip_enters_on_dip_and_exits_above_average():
    vals = [100] * 5 + [101, 102, 103, 104, 105, 104, 102, 100, 101, 104, 106]
    p = _px(vals)
    e = T.buy_the_dip(p, rsi_window=2, entry=10, exit_ma=3, trend_ma=None)
    # RSI(2) by hand: row 10 (-1) ~49, row 11 (-2) ~16, row 12 (-2) ~6.9 < 10 -> in at row 12
    assert e.iloc[11] == 0.0
    assert e.iloc[12] == 1.0
    assert e.iloc[13] == 1.0  # 101 is not above mean(102, 100, 101) = 101
    assert e.iloc[14] == 0.0  # 104 > mean(100, 101, 104): out


def test_trailing_stop_exits_and_reenters():
    vals = [100, 100, 100, 110, 120, 107, 100, 95, 100, 110, 115]
    p = _px(vals)
    e = T.trailing_stop(p, stop=0.10, reentry_ma=3)
    assert e.iloc[2] == 1.0
    assert e.iloc[5] == 0.0  # 107 <= 120 * 0.9 = 108
    assert e.iloc[7] == 0.0
    assert e.iloc[9] == 1.0  # 110 > mean(95,100,110)


def test_monthly_loss_cut_triggers_in_losing_months_and_resets():
    jan = pd.bdate_range("2020-01-01", "2020-01-31")
    feb = pd.bdate_range("2020-02-03", "2020-02-28")
    mar = pd.bdate_range("2020-03-02", "2020-03-31")
    feb_vals = [101, 102, 99.0, 98.9, 105] + [105] * (len(feb) - 5)
    mar_vals = [104, 102.5, 101.8] + [101.8] * (len(mar) - 3)  # peak = Feb's close 105: 102.5 is 2.4% below, 101.8 is 3.05%
    p = pd.Series([100.0] * len(jan) + feb_vals + mar_vals, index=jan.append(feb).append(mar))
    e = T.monthly_loss_cut(p, threshold=0.03, cut=0.30)
    assert np.isnan(e.loc[:jan[-2]]).all()  # starts at the first month-end
    assert e.loc[jan[-1]] == 1.0
    assert e.loc[feb[2]] == 1.0  # 99 is only 2.9% below the month's high of 102
    assert e.loc[feb[3]] == pytest.approx(0.7)  # 98.9 <= 102 * 0.97: cut
    assert e.loc[feb[4]] == pytest.approx(0.7)  # stays cut for the rest of the month, even at 105
    assert e.loc[feb[-1]] == 1.0  # the month-end decision is for the next month
    # March: last month's close (105) is higher than anything in March, so it is the peak
    assert e.loc[mar[0]] == 1.0 and e.loc[mar[1]] == 1.0  # 104 and 102.5: less than 3% below 105
    assert e.loc[mar[2]] == pytest.approx(0.7)  # 101.8 <= 105 * 0.97 = 101.85: cut
    assert e.loc[mar[-1]] == 1.0
    up = pd.Series([100.0] * len(jan) + [100, 110, 106.6] + [106.6] * (len(feb) - 3), index=jan.append(feb))
    e_up = T.monthly_loss_cut(up, threshold=0.03, cut=0.30)
    assert e_up.loc[feb[2]] == pytest.approx(0.7)  # 3.1% below the month's high of 110, though the month is still up
    e50 = T.monthly_loss_cut(p, threshold=0.03, cut=0.50)
    assert e50.loc[feb[3]] == pytest.approx(0.5)
    # honest timing: the cut decided at the close of feb[3] is held from feb[4]
    res = T.rule_backtest(p, e, lag=1, cost_bps=0)
    assert res.held.loc[feb[3]] == pytest.approx(1.0)
    assert res.held.loc[feb[4]] == pytest.approx(0.7)
    with pytest.raises(ValueError):
        T.monthly_loss_cut(p, threshold=3, cut=0.3)


def test_rule_backtest_lag_costs_and_drift():
    p = _px([100, 110, 121, 121])
    e = pd.Series([1.0, 1.0, 1.0, 1.0], index=p.index)
    res = T.rule_backtest(p, e, lag=1, cost_bps=0)
    assert res.nav.iloc[-1] == pytest.approx(121.0)  # base row 0 (decision day), earns rows 1-3
    # exposure switches to 0 at row 1 (decided), held from row 2 with lag 1
    e2 = pd.Series([1.0, 0.0, 0.0, 0.0], index=p.index)
    r_honest = T.rule_backtest(p, e2, lag=1, cost_bps=0)
    r_trap = T.rule_backtest(p, e2, lag=0, cost_bps=0)
    assert r_honest.nav.iloc[-1] == pytest.approx(110.0)  # earned row 1's +10%
    assert r_trap.nav.iloc[-1] == pytest.approx(100.0)  # out from row 1 with row 1's own close
    # costs: one exit of 100% at 50 bps
    r_cost = T.rule_backtest(p, e2, lag=1, cost_bps=50)
    assert r_cost.nav.iloc[-1] == pytest.approx(110 * (1 - 0.005))
    assert len(r_cost.trades) == 1
    # partial exposure drifts: 50% in an asset that doubles, cash flat -> 2/3 held after
    p3 = _px([100, 200, 200])
    e3 = pd.Series(0.5, index=p3.index)
    r3 = T.rule_backtest(p3, e3, lag=1)
    assert r3.held.iloc[-1] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        T.rule_backtest(p, pd.Series(-0.5, index=p.index))


def test_daily_cash_returns_accrue_calendar_days():
    idx = pd.DatetimeIndex(["2024-01-05", "2024-01-08"])  # Fri -> Mon = 3 days
    rate = pd.Series([3.6], index=[pd.Timestamp("2024-01-01")])
    c = T.daily_cash_returns(rate, idx)
    assert c.iloc[1] == pytest.approx(0.036 * 3 / 360)


def test_luck_test_shapes_and_rule_row():
    rng = np.random.default_rng(1)
    p = _px(100 * np.cumprod(1 + rng.normal(0.0003, 0.01, 1500)))
    e = T.trend_filter(p, 50)
    lt = T.luck_test(p, e, n=20, cost_bps=5)
    assert len(lt) == 21 and lt["is_rule"].iloc[0] and not lt["is_rule"].iloc[1:].any()
    assert lt["max_drawdown"].le(0).all()


def test_loss_profile_and_budget():
    idx = pd.bdate_range("2020-01-01", periods=600)
    vals = np.concatenate([np.linspace(100, 150, 300), np.linspace(150, 90, 100), np.linspace(90, 160, 200)])
    nav = pd.Series(vals, index=idx)
    lp = risk.loss_profile(nav)
    assert lp["max_drawdown"] == pytest.approx(90 / 150 - 1)
    assert lp["peak_date"] == idx[299]
    assert lp["worst_12m"] <= lp["bad_year"]
    assert risk.loss_budget(20_000, -0.40, safety=1.5) == pytest.approx(20_000 / 0.6)
    assert risk.loss_budget(20_000, -0.10, safety=1.5, total=100_000) == 100_000
    eur = risk.euro_losses(lp, 100_000)
    assert eur["max_drawdown"] == pytest.approx(-40_000)
