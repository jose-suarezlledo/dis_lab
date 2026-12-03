"""Simple long-only trading rules a private investor can run (Session 6: algorithmic trading).

Every rule here answers one question each day (or each month): *how much of my money should be
in this asset tomorrow, between 0% and 100%?* The rest sits in cash (T-bills). There is no short
selling and no leverage, on purpose: they are the rules a student can actually run in a broker
account with one ETF and a calendar reminder.

The rules (plain English; parameters in brackets):
    trend_filter   Hold the asset while its price is above its 200-day average; cash otherwise.
                   [window, check = "daily" or "monthly"]
    golden_cross   Hold the asset while the 50-day average is above the 200-day average.
                   [fast, slow]
    vol_target     Hold less when markets are turbulent: exposure = target vol / recent vol,
                   capped at 100%, reviewed once a month, rounded to 10% steps.
                   [target, lookback, step]
    buy_the_dip    Connors-style: when the asset is above its 200-day average and its 2-day RSI
                   falls below 10, buy; sell when the price closes above its 5-day average.
                   [rsi_window, entry, exit_ma, trend_ma]
    trailing_stop  Hold the asset; sell after a fall of X% from the highest close since you
                   bought; buy back when the price closes above its 50-day average.
                   [stop, reentry_ma]
    monthly_loss_cut  Hold 100%; once the price is X% below the higher of last month's close and
                   this month's high, hold only 70% (or 50%, 30%) until the month ends (Session 7;
                   the Session 9 drawdown-management idea). [threshold, cut]
    combine()     Multiply two exposures (e.g. trend filter x vol target).

Timing ("signal today, money moves from tomorrow"). An exposure dated *t* uses closing prices up
to and including *t*, so it is known after the close of *t*.
    lag=1 (default, honest): it earns the asset's return from day *t+1* onward (as if traded at
          or near the close of *t*: a market-on-close order, or tomorrow's open, which is close).
    lag=2 (conservative): you see the signal in the evening and trade at tomorrow's close;
          it earns from day *t+2*. Fast rules (buy the dip) lose a lot here; slow ones barely move.
    lag=0 (the trap): it earns day *t*'s own return, using day *t*'s close to decide.

Costs: one-way basis points on the value traded, charged when the exposure changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import years_between

__all__ = [
    "sma", "ema", "rsi", "realized_vol",
    "trend_filter", "golden_cross", "vol_target", "buy_the_dip", "trailing_stop", "monthly_loss_cut", "combine",
    "buy_and_hold", "RULES", "RuleResult", "rule_backtest", "luck_test", "daily_cash_returns",
]


# --------------------------------------------------------------------------- indicators


def _series(price: pd.Series) -> pd.Series:
    if not isinstance(price, pd.Series):
        raise TypeError("price must be a pandas Series (one asset)")
    return price.dropna().astype(float)


def sma(price: pd.Series, window: int) -> pd.Series:
    """Simple moving average of the last `window` closes (NaN until there are `window` closes)."""
    if window < 2:
        raise ValueError("window must be >= 2")
    return price.rolling(window, min_periods=window).mean()


def ema(price: pd.Series, span: int, seed: str = "sma") -> pd.Series:
    """Exponential moving average with alpha = 2 / (span + 1).

    seed="sma":  the first value is the simple average of the first `span` closes (standard).
    seed="zero": the recursion starts from 0, as in the classic spreadsheet. A TRAP: the average
                 stays far below the price for hundreds of days, so "price above EMA" is stuck on.
    """
    if span < 2:
        raise ValueError("span must be >= 2")
    p = price.astype(float)
    a = 2.0 / (span + 1.0)
    out = np.full(len(p), np.nan)
    x = p.to_numpy()
    if seed == "zero":
        prev = 0.0
        for i, v in enumerate(x):
            if np.isnan(v):
                out[i] = prev
                continue
            prev = a * v + (1 - a) * prev
            out[i] = prev
        return pd.Series(out, index=p.index, name=price.name)
    if seed != "sma":
        raise ValueError("seed must be 'sma' or 'zero'")
    valid = np.flatnonzero(~np.isnan(x))
    if len(valid) < span:
        return pd.Series(out, index=p.index, name=price.name)
    start = valid[span - 1]
    prev = float(np.nanmean(x[valid[0]:start + 1]))
    out[start] = prev
    for i in range(start + 1, len(x)):
        v = x[i]
        if not np.isnan(v):
            prev = a * v + (1 - a) * prev
        out[i] = prev
    return pd.Series(out, index=p.index, name=price.name)


def rsi(price: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index, 0-100 (100 = only up days in the window).

    Average gain and loss use Wilder's smoothing (alpha = 1/window), seeded with the simple
    average of the first `window` changes.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    p = _series(price)
    d = p.diff()
    gain = d.clip(lower=0.0).to_numpy()
    loss = (-d).clip(lower=0.0).to_numpy()
    n = len(p)
    out = np.full(n, np.nan)
    if n <= window:
        return pd.Series(out, index=p.index, name=price.name)
    ag = gain[1:window + 1].mean()
    al = loss[1:window + 1].mean()

    def value(g: float, l_: float) -> float:
        if l_ == 0:
            return 100.0 if g > 0 else 50.0
        return 100.0 - 100.0 / (1.0 + g / l_)

    out[window] = value(ag, al)
    for i in range(window + 1, n):
        ag = (ag * (window - 1) + gain[i]) / window
        al = (al * (window - 1) + loss[i]) / window
        out[i] = value(ag, al)
    return pd.Series(out, index=p.index, name=price.name).reindex(price.index)


def realized_vol(price: pd.Series, lookback: int = 63, periods_per_year: int = 252) -> pd.Series:
    """Annualized volatility of daily returns over the last `lookback` days."""
    r = price.pct_change(fill_method=None)
    return r.rolling(lookback, min_periods=lookback).std() * np.sqrt(periods_per_year)


# --------------------------------------------------------------------------- rules -> exposure


def _month_end_mask(index: pd.DatetimeIndex) -> np.ndarray:
    """True on the last available day of each calendar month (never on the sample's last day
    unless the month has ended, which we cannot know: the last row is treated as a month-end
    only if the next calendar day is in a new month)."""
    s = pd.Series(index.to_period("M"), index=index)
    last = np.array(s.ne(s.shift(-1)), dtype=bool)  # a writable copy (pandas 3 returns read-only views)
    if len(index):
        nxt = index[-1] + pd.Timedelta(days=1)
        last[-1] = nxt.month != index[-1].month
    return last


def _monthly_hold(raw: pd.Series) -> pd.Series:
    """Keep only month-end decisions and carry them through the next month."""
    mask = _month_end_mask(raw.index)
    held = raw.where(mask).ffill()
    return held


def buy_and_hold(price: pd.Series) -> pd.Series:
    """100% in the asset every day it has a price."""
    p = _series(price)
    return pd.Series(1.0, index=p.index, name="exposure").reindex(price.index)


def trend_filter(price: pd.Series, window: int = 200, check: str = "daily", band: float = 0.0) -> pd.Series:
    """1 while the close is above its `window`-day average, 0 below (NaN before the average exists).

    check="monthly": look only at the last trading day of each month (fewer trades, later exits).
    band: a buffer, e.g. 0.02 = exit only 2% below the average and re-enter only 2% above it.
    """
    if check not in ("daily", "monthly"):
        raise ValueError("check must be 'daily' or 'monthly'")
    p = _series(price)
    avg = sma(p, window)
    if band <= 0:
        raw = (p > avg).astype(float).where(avg.notna())
    else:
        x = np.full(len(p), np.nan)
        state = np.nan
        pv, av = p.to_numpy(), avg.to_numpy()
        for i in range(len(p)):
            if np.isnan(av[i]):
                continue
            if np.isnan(state):
                state = 1.0 if pv[i] > av[i] else 0.0
            elif state == 1.0 and pv[i] < av[i] * (1 - band):
                state = 0.0
            elif state == 0.0 and pv[i] > av[i] * (1 + band):
                state = 1.0
            x[i] = state
        raw = pd.Series(x, index=p.index)
    if check == "monthly":
        raw = _monthly_hold(raw)
    return raw.rename("exposure").reindex(price.index)


def golden_cross(price: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    """1 while the `fast`-day average is above the `slow`-day average ("golden cross"), else 0."""
    if fast >= slow:
        raise ValueError("fast must be shorter than slow")
    p = _series(price)
    f, s = sma(p, fast), sma(p, slow)
    return (f > s).astype(float).where(s.notna()).rename("exposure").reindex(price.index)


def vol_target(price: pd.Series, target: float = 0.12, lookback: int = 63, cap: float = 1.0,
               step: float = 0.10, check: str = "monthly") -> pd.Series:
    """Exposure = target / recent annualized volatility, capped at `cap` (no leverage at 1.0).

    Reviewed at month-ends by default and rounded down to `step` (10% steps), so a private
    investor trades about once a month and only when the change is worth it.
    """
    if target <= 0 or cap <= 0:
        raise ValueError("target and cap must be positive")
    p = _series(price)
    vol = realized_vol(p, lookback)
    raw = (target / vol).clip(upper=cap)
    if step and step > 0:
        raw = np.floor(raw / step + 1e-9) * step
    raw = raw.where(vol.notna())
    if check == "monthly":
        raw = _monthly_hold(raw)
    return raw.rename("exposure").reindex(price.index)


def buy_the_dip(price: pd.Series, rsi_window: int = 2, entry: float = 10.0, exit_ma: int = 5,
                trend_ma: int | None = 200) -> pd.Series:
    """Connors-style short-term dip buying, long only.

    Enter (1) when the close is above its `trend_ma`-day average (if given) and the
    `rsi_window`-day RSI is below `entry`; exit (0) when the close is above its `exit_ma`-day
    average. Holds for a few days at a time, so it is in the market only part of the time.
    """
    p = _series(price)
    r = rsi(p, rsi_window).to_numpy()
    ex = sma(p, exit_ma).to_numpy()
    tr = sma(p, trend_ma).to_numpy() if trend_ma else np.zeros(len(p))
    pv = p.to_numpy()
    out = np.full(len(p), np.nan)
    state = 0.0
    for i in range(len(p)):
        if np.isnan(r[i]) or np.isnan(ex[i]) or (trend_ma and np.isnan(tr[i])):
            continue
        if state == 0.0:
            if r[i] < entry and (not trend_ma or pv[i] > tr[i]):
                state = 1.0
        else:
            if pv[i] > ex[i]:
                state = 0.0
        out[i] = state
    return pd.Series(out, index=p.index, name="exposure").reindex(price.index)


def trailing_stop(price: pd.Series, stop: float = 0.10, reentry_ma: int = 50) -> pd.Series:
    """Hold; sell after a fall of `stop` (e.g. 10%) from the highest close since entry;
    buy back when the close is above its `reentry_ma`-day average.

    Starts invested on the first day the re-entry average exists.
    """
    if not 0 < stop < 1:
        raise ValueError("stop must be between 0 and 1, e.g. 0.10 for 10%")
    p = _series(price)
    ma = sma(p, reentry_ma).to_numpy()
    pv = p.to_numpy()
    out = np.full(len(p), np.nan)
    state, peak = np.nan, np.nan
    for i in range(len(p)):
        if np.isnan(ma[i]):
            continue
        if np.isnan(state):
            state, peak = 1.0, pv[i]
        elif state == 1.0:
            peak = max(peak, pv[i])
            if pv[i] <= peak * (1 - stop):
                state = 0.0
        else:
            if pv[i] > ma[i]:
                state, peak = 1.0, pv[i]
        out[i] = state
    return pd.Series(out, index=p.index, name="exposure").reindex(price.index)


def monthly_loss_cut(price: pd.Series, threshold: float = 0.03, cut: float = 0.30) -> pd.Series:
    """Hold 100%; once the within-month drawdown exceeds `threshold` (e.g. 3%), hold only
    1 - `cut` (e.g. 70%) until the month ends; back to 100% at the start of the next month.

    Within-month drawdown = close / peak - 1, where peak = the higher of last month's final close
    and the highest close so far this month (the instructor's definition, 3 Dec 2026). The cut is
    decided at the close that crosses the threshold and, like every rule here, takes effect from
    the next day (lag 1). The Session 9 original applied it on the same day: that look-ahead is
    where its edge over buy-and-hold came from. The decision taken on a month's last day is
    always 100% (a new month starts). Starts at the first month-end in the data.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1, e.g. 0.03 for 3%")
    if not 0 < cut <= 1:
        raise ValueError("cut must be between 0 and 1, e.g. 0.30 to hold 70%")
    p = _series(price)
    pv = p.to_numpy()
    me = _month_end_mask(p.index)
    out = np.full(len(p), np.nan)
    base = peak = np.nan
    hit = False
    for i in range(len(p)):
        if np.isnan(base):
            if me[i]:
                base = peak = pv[i]
                out[i] = 1.0
            continue
        peak = max(peak, pv[i])
        if not hit and pv[i] <= peak * (1 - threshold):
            hit = True
        if me[i]:
            out[i] = 1.0
            base = peak = pv[i]
            hit = False
        else:
            out[i] = 1.0 - cut if hit else 1.0
    return pd.Series(out, index=p.index, name="exposure").reindex(price.index)


def combine(a: pd.Series, b: pd.Series) -> pd.Series:
    """Product of two exposures (e.g. trend filter 0/1 x vol target 0-1). NaN if either is NaN."""
    return (a * b).rename("exposure")


RULES = {
    "buy_and_hold": buy_and_hold,
    "trend_filter": trend_filter,
    "golden_cross": golden_cross,
    "vol_target": vol_target,
    "buy_the_dip": buy_the_dip,
    "trailing_stop": trailing_stop,
    "monthly_loss_cut": monthly_loss_cut,
}


# --------------------------------------------------------------------------- backtest


def daily_cash_returns(rate_pct: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Daily return of cash earning a quoted annual rate in % (e.g. FRED DTB3), on `index`.

    Each day earns the last known rate × calendar days elapsed / 360.
    """
    rate = rate_pct.dropna().sort_index()
    r = rate.reindex(index.union(rate.index)).ffill().reindex(index)
    days = pd.Series(index, index=index).diff().dt.days.fillna(0).to_numpy()
    prev_rate = r.shift(1).to_numpy()
    out = np.nan_to_num(prev_rate / 100.0 * days / 360.0, nan=0.0)
    return pd.Series(out, index=index, name="CASH")


@dataclass(frozen=True)
class RuleResult:
    nav: pd.Series  # value, net of costs, base `start_value`
    returns: pd.Series  # daily net returns (first day 0)
    exposure: pd.Series  # the exposure decided each day (as given, before the lag)
    held: pd.Series  # the exposure actually held during each day (after lag and drift)
    trades: pd.Series  # |change in exposure| on each trade day
    lag: int
    cost_bps: float
    time_in_market: float  # average exposure held
    trades_per_year: float
    annual_turnover: float  # one-way, fraction of NAV per year
    annual_cost: float  # fraction of NAV per year


def rule_backtest(price: pd.Series, exposure: pd.Series, cash_returns: pd.Series | None = None,
                  lag: int = 1, cost_bps: float = 5.0, start: str | None = None, end: str | None = None,
                  start_value: float = 100.0, name: str = "Rule") -> RuleResult:
    """Daily NAV of "x% in the asset, the rest in cash", with the exposure decided by a rule.

    lag=1 (honest): the exposure decided with the close of day t earns the return of day t+1
    onwards. lag=2 (conservative): it earns from day t+2 (see it tonight, trade tomorrow at the
    close). lag=0 is the look-ahead trap: the exposure earns the return of the same day whose
    close decided it.

    The exposure drifts with prices between trades (a 60% position that rises becomes 62%);
    a trade happens only when the rule's exposure changes, from the drifted weight to the new
    one, and pays `cost_bps` one-way on the value traded. Entering the first position is free.
    """
    if lag not in (0, 1, 2, 3, 5):
        raise ValueError("lag must be 0 (trap), 1 (honest), 2 (conservative) or a small integer")
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative")
    p = _series(price)
    e = exposure.reindex(p.index)
    if ((e < -1e-12) | (e > 1 + 1e-9)).any():
        raise ValueError("exposure must be between 0 and 1: long only, no leverage")
    r = p.pct_change(fill_method=None)
    if cash_returns is None:
        rc = pd.Series(0.0, index=p.index)
    else:
        rc = cash_returns.reindex(p.index)
        if rc.isna().any():
            rc = rc.fillna(0.0)
    held_target = e.shift(lag)
    df = pd.DataFrame({"r": r, "rc": rc, "w": held_target}).loc[start:end]
    if not df["w"].notna().any():
        raise ValueError("the rule never had enough history to decide in this window")
    first = df.index.get_loc(df["w"].first_valid_index())
    df = df.iloc[max(first - 1, 0):]  # the base row is the day the first decision is known
    if len(df) < 2:
        raise ValueError("the window is too short for this rule")
    w_t = df["w"].ffill().bfill().to_numpy()
    ra = df["r"].fillna(0.0).to_numpy()
    rcv = df["rc"].to_numpy()
    n = len(df)
    nav = np.empty(n)
    ret = np.zeros(n)
    held = np.empty(n)
    trade = np.zeros(n)
    cost_rate = cost_bps / 10_000
    nav[0] = start_value
    w_now = w_t[0]  # first position is free
    held[0] = w_now
    target_prev = w_t[0]
    for t in range(1, n):
        cost = 0.0
        if abs(w_t[t] - target_prev) > 1e-12:  # the rule changed its mind: trade to the new target
            traded = abs(w_t[t] - w_now)
            trade[t] = traded
            cost = traded * cost_rate
            w_now = w_t[t]
            target_prev = w_t[t]
        held[t] = w_now
        gross = w_now * ra[t] + (1 - w_now) * rcv[t]
        ret[t] = (1 + gross) * (1 - cost) - 1
        nav[t] = nav[t - 1] * (1 + ret[t])
        denom = w_now * (1 + ra[t]) + (1 - w_now) * (1 + rcv[t])
        w_now = w_now * (1 + ra[t]) / denom if denom > 0 else w_now
    idx = df.index
    years = years_between(idx[0], idx[-1])
    trades = pd.Series(trade, index=idx)
    trades = trades[trades > 1e-12]
    return RuleResult(
        nav=pd.Series(nav, index=idx, name=name),
        returns=pd.Series(ret, index=idx, name=name),
        exposure=e,
        held=pd.Series(held, index=idx, name=name),
        trades=trades,
        lag=lag,
        cost_bps=cost_bps,
        time_in_market=float(np.mean(held)),
        trades_per_year=float(len(trades) / years) if years > 0 else np.nan,
        annual_turnover=float(trades.sum() / years) if years > 0 else np.nan,
        annual_cost=float(trades.sum() * cost_rate / years) if years > 0 else np.nan,
    )


# --------------------------------------------------------------------------- luck test


def luck_test(price: pd.Series, exposure: pd.Series, cash_returns: pd.Series | None = None,
              n: int = 300, lag: int = 1, cost_bps: float = 5.0, start: str | None = None,
              end: str | None = None, seed: int = 7, min_shift_days: int = 252) -> pd.DataFrame:
    """Is the rule better than luck? Compare it with `n` "monkeys" that have the same habits.

    Each monkey holds exactly the rule's sequence of positions (same time in the market, same
    number of trades, same holding periods) but shifted in time by a random number of days
    (wrapping around the window), so its timing is random. If the rule's timing has value,
    it should beat most monkeys. Returns one row per monkey (CAGR, max drawdown, Sharpe at
    rf = 0 vs cash) plus the rule itself in the first row (`is_rule` = True).
    """
    from .metrics import cagr, max_drawdown

    base = rule_backtest(price, exposure, cash_returns, lag=lag, cost_bps=cost_bps, start=start, end=end)
    held_target = exposure.reindex(price.index).shift(lag).loc[base.nav.index].ffill().fillna(0.0)
    m = len(held_target)
    rng = np.random.default_rng(seed)
    lo = min(min_shift_days, max(1, m // 4))
    shifts = rng.integers(lo, max(lo + 1, m - lo), size=n)
    rows = []

    def summarize(res: RuleResult, is_rule: bool, shift: int) -> dict:
        excess = res.returns - (0.0 if cash_returns is None else cash_returns.reindex(res.returns.index).fillna(0.0))
        sd = excess.std()
        return {
            "is_rule": is_rule,
            "shift_days": shift,
            "cagr": cagr(res.nav),
            "max_drawdown": max_drawdown(res.nav),
            "sharpe": float(excess.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
        }

    rows.append(summarize(base, True, 0))
    vals = held_target.to_numpy()
    for k in shifts:
        shifted = pd.Series(np.roll(vals, int(k)), index=held_target.index)
        res = rule_backtest(price, shifted, cash_returns, lag=0, cost_bps=cost_bps,
                            start=held_target.index[0], end=held_target.index[-1])
        rows.append(summarize(res, False, int(k)))
    return pd.DataFrame(rows)
