"""How much can I lose? Loss numbers a private investor can act on (Session 6).

Every number here comes from the history of one value series (a fund, an index or a rule's NAV):
    loss_profile(nav)   worst day, worst calendar month, worst 12 months, worst calendar year,
                        "a bad year" (the 12-month loss beaten in 95% of all 12-month windows:
                        roughly one year in twenty), the maximum drawdown with its dates, and the
                        longest time under water.
    loss_budget(...)    turn "I can stand to lose EUR X" into "put at most EUR Y in this":
                        Y = X / (|historical max drawdown| x safety factor). The safety factor
                        (default 1.5) says the future can be worse than the past sample.
    euro_losses(...)    the same losses in euros for a given amount.

These are history, not forecasts. A short history (an ETF since 2010) has not lived through a
1929, a 1973-74 or a 2008; use the long US history (`data.us_market_daily`) as the reference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import _clean, drawdown_series, max_drawdown, time_under_water, calendar_year_returns

__all__ = ["loss_profile", "loss_budget", "euro_losses", "LOSS_LABELS"]

LOSS_LABELS = {
    "worst_day": "Worst day",
    "worst_month": "Worst calendar month",
    "worst_12m": "Worst 12 months",
    "bad_year": "A bad year (1 in 20)",
    "worst_year": "Worst calendar year",
    "max_drawdown": "Maximum drawdown (peak to trough)",
}


def _rolling_12m(s: pd.Series) -> pd.Series:
    """Return over each trailing 12-month window (calendar), sampled daily."""
    s = s.dropna()
    ago = s.index - pd.DateOffset(years=1)
    pos = s.index.searchsorted(ago, side="right") - 1  # last date on or before one year ago
    ok = pos >= 0
    base = np.full(len(s), np.nan)
    base[ok] = s.to_numpy()[pos[ok]]
    out = pd.Series(s.to_numpy() / base - 1, index=s.index)
    return out[s.index >= s.index[0] + pd.DateOffset(years=1)]


def loss_profile(nav: pd.Series) -> dict:
    """The loss numbers of a value series (decimals, negative = loss) and their dates."""
    s = _clean(nav)
    r = s.pct_change(fill_method=None).dropna()
    monthly = s.groupby(s.index.to_period("M")).last()
    first_month = s.index[0].to_period("M")
    m_base = monthly.shift(1)
    m_base.loc[first_month] = s.iloc[0]
    m_ret = (monthly / m_base - 1)
    # the first month is partial unless the series starts on its first days; keep it anyway
    r12 = _rolling_12m(s)
    yr = calendar_year_returns(s)
    full = yr.loc[~yr["partial"], "return"]
    dd = drawdown_series(s)
    trough = dd.idxmin()
    peak = s.loc[:trough].idxmax()
    uw = time_under_water(s)
    out = {
        "worst_day": float(r.min()) if len(r) else np.nan,
        "worst_day_date": r.idxmin() if len(r) else None,
        "worst_month": float(m_ret.min()),
        "worst_month_date": m_ret.idxmin().to_timestamp(how="end").normalize(),
        "worst_12m": float(r12.min()) if len(r12) else np.nan,
        "worst_12m_end": r12.idxmin() if len(r12) else None,
        "bad_year": float(r12.quantile(0.05)) if len(r12) else np.nan,
        "worst_year": float(full.min()) if len(full) else np.nan,
        "worst_year_label": int(full.idxmin()) if len(full) else None,
        "max_drawdown": max_drawdown(s),
        "peak_date": peak,
        "trough_date": trough,
        "longest_under_water_years": uw.days / 365.25,
        "under_water_start": uw.start,
        "under_water_end": uw.end,
        "recovered": uw.recovered,
        "share_12m_negative": float((r12 < 0).mean()) if len(r12) else np.nan,
        "years": (s.index[-1] - s.index[0]).days / 365.25,
    }
    return out


def loss_budget(can_lose: float, max_drawdown_: float, safety: float = 1.5, total: float | None = None) -> float:
    """Largest amount to put in a strategy so that a drawdown `safety` times its historical
    worst costs at most `can_lose`. Capped at `total` (the money available) if given."""
    if can_lose < 0:
        raise ValueError("can_lose must be a positive amount")
    if safety < 1:
        raise ValueError("safety should be >= 1: the future can be worse than the past")
    dd = abs(max_drawdown_)
    if dd == 0:
        return float("inf") if total is None else float(total)
    amount = can_lose / (dd * safety)
    return amount if total is None else float(min(amount, total))


def euro_losses(profile: dict, amount: float) -> dict:
    """The loss numbers of `profile` as money lost on `amount` invested at the worst moment."""
    return {k: amount * profile[k] for k in LOSS_LABELS if k in profile and profile[k] == profile[k]}
