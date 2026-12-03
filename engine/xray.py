"""Portfolio X-ray (Session 8): what a portfolio of funds really holds.

Plain-English tools, all on weekly returns (fund NAVs are struck at different
times of day, so daily correlations between funds are understated):

- `flat_runs`          pre-launch placeholders and stale prices (a NAV that does not move)
- `independent_bets`   PCA: how many independent bets explain 90% of the moves
- `cluster_order`      which funds move together (for the correlation heat map)
- `style_weights`      returns-based style analysis (Sharpe 1992): long-only, sums to 1
- `clone_test`         fit the cheap ETF copy on early years, compare on later years
- `driver_betas`       macro drivers of each fund, per calendar year (standardised betas)
- `yearly_contribution` return and risk contribution of each fund, per calendar year
- `yearly_spreads`     each fund minus the benchmark, per year (return and Sharpe)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weekly_returns(levels: pd.DataFrame) -> pd.DataFrame:
    """Friday-to-Friday simple returns; a fund enters once it has two prices."""
    w = levels.resample("W-FRI").last()
    return w.pct_change(fill_method=None).iloc[1:]


def flat_runs(levels: pd.DataFrame, min_days: int = 10) -> pd.DataFrame:
    """Per column: share of days with exactly 0% change and the longest flat stretch."""
    out = {}
    for c in levels.columns:
        s = levels[c].dropna()
        r = s.pct_change(fill_method=None).iloc[1:]
        zero = r.eq(0)
        run = longest = 0
        for z in zero.to_numpy():
            run = run + 1 if z else 0
            longest = max(longest, run)
        out[c] = {"zero_share": float(zero.mean()) if len(zero) else np.nan,
                  "longest_flat_days": int(longest), "flag": bool(longest >= min_days)}
    return pd.DataFrame(out).T


def _corr_clean(rets: pd.DataFrame) -> pd.DataFrame:
    return rets.dropna(how="any")


def independent_bets(rets: pd.DataFrame, share: float = 0.90) -> dict:
    """PCA on the correlation matrix of common-date returns."""
    r = _corr_clean(rets)
    c = np.corrcoef(r.to_numpy().T)
    vals, vecs = np.linalg.eigh(c)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    explained = vals / vals.sum()
    cum = np.cumsum(explained)
    n_needed = int(np.searchsorted(cum, share) + 1)
    # entropy-based effective number of bets (Meucci-style on PCA variances)
    p = explained[explained > 0]
    enb = float(np.exp(-(p * np.log(p)).sum()))
    return {"explained": explained.tolist(), "cumulative": cum.tolist(), "n_for_share": n_needed,
            "effective_bets": enb, "first_pc_share": float(explained[0]), "n_assets": len(vals),
            "loadings_pc1": dict(zip(r.columns, np.abs(vecs[:, 0]).round(3).tolist()))}


def cluster_order(rets: pd.DataFrame) -> list[str]:
    """Order columns so that funds that move together sit next to each other
    (greedy average-linkage on 1 - correlation; no scipy)."""
    c = _corr_clean(rets).corr()
    clusters = [[k] for k in c.columns]
    d = 1 - c
    while len(clusters) > 1:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = d.loc[clusters[i], clusters[j]].to_numpy().mean()
                if best is None or dist < best[0]:
                    best = (dist, i, j)
        _, i, j = best
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)
    return clusters[0]


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0)


def style_weights(fund: pd.Series, blocks: pd.DataFrame, iters: int = 5000) -> pd.Series:
    """Long-only weights summing to 1 that best track the fund (least squares)."""
    df = pd.concat([fund.rename("_f"), blocks], axis=1).dropna()
    y = df["_f"].to_numpy()
    X = df.drop(columns="_f").to_numpy()
    n = X.shape[1]
    w = np.full(n, 1.0 / n)
    L = np.linalg.norm(X, 2) ** 2  # Lipschitz constant of the gradient
    step = 1.0 / L
    for _ in range(iters):
        grad = X.T @ (X @ w - y)
        w = _project_simplex(w - step * grad)
    return pd.Series(w, index=blocks.columns)


def r_squared(fund: pd.Series, fitted: pd.Series) -> float:
    df = pd.concat([fund, fitted], axis=1).dropna()
    resid = df.iloc[:, 0] - df.iloc[:, 1]
    return float(1 - resid.var() / df.iloc[:, 0].var())


def clone_test(fund: pd.Series, blocks: pd.DataFrame, split: str, clone_fee: float = 0.002) -> dict:
    """Fit the style weights before `split`, then hold that ETF copy (weekly
    rebalanced, minus `clone_fee` a year) after `split` and compare."""
    before = fund.loc[:split]
    w = style_weights(before, blocks.loc[:split])
    after = pd.concat([fund.rename("fund"), blocks], axis=1).loc[split:].dropna()
    after = after.iloc[1:]
    clone = after[blocks.columns] @ w - clone_fee / 52
    years = len(after) / 52.0
    f_cagr = float((1 + after["fund"]).prod() ** (1 / years) - 1)
    c_cagr = float((1 + clone).prod() ** (1 / years) - 1)
    fit_in = r_squared(before, blocks.loc[before.index] @ w)
    return {"weights": w.round(3).to_dict(), "r2_in": fit_in, "fund_cagr_out": f_cagr,
            "clone_cagr_out": c_cagr, "gap_out": f_cagr - c_cagr, "years_out": years,
            "corr_out": float(np.corrcoef(after["fund"], clone)[0, 1])}


def _ols_std_betas(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Standardised betas (1 std move in the driver -> std moves in the fund) and t-stats."""
    ys = (y - y.mean()) / y.std(ddof=1)
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)
    Xc = np.column_stack([np.ones(len(ys)), Xs])
    beta, *_ = np.linalg.lstsq(Xc, ys, rcond=None)
    resid = ys - Xc @ beta
    dof = max(len(ys) - Xc.shape[1], 1)
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(Xc.T @ Xc)
    t = beta / np.sqrt(np.diag(cov))
    r2 = 1 - (resid @ resid) / (ys @ ys)
    return beta[1:], t[1:], float(r2)


def driver_betas(fund: pd.Series, drivers: pd.DataFrame, by_year: bool = True, min_obs: int = 40) -> dict:
    """Standardised betas of a fund on macro drivers: full period and per calendar year."""
    df = pd.concat([fund.rename("_f"), drivers], axis=1).dropna()
    out = {}
    b, t, r2 = _ols_std_betas(df["_f"].to_numpy(), df[drivers.columns].to_numpy())
    out["full"] = {"beta": dict(zip(drivers.columns, b.round(3).tolist())),
                   "t": dict(zip(drivers.columns, t.round(2).tolist())), "r2": round(r2, 3)}
    if by_year:
        out["years"] = {}
        for y, g in df.groupby(df.index.year):
            if len(g) < min_obs:
                continue
            b, t, r2 = _ols_std_betas(g["_f"].to_numpy(), g[drivers.columns].to_numpy())
            out["years"][int(y)] = {"beta": dict(zip(drivers.columns, b.round(3).tolist())),
                                    "t": dict(zip(drivers.columns, t.round(2).tolist())), "r2": round(r2, 3)}
    return out


def yearly_contribution(rets: pd.DataFrame, weights: pd.Series | None = None) -> dict:
    """Portfolio rebalanced to `weights` (default equal) at each year start, drifting within the year.

    Return contribution of fund i in year y = w_i,start * fund return in y (sums to the
    portfolio return). Risk contribution = share of the portfolio's weekly variance
    (w_i * cov(r_i, r_p) / var(r_p), with start-of-year weights; sums to about 100%:
    weights drift within the year, so the shares are an approximation).
    """
    r = rets.dropna(how="any")
    cols = r.columns
    w0 = (pd.Series(1.0 / len(cols), index=cols) if weights is None else weights.reindex(cols).fillna(0))
    w0 = w0 / w0.sum()
    ret_c, risk_c, port = {}, {}, {}
    for y, g in r.groupby(r.index.year):
        growth = (1 + g).cumprod()
        fund_ret = growth.iloc[-1] - 1
        ret_c[int(y)] = (w0 * fund_ret).to_dict()
        pv = (growth * w0).sum(axis=1)
        pr = pv.pct_change(fill_method=None)
        pr.iloc[0] = pv.iloc[0] - 1
        port[int(y)] = float(pv.iloc[-1] - 1)
        var = pr.var()
        risk_c[int(y)] = {c: float(w0[c] * g[c].cov(pr) / var) for c in cols}
    return {"return": ret_c, "risk": risk_c, "portfolio": port}


def yearly_spreads(rets: pd.DataFrame, bench: pd.Series, rf_weekly: float = 0.0) -> dict:
    """Calendar-year return and Sharpe of each column minus the benchmark's."""
    df = pd.concat([rets, bench.rename("_b")], axis=1)
    out = {"return": {}, "sharpe": {}}
    for y, g in df.groupby(df.index.year):
        if len(g) < 40:
            continue
        rr, ss = {}, {}
        bret = (1 + g["_b"].dropna()).prod() - 1
        bsh = (g["_b"].mean() - rf_weekly) / g["_b"].std() * np.sqrt(52)
        for c in rets.columns:
            s = g[c].dropna()
            if len(s) < 40:
                continue
            rr[c] = float((1 + s).prod() - 1 - bret)
            ss[c] = float((s.mean() - rf_weekly) / s.std() * np.sqrt(52) - bsh)
        out["return"][int(y)] = rr
        out["sharpe"][int(y)] = ss
    return out


# --------------------------------------------------------------------------- the makeover (Session 8)
def makeover_weights(train: pd.DataFrame, funds: list[str], core: str, core_weight: float = 0.70,
                     n_satellites: int = 3) -> pd.Series:
    """Core-satellite makeover decided ONLY with `train` (returns up to the decision date).

    Plain English: put `core_weight` in a cheap index fund (`core`); split the rest equally
    among the `n_satellites` funds whose returns moved LEAST like the index in `train`
    (lowest correlation = the funds that add something different). Funds without returns
    in `train` cannot be chosen.
    """
    t = train[funds + [core]].dropna(how="any")
    corr = t[funds].corrwith(t[core]).sort_values()
    sats = list(corr.index[:n_satellites])
    w = pd.Series((1 - core_weight) / n_satellites, index=sats)
    return pd.concat([pd.Series({core: core_weight}), w])


def yearly_rebalanced_nav(rets: pd.DataFrame, weights_for_year) -> pd.Series:
    """NAV (starting at 1) of a portfolio reset each January to `weights_for_year(year)`
    and left to drift within the year. Years for which it returns None are skipped."""
    v, parts = 1.0, []
    for y, g in rets.groupby(rets.index.year):
        w = weights_for_year(int(y))
        if w is None:
            continue
        cols = list(w.index)
        growth = (1 + g[cols].fillna(0.0)).cumprod()
        pv = (growth * w).sum(axis=1) * v
        parts.append(pv)
        v = float(pv.iloc[-1])
    return pd.concat(parts)


def makeover_walk_forward(rets: pd.DataFrame, funds: list[str], core: str, first_year: int,
                          lookback_years: int = 3, core_weight: float = 0.70, n_satellites: int = 3) -> tuple[pd.Series, dict]:
    """Each January from `first_year`, choose the satellites with the trailing `lookback_years`
    only, hold the core-satellite mix for the year. Returns (NAV, {year: weights})."""
    chosen = {}

    def wfy(y):
        if y < first_year:
            return None
        train = rets.loc[f"{y - lookback_years}-01-01":f"{y - 1}-12-31"]
        w = makeover_weights(train, funds, core, core_weight, n_satellites)
        chosen[y] = w.round(3).to_dict()
        return w

    return yearly_rebalanced_nav(rets, wfy), chosen
