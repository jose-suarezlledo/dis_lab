"""Session 7: is a backtest believable, and how long can a good strategy disappoint?

Three groups of tools, each in plain words first:

Too many tries (multiple testing)
- noise_strategies:      strategies with no edge at all (true Sharpe 0); the best of many still looks great.
- expected_max_sharpe:   the best Sharpe you should *expect* from N tries of strategies with no edge.
- probabilistic_sharpe:  PSR = probability that the true Sharpe is above a hurdle, given the sample
                         length, skewness and fat tails (Bailey & López de Prado, 2012).
- deflated_sharpe:       DSR = PSR with the hurdle raised to the best Sharpe luck would give after N tries
                         (Bailey & López de Prado, 2014).
- min_track_record_years: years of data needed before a Sharpe is distinguishable from a hurdle.
- in_out_table:          every variant's Sharpe before and after a split date.
- pbo:                   probability of backtest overfitting (combinatorially symmetric cross-validation,
                         Bailey, Borwein, López de Prado & Zhu, 2017): how often the in-sample winner
                         ranks below the median out of sample.
- walk_forward:          choose the best variant using only the past, trade it for the next period, repeat.

Survival (what the future may look like)
- block_bootstrap_paths: resample history in blocks (keeps calm and crisis stretches together).
- bootstrap_cone:        percentiles of the future NAV, the drawdowns and the odds of losing.
- prob_trailing:         odds that a strategy *with* a real edge still trails its benchmark after T years.
- lag_odds_bootstrap:    the same, from the actual return history of a strategy and its benchmark.

Every function takes periodic simple returns (daily unless `ppy` says otherwise) so it works for any
strategy: an engine backtest, a fund's NAV, or a student's own lab.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

__all__ = [
    "EULER_GAMMA", "noise_strategies", "sharpe_of", "expected_max_sharpe", "probabilistic_sharpe",
    "deflated_sharpe", "min_track_record_years", "in_out_table", "pbo", "walk_forward",
    "block_bootstrap_paths", "bootstrap_cone", "prob_trailing", "lag_odds_bootstrap", "norm_cdf", "norm_ppf",
]

EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------- normal distribution (no scipy)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, refined by one Newton step)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be strictly between 0 and 1")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
         -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
         -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
         4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= 1 - lo:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    e = norm_cdf(x) - p  # one Newton step
    return x - e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)


# --------------------------------------------------------------------------- too many tries


def noise_strategies(n: int = 1000, years: float = 10.0, ppy: int = 252, vol: float = 0.15,
                     seed: int = 7, start: str = "2000-01-03") -> pd.DataFrame:
    """`n` strategies whose true Sharpe is exactly 0: independent normal daily returns, mean 0.

    Columns are strategies, rows business days. Any Sharpe you measure on them is luck.
    """
    rng = np.random.default_rng(seed)
    t = int(round(years * ppy))
    idx = pd.bdate_range(start, periods=t)
    x = rng.normal(0.0, vol / math.sqrt(ppy), size=(t, n))
    return pd.DataFrame(x, index=idx, columns=[f"noise_{i:04d}" for i in range(n)])


def sharpe_of(returns: pd.Series | pd.DataFrame, ppy: int = 252, rf: float = 0.0):
    """Annualized Sharpe of periodic returns: mean excess / std × sqrt(ppy). `rf` is annual.

    This is the arithmetic Sharpe used by PSR/DSR (the course's headline Sharpe in `metrics.sharpe`
    uses CAGR; the two differ slightly; tests of significance need the arithmetic one).
    """
    ex = returns - rf / ppy
    return ex.mean() / ex.std(ddof=1) * math.sqrt(ppy)


def expected_max_sharpe(n_trials: float, sharpe_std: float, mean: float = 0.0) -> float:
    """Expected best Sharpe among `n_trials` independent tries whose Sharpe estimates have spread `sharpe_std`.

    E[max] ≈ mean + std × ((1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N·e))), γ = Euler–Mascheroni
    (Bailey & López de Prado, 2014). With no edge, `sharpe_std` ≈ 1/sqrt(years) for an annualized Sharpe.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if n_trials == 1:
        return float(mean)
    z1 = norm_ppf(1 - 1 / n_trials)
    z2 = norm_ppf(1 - 1 / (n_trials * math.e))
    return float(mean + sharpe_std * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def _moments(r: pd.Series) -> tuple[float, float, float, int]:
    r = pd.Series(r).dropna()
    n = len(r)
    sd = r.std(ddof=1)
    sr = r.mean() / sd  # per period
    z = (r - r.mean()) / r.std(ddof=0)
    skew = float((z**3).mean())
    kurt = float((z**4).mean())  # not excess: normal = 3
    return float(sr), skew, kurt, n


def probabilistic_sharpe(returns: pd.Series, sr_hurdle: float = 0.0, ppy: int = 252) -> float:
    """PSR: probability that the *true* annualized Sharpe exceeds `sr_hurdle` (annualized), given
    the sample's length, skewness and kurtosis (Bailey & López de Prado, 2012).

    PSR = Φ( (SR − SR*) √(n − 1) / √(1 − γ3·SR + (γ4 − 1)/4 · SR²) ), all per period.
    Pass excess returns (over cash) to test against a Sharpe hurdle.
    """
    sr, g3, g4, n = _moments(returns)
    sr_star = sr_hurdle / math.sqrt(ppy)
    den = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
    if n < 3 or den <= 0:
        return float("nan")
    return norm_cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(den))


def deflated_sharpe(returns: pd.Series, n_trials: float, trials_sharpe_std: float | None = None,
                    ppy: int = 252) -> tuple[float, float]:
    """DSR: PSR against the best Sharpe that luck alone would produce after `n_trials` tries.

    `trials_sharpe_std` is the spread (annualized) of the Sharpe ratios of all variants tried; if not
    given, the spread expected under no edge (≈ 1/sqrt(years)) is used. Returns (DSR, hurdle).
    """
    r = pd.Series(returns).dropna()
    years = len(r) / ppy
    sd = trials_sharpe_std if trials_sharpe_std is not None else 1 / math.sqrt(years)
    hurdle = expected_max_sharpe(n_trials, sd)
    return probabilistic_sharpe(r, hurdle, ppy), hurdle


def min_track_record_years(sharpe: float, sr_hurdle: float = 0.0, confidence: float = 0.95,
                           skew: float = 0.0, kurt: float = 3.0, ppy: int = 252) -> float:
    """Years of data needed before an annualized Sharpe of `sharpe` is above `sr_hurdle` with `confidence`
    (Bailey & López de Prado, 2012). Normal returns by default; negative skew and fat tails make it longer.
    """
    if sharpe <= sr_hurdle:
        return float("inf")
    sr, srs = sharpe / math.sqrt(ppy), sr_hurdle / math.sqrt(ppy)
    z = norm_ppf(confidence)
    n = 1 + (1 - skew * sr + (kurt - 1) / 4 * sr**2) * (z / (sr - srs)) ** 2
    return float(n / ppy)


def in_out_table(variants: pd.DataFrame, split: str, rf: float | pd.Series = 0.0, ppy: int = 252) -> pd.DataFrame:
    """Sharpe of every variant before (in-sample) and after (out-of-sample) `split`.

    `variants`: periodic returns, one column per variant. `rf`: annual rate or a periodic cash-return
    series (subtracted before the Sharpe). Adds in/out ranks (1 = best).
    """
    ex = variants.sub(rf, axis=0) if isinstance(rf, pd.Series) else variants - rf / ppy
    ins, outs = ex.loc[:split], ex.loc[split:].iloc[1:]
    t = pd.DataFrame({"sharpe_in": ins.mean() / ins.std() * math.sqrt(ppy),
                      "sharpe_out": outs.mean() / outs.std() * math.sqrt(ppy)})
    t["rank_in"] = t["sharpe_in"].rank(ascending=False)
    t["rank_out"] = t["sharpe_out"].rank(ascending=False)
    return t


def pbo(variants: pd.DataFrame, n_blocks: int = 16, max_combos: int | None = None, seed: int = 7) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation (CSCV).

    Cut the history into `n_blocks` equal blocks. For every way of choosing half of them as the
    "design" sample (the other half is the "test"), pick the variant with the best design Sharpe and see
    where it ranks in the test sample. PBO = share of splits in which the design winner falls below the
    test median. 0.5 means choosing the best backtest is as good as choosing at random.
    Returns {"pbo", "logits", "n_splits", "winner_test_pct"} (winner_test_pct: its percentile in the test).
    """
    x = variants.dropna(how="any").to_numpy()
    t = len(x) - len(x) % n_blocks
    blocks = np.array_split(x[:t], n_blocks)
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    if max_combos and len(combos) > max_combos:
        rng = np.random.default_rng(seed)
        combos = [combos[i] for i in rng.choice(len(combos), max_combos, replace=False)]
    mu = np.array([b.mean(axis=0) for b in blocks])
    s2 = np.array([b.var(axis=0, ddof=0) for b in blocks])
    nb = np.array([len(b) for b in blocks])
    logits, pct = [], []
    n_var = x.shape[1]
    for c in combos:
        ins = np.array(c)
        outs = np.array([i for i in range(n_blocks) if i not in c])

        def sr(idx):
            w = nb[idx][:, None]
            m = (mu[idx] * w).sum(0) / w.sum()
            v = ((s2[idx] + (mu[idx] - m) ** 2) * w).sum(0) / w.sum()
            return m / np.sqrt(v)

        s_in, s_out = sr(ins), sr(outs)
        best = int(np.nanargmax(s_in))
        rank = (s_out < s_out[best]).sum() + 1  # 1 = worst ... n = best
        w = rank / (n_var + 1)
        pct.append(w)
        logits.append(math.log(w / (1 - w)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "logits": logits, "n_splits": len(combos),
            "winner_test_pct": float(np.median(pct))}


def walk_forward(variants: pd.DataFrame, train_years: float = 10.0, step: str = "YE", anchored: bool = False,
                 rf: float | pd.Series = 0.0, ppy: int = 252, min_train_years: float | None = None) -> dict:
    """Walk-forward choice: at each period end pick the variant with the best Sharpe over the training
    window that ends that day (the last `train_years`, or all history if `anchored`), hold it for the
    next period, repeat. Only the past is ever used.

    Returns {"returns": stitched out-of-sample returns, "choices": DataFrame (date, chosen, train_sharpe)}.
    """
    ex = variants.sub(rf, axis=0) if isinstance(rf, pd.Series) else variants - rf / ppy
    ends = variants.resample(step).last().index
    first_ok = variants.index[0] + pd.DateOffset(days=int(365.25 * (min_train_years or train_years)))
    out, choices = [], []
    for i, e in enumerate(ends[:-1]):
        if e < first_ok - pd.Timedelta(days=10):
            continue
        lo = variants.index[0] if anchored else e - pd.DateOffset(days=int(365.25 * train_years))
        tr = ex.loc[lo:e]
        s = tr.mean() / tr.std() * math.sqrt(ppy)
        pick = s.idxmax()
        nxt = variants.loc[e:ends[i + 1]].iloc[1:]
        if nxt.empty:
            continue
        out.append(nxt[pick])
        choices.append({"date": e, "chosen": pick, "train_sharpe": float(s.max())})
    r = pd.concat(out) if out else pd.Series(dtype=float)
    r = r[~r.index.duplicated()]
    return {"returns": r.rename("walk_forward"), "choices": pd.DataFrame(choices)}


# --------------------------------------------------------------------------- survival


def block_bootstrap_paths(returns: pd.Series | pd.DataFrame, horizon: int, n_paths: int = 2000,
                          block: int = 63, seed: int = 7) -> np.ndarray:
    """Resampled futures: glue together random blocks of `block` consecutive periods of history until each
    path has `horizon` periods. Several columns are resampled *jointly* (same dates for all), which keeps
    their correlation. Returns an array (n_paths, horizon) or (n_paths, horizon, n_cols).
    """
    x = np.asarray(pd.DataFrame(returns).dropna(how="any").to_numpy(), dtype=float)
    t = len(x)
    if t <= block:
        raise ValueError("history must be longer than one block")
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(horizon / block)
    starts = rng.integers(0, t - block + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :horizon]
    out = x[idx]
    return out[:, :, 0] if out.shape[2] == 1 else out


def _max_dd_paths(nav: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(np.concatenate([np.ones((nav.shape[0], 1)), nav], axis=1), axis=1)[:, 1:]
    return (nav / peak - 1).min(axis=1)


def bootstrap_cone(returns: pd.Series, years: float = 10.0, ppy: int = 252, n_paths: int = 2000,
                   block: int = 63, seed: int = 7, dd_levels=(-0.2, -0.3, -0.4, -0.5)) -> dict:
    """Range of futures for one strategy from its own history (block bootstrap).

    Returns: percentiles (5, 25, 50, 75, 95) of the NAV path (start = 1) at each period, the distribution
    of max drawdowns, P(max drawdown worse than each level), P(ending below the start), median CAGR and
    the 5th-percentile CAGR.
    """
    h = int(round(years * ppy))
    p = block_bootstrap_paths(returns, h, n_paths, block, seed)
    nav = np.cumprod(1 + p, axis=1)
    pct = np.percentile(nav, [5, 25, 50, 75, 95], axis=0)
    dd = _max_dd_paths(nav)
    end = nav[:, -1]
    cagr = end ** (1 / years) - 1
    return {"pct": {q: pct[i] for i, q in enumerate([5, 25, 50, 75, 95])}, "max_dd": dd,
            "p_dd": {lv: float((dd <= lv).mean()) for lv in dd_levels}, "p_loss": float((end < 1).mean()),
            "cagr_median": float(np.median(cagr)), "cagr_p5": float(np.percentile(cagr, 5)),
            "dd_median": float(np.median(dd)), "dd_p5": float(np.percentile(dd, 5)), "horizon": h}


def prob_trailing(information_ratio: float, years: float) -> float:
    """Odds that a strategy with a *true* edge (information ratio vs its benchmark, annual) is still
    behind the benchmark after `years`: Φ(−IR·√years) (normal, iid). IR 0.3 → 30% after 3 years."""
    return norm_cdf(-information_ratio * math.sqrt(years))


def lag_odds_bootstrap(strategy: pd.Series, benchmark: pd.Series, horizons=(1, 3, 5, 10), ppy: int = 252,
                       n_paths: int = 2000, block: int = 63, seed: int = 7) -> dict:
    """From history: odds that the strategy ends a window of each horizon *behind* the benchmark,
    resampling both return streams jointly in blocks. Also the median longest stretch (years) during
    which the strategy's cumulative return trails the benchmark's within a 10-year path.
    """
    both = pd.concat([strategy, benchmark], axis=1).dropna()
    hmax = int(round(max(horizons) * ppy))
    p = block_bootstrap_paths(both, hmax, n_paths, block, seed)
    gs = np.cumprod(1 + p[:, :, 0], axis=1)
    gb = np.cumprod(1 + p[:, :, 1], axis=1)
    out = {}
    for y in horizons:
        k = int(round(y * ppy)) - 1
        out[y] = float((gs[:, k] < gb[:, k]).mean())
    rel = gs / gb
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), rel], axis=1), axis=1)[:, 1:]
    under = rel < peak * (1 - 1e-12)
    longest = np.zeros(n_paths)
    for i in range(n_paths):  # longest run of relative underwater
        u = under[i]
        best = cur = 0
        for v in u:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        longest[i] = best / ppy
    return {"p_behind": out, "longest_relative_underwater_median": float(np.median(longest)),
            "longest_relative_underwater_p90": float(np.percentile(longest, 90))}
