"""Session 7 validation tools: hand-checkable answers on synthetic data."""

import math

import numpy as np
import pandas as pd
import pytest

from engine import validation as V


def test_norm_ppf_inverts_cdf():
    for p in (0.001, 0.025, 0.5, 0.9, 0.975, 0.999):
        assert V.norm_cdf(V.norm_ppf(p)) == pytest.approx(p, abs=1e-9)
    assert V.norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-5)


def test_expected_max_sharpe_matches_simulation():
    # 1,000 no-edge strategies over 10 years: best Sharpe ≈ E[max] with std 1/sqrt(10)
    noise = V.noise_strategies(1000, 10, seed=1)
    best = V.sharpe_of(noise).max()
    exp = V.expected_max_sharpe(1000, 1 / math.sqrt(10))
    assert exp == pytest.approx(1.02, abs=0.03)
    assert best == pytest.approx(exp, abs=0.25)
    assert V.expected_max_sharpe(1, 0.3) == 0.0
    # more tries -> higher expected best
    assert V.expected_max_sharpe(100, 0.3) < V.expected_max_sharpe(1000, 0.3)


def test_noise_has_no_edge_on_average():
    noise = V.noise_strategies(500, 10, seed=2)
    s = V.sharpe_of(noise)
    assert abs(s.mean()) < 0.05
    assert s.std() == pytest.approx(1 / math.sqrt(10), rel=0.1)


def test_psr_normal_case_hand_formula():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0004, 0.01, 2520))  # daily SR 0.04, ~0.63 annual
    sr, g3, g4, n = V._moments(r)
    hand = V.norm_cdf(sr * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    assert V.probabilistic_sharpe(r) == pytest.approx(hand)
    assert 0.9 < V.probabilistic_sharpe(r) < 1.0
    # a higher hurdle -> lower probability
    assert V.probabilistic_sharpe(r, 1.0) < V.probabilistic_sharpe(r, 0.0)


def test_dsr_below_psr_and_falls_with_trials():
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0005, 0.01, 2520))
    psr = V.probabilistic_sharpe(r)
    d10, h10 = V.deflated_sharpe(r, 10)
    d500, h500 = V.deflated_sharpe(r, 500)
    assert d500 < d10 < psr
    assert h500 > h10 > 0


def test_min_track_record_normal():
    # SR 0.5 vs 0 at 95%, normal returns: about (1.645/0.5)^2 ≈ 10.8 years (+ tiny terms)
    y = V.min_track_record_years(0.5)
    assert y == pytest.approx(10.9, abs=0.3)
    assert V.min_track_record_years(1.0) < y
    assert V.min_track_record_years(0.3, 0.5) == float("inf")


def test_prob_trailing():
    assert V.prob_trailing(0.3, 3) == pytest.approx(V.norm_cdf(-0.3 * math.sqrt(3)))
    assert V.prob_trailing(0.3, 3) == pytest.approx(0.30, abs=0.01)
    assert V.prob_trailing(0.0, 5) == pytest.approx(0.5)


def test_in_out_and_walk_forward_pick_the_real_edge():
    # one variant has a real edge in every period; the others are noise -> walk-forward finds it
    idx = pd.bdate_range("2000-01-03", periods=252 * 20)
    rng = np.random.default_rng(5)
    x = pd.DataFrame(rng.normal(0, 0.01, (len(idx), 5)), index=idx, columns=list("abcde"))
    x["e"] = x["e"] + 0.002
    t = V.in_out_table(x, "2009-12-31")
    assert t.loc["e", "rank_in"] == 1 and t.loc["e", "rank_out"] == 1
    wf = V.walk_forward(x, train_years=5)
    assert (wf["choices"]["chosen"] == "e").all()
    assert wf["returns"].index.is_monotonic_increasing and not wf["returns"].index.duplicated().any()
    assert wf["returns"].index[0].year == 2005


def test_pbo_noise_vs_edge():
    vals = [V.pbo(V.noise_strategies(40, 8, seed=s), 10)["pbo"] for s in range(10)]
    assert 0.4 < np.mean(vals) < 0.6  # no edge: choosing the best backtest is as good as random, on average
    noise = V.noise_strategies(40, 8, seed=6)
    edge = noise.copy()
    edge["noise_0000"] += 0.002
    assert V.pbo(edge, 10)["pbo"] < 0.05


def test_bootstrap_shapes_and_cone():
    idx = pd.bdate_range("2000-01-03", periods=2520)
    r = pd.Series(np.random.default_rng(8).normal(0.0003, 0.01, len(idx)), index=idx)
    p = V.block_bootstrap_paths(r, 500, 100, block=21, seed=1)
    assert p.shape == (100, 500)
    # every block is a run of consecutive history
    vals = r.to_numpy()
    first = p[0, :21]
    start = int(np.where(np.isclose(vals, first[0]))[0][0])
    assert np.allclose(vals[start:start + 21], first)
    c = V.bootstrap_cone(r, years=5, n_paths=500, block=21)
    assert c["pct"][5][-1] < c["pct"][50][-1] < c["pct"][95][-1]
    assert c["p_dd"][-0.5] <= c["p_dd"][-0.2]
    assert (c["max_dd"] <= 0).all()


def test_lag_odds_identical_streams_never_behind():
    idx = pd.bdate_range("2000-01-03", periods=2520)
    r = pd.Series(np.random.default_rng(9).normal(0.0003, 0.01, len(idx)), index=idx)
    out = V.lag_odds_bootstrap(r + 0.0004, r, horizons=(1, 3), n_paths=200, block=21)
    assert out["p_behind"][3] == 0.0
    out2 = V.lag_odds_bootstrap(r, r.shift(5).fillna(0), horizons=(1, 3), n_paths=200, block=21)
    assert 0.2 < out2["p_behind"][3] < 0.8


def test_studio_page_renders():
    pytest.importorskip("streamlit")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    page = str(Path(__file__).resolve().parents[1] / "apps" / "pages" / "studio.py")
    at = AppTest.from_file(page, default_timeout=60)
    at.run()
    assert not at.exception
