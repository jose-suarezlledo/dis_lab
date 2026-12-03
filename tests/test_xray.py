"""Session 8: engine/xray.py on synthetic data with known answers, plus a smoke test of the /xray page."""
from pathlib import Path

import numpy as np
import pandas as pd

from engine import xray as x


def _weekly(n=300, k=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-05", periods=n, freq="W-FRI")
    return pd.DataFrame(rng.normal(0.001, 0.02, (n, k)), index=idx, columns=[f"B{i}" for i in range(k)])


def test_style_weights_recover_known_mix():
    blocks = _weekly(k=4)
    true = np.array([0.5, 0.3, 0.2, 0.0])
    fund = blocks @ true
    w = x.style_weights(fund, blocks)
    assert abs(w.sum() - 1) < 1e-9
    assert (w >= 0).all()
    assert np.allclose(w.to_numpy(), true, atol=0.01)


def test_yearly_contribution_adds_up():
    r = _weekly(n=160, k=3, seed=1)
    out = x.yearly_contribution(r)
    for y, port in out["portfolio"].items():
        assert abs(sum(out["return"][y].values()) - port) < 1e-12
        assert abs(sum(out["risk"][y].values()) - 1) < 0.05  # start-of-year weights: approximate


def test_independent_bets_identical_series():
    r = _weekly(k=1)
    same = pd.concat([r["B0"].rename(c) for c in ("A", "B", "C")], axis=1)
    out = x.independent_bets(same)
    assert out["n_for_share"] == 1
    assert abs(out["effective_bets"] - 1) < 1e-6


def test_flat_runs_flags_placeholder():
    idx = pd.bdate_range("2020-01-01", periods=60)
    lv = pd.DataFrame({"flat": [100.0] * 30 + list(100 + np.arange(1, 31)), "live": 100 + np.arange(60.0)}, index=idx)
    fr = x.flat_runs(lv)
    assert bool(fr.loc["flat", "flag"]) and not bool(fr.loc["live", "flag"])


def test_xray_page_renders():
    from streamlit.testing.v1 import AppTest

    page = str(Path(__file__).resolve().parents[1] / "apps" / "pages" / "xray.py")
    at = AppTest.from_file(page, default_timeout=30).run()
    assert not at.exception
