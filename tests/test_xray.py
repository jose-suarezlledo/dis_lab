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


def test_makeover_uses_only_the_past_and_picks_the_least_correlated():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2018-01-05", periods=420, freq="W-FRI")
    core = rng.normal(0.002, 0.02, len(idx))
    df = pd.DataFrame({"CORE": core,
                       "A": core + rng.normal(0, 0.002, len(idx)),      # index hugger
                       "B": 0.5 * core + rng.normal(0, 0.02, len(idx)),
                       "C": rng.normal(0.001, 0.02, len(idx))}, index=idx)  # independent
    w = x.makeover_weights(df.loc[:"2020"], ["A", "B", "C"], "CORE", 0.7, 1)
    assert list(w.index) == ["CORE", "C"] and abs(w.sum() - 1) < 1e-12
    nav, chosen = x.makeover_walk_forward(df, ["A", "B", "C"], "CORE", first_year=2021, n_satellites=1)
    assert min(chosen) == 2021 and nav.index[0].year == 2021
    # changing the future does not change the 2021 choice
    df2 = df.copy(); df2.loc["2022":, "A"] = rng.normal(0, 0.05, (df2.loc["2022":].shape[0],))
    _, chosen2 = x.makeover_walk_forward(df2, ["A", "B", "C"], "CORE", first_year=2021, n_satellites=1)
    assert chosen2[2021] == chosen[2021]


def test_yearly_rebalanced_nav_skips_years_and_compounds():
    idx = pd.bdate_range("2020-01-01", "2021-12-31")
    r = pd.DataFrame({"A": 0.001, "B": 0.0}, index=idx)
    nav = x.yearly_rebalanced_nav(r, lambda y: pd.Series({"A": 0.5, "B": 0.5}) if y == 2021 else None)
    assert nav.index[0].year == 2021
    n21 = (idx.year == 2021).sum()
    assert abs(nav.iloc[-1] - (0.5 * 1.001 ** n21 + 0.5)) < 1e-12


def test_xray_page_reads_daily_kit_and_has_makeover():
    html = (Path(__file__).resolve().parents[1] / "apps" / "assets" / "fund_xray.html").read_text(encoding="utf-8")
    assert "data/kits/xray_daily_s8.csv" in html
    assert 'id="t_make"' in html and "function makeover(" in html
    kit = Path(__file__).resolve().parents[1] / "data" / "kits" / "xray_daily_s8.csv"
    head = pd.read_csv(kit, index_col=0, parse_dates=True, nrows=400)
    assert pd.Series(head.index).diff().dt.days.median() <= 4   # daily, not weekly
