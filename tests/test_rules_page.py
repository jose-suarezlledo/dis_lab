"""Smoke tests for the Strategy Lab's Rules & risk page (Session 6): presets, traps, tabs, luck test."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGE = str(Path(__file__).resolve().parents[1] / "apps" / "pages" / "rules.py")


def run(at: AppTest) -> AppTest:
    at.run(timeout=180)
    assert not at.exception, [e.value for e in at.exception]
    return at


def metric(at, label):
    return next(x.value for x in at.metric if x.label == label)


def test_default_renders():
    at = run(AppTest.from_file(PAGE, default_timeout=180))
    assert len(at.tabs) == 7
    assert "CAGR" in {x.label for x in at.metric}
    assert not at.error


@pytest.mark.parametrize("preset", ["trend", "golden", "vol", "dip", "stop", "combo", "century", "youtube"])
def test_presets(preset):
    at = run(AppTest.from_file(PAGE, default_timeout=180))
    at.selectbox(key="rr_preset").set_value(preset)
    run(at)
    if preset == "youtube":
        assert any("Look-ahead is ON" in e.value for e in at.error)
    else:
        assert at.radio(key="lag").value == 1


def test_lookahead_inflates_and_luck_runs():
    at = run(AppTest.from_file(PAGE, default_timeout=180))
    at.selectbox(key="rr_preset").set_value("trend")
    run(at)
    at.radio(key="tf_check").set_value("daily")
    run(at)
    honest = float(metric(at, "CAGR").rstrip("%"))
    at.radio(key="lag").set_value(0)
    run(at)
    trap = float(metric(at, "CAGR").rstrip("%"))
    assert trap > honest + 5
    at.radio(key="lag").set_value(1)
    at.select_slider(key="luck_n").set_value(100)
    run(at)
    at.button(key="luck_go").click()
    run(at)
    assert "Monkeys with a lower CAGR" in {x.label for x in at.metric}
    at.checkbox(key="reveal").check()
    run(at)
