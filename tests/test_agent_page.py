"""Session 10: the Agent Desk page renders, and its HTML has no unfilled template placeholders."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_agent_desk_html_is_filled():
    html = (ROOT / "apps" / "assets" / "agent_desk.html").read_text(encoding="utf-8")
    for key in ("ANALYST", "RESEARCHER", "SCEPTIC", "WRITER", "COMPLIANCE", "INJECTION"):
        assert f"__{key}__" not in html
    assert "taa_data_s4.csv" in html


def test_agent_page_renders():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "apps" / "pages" / "agent.py"), default_timeout=60)
    at.run()
    assert not at.exception
