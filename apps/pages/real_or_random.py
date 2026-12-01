"""Strategy Lab · Real or random? (Session 6 opener): is a real market chart distinguishable from the same daily moves shuffled?

The game is a self-contained HTML page (apps/assets/real_or_random.html, built by
Sessions/6_Algorithmic_Trading/2026/_build/build_game_s6.py with 100 years of daily US market returns embedded).
"""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Real or random? · Strategy Lab · DIS", page_icon="🎲", layout="wide")
html = (Path(__file__).resolve().parents[1] / "assets" / "real_or_random.html").read_text(encoding="utf-8")
components.html(html, height=1000, scrolling=True)
