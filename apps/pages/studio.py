"""Strategy Lab · Strategy Studio (Session 7): the research protocol as a page.

Pre-register → design on the in-sample only (every try counted, luck hurdle, PSR/DSR) → robustness battery
(neighbourhood, costs and delay, monkeys) → survival cone (block bootstrap) → open the hold-out once → strategy
charter (JSON + text) that the Session 10 monitoring agent can read.

The page is a self-contained HTML file (apps/assets/strategy_studio.html): it runs in the student's browser, fetches
data/kits/rules_data_s6.csv from GitHub, and mirrors engine/technical.py (rules, rule_backtest) and
engine/validation.py (expected maximum Sharpe, PSR, DSR, block bootstrap). Its in-sample numbers match the engine's
(checked 2 Dec 2026 on the six Session 6 rules, SPY, in-sample to 2016; 3 Dec 2026 on the monthly loss cut, in-sample
and hold-out).
"""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Strategy Studio · Strategy Lab · DIS", page_icon="🔬", layout="wide")
html = (Path(__file__).resolve().parents[1] / "assets" / "strategy_studio.html").read_text(encoding="utf-8")
c1, c2 = st.columns([3, 1])
c1.caption("Session 7 · Strategy Studio. Your work is kept in this browser only. Download the page to keep it, "
           "change it with your AI, or open it offline (it fetches the course data from GitHub).")
c2.download_button("Download the Studio (.html)", html, file_name="strategy_studio.html", mime="text/html")
components.html(html, height=3900, scrolling=True)
