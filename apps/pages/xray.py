"""Strategy Lab · Fund X-ray (Session 8): what a portfolio of funds really holds.

Seven checks and a makeover, on EUR prices: daily prices for returns, volatility, worst falls and calendar years;
weekly returns for everything that compares funds (correlation clusters and independent bets (PCA), the cheap-ETF copy
of each fund fitted before a split date and compared after, macro drivers per fund and per year, yearly return and risk
contribution, spreads vs the benchmark). The makeover: each January, a core in the benchmark index fund plus the funds
that moved least like it over the previous years (past data only). Plus a portfolio card (JSON) for the Session 10 agent.

The page is a self-contained HTML file (apps/assets/fund_xray.html): it runs in the student's browser, fetches
data/kits/xray_daily_s8.csv from GitHub and mirrors engine/xray.py and engine/metrics.py (checked 3 Dec 2026, daily kit + makeover, on the
12-fund class case against Sessions/8_.../2026/_build/chart_data_s8.json).
"""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Fund X-ray · Strategy Lab · DIS", page_icon="🩻", layout="wide")
html = (Path(__file__).resolve().parents[1] / "assets" / "fund_xray.html").read_text(encoding="utf-8")
c1, c2 = st.columns([3, 1])
c1.caption("Session 8 · Fund X-ray. Your choices stay in this browser. Download the page to keep it, change it with "
           "your AI, or open it offline (it fetches the course data from GitHub).")
c2.download_button("Download the X-ray (.html)", html, file_name="fund_xray.html", mime="text/html")
components.html(html, height=3200, scrolling=True)
