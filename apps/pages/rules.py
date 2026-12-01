"""Strategy Lab · Rules & risk (Session 6): simple long-only trading rules a private investor can run, how much each
can lose, whether it beats luck, and an in-sample / hold-out tournament. Every number comes from engine/technical.py
and engine/risk.py.

Opens as a page of apps/strategy_lab.py (Streamlit multipage: apps/pages/), URL .../rules.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

import dis_ui as ui  # noqa: E402
import s6_text as tx  # noqa: E402
from engine import data  # noqa: E402
from engine import metrics as m  # noqa: E402
from engine import risk  # noqa: E402
from engine import technical as T  # noqa: E402


def _fresh(mod):
    """Re-import an engine module when its file changed since it was imported. A long-running Streamlit Cloud server keeps
    modules in memory across git pushes, so without this a fix to the engine would not reach this page until a reboot."""
    import importlib
    import os

    mtime = os.path.getmtime(mod.__file__)
    if getattr(mod, "_dis_mtime", None) != mtime:
        mod = importlib.reload(mod)
        mod._dis_mtime = mtime
    return mod


data, T, risk = _fresh(data), _fresh(T), _fresh(risk)

st.set_page_config(page_title="Rules & risk · Strategy Lab · DIS", page_icon="📏", layout="wide")

ASSETS = {
    "SPY": "S&P 500 (SPY ETF, 1993–)",
    "QQQ": "Nasdaq-100 (QQQ, 1999–)",
    "IWM": "US small caps (IWM, 2000–)",
    "EFA": "Developed ex-US (EFA, 2001–)",
    "EEM": "Emerging markets (EEM, 2003–)",
    "TLT": "Long Treasuries (TLT, 2002–)",
    "GLD": "Gold (GLD, 2004–)",
    "BTC-USD": "Bitcoin (2014–)",
    "AAPL": "Apple shares (the hindsight trap)",
    "US_MARKET": "US stock market since 1926 (Ken French, dividends incl.)",
}
RULE_KEYS = ["trend_filter", "golden_cross", "vol_target", "buy_the_dip", "trailing_stop", "trend_vol"]
LAGS = {0: "Same day (look-ahead trap)", 1: "Next day (honest)", 2: "One more day of delay"}
PRESETS = {
    "custom": "Custom (keep my settings)",
    "trend": "200-day trend filter on SPY, checked monthly",
    "golden": "Golden cross 50/200 on SPY",
    "vol": "Volatility targeting 12% on SPY",
    "dip": "Buy the dip (2-day RSI) on SPY",
    "stop": "10% trailing stop on SPY",
    "combo": "Trend + volatility target on SPY",
    "century": "200-day trend filter, daily, on 100 years of US stocks",
    "youtube": "The YouTube special: 200-day rule on Apple, same-day signal, no costs",
}
PRESET_SETTINGS = {
    "trend": dict(asset="SPY", rule="trend_filter", lag=1, cost=5, tf_check="monthly", tf_window=200),
    "golden": dict(asset="SPY", rule="golden_cross", lag=1, cost=5),
    "vol": dict(asset="SPY", rule="vol_target", lag=1, cost=5),
    "dip": dict(asset="SPY", rule="buy_the_dip", lag=1, cost=5),
    "stop": dict(asset="SPY", rule="trailing_stop", lag=1, cost=5),
    "combo": dict(asset="SPY", rule="trend_vol", lag=1, cost=5),
    "century": dict(asset="US_MARKET", rule="trend_filter", lag=1, cost=5, tf_check="daily", tf_window=200),
    "youtube": dict(asset="AAPL", rule="trend_filter", lag=0, cost=0, tf_check="daily", tf_window=200),
}
DEFAULTS = dict(asset="SPY", rule="trend_filter", lag=1, cost=5, tf_window=200, tf_check="monthly", gc_fast=50, gc_slow=200,
                vt_target=12, vt_lookback=63, dip_entry=10, dip_exit=5, dip_trend=True, st_stop=10, st_ma=50, split=2017)


@st.cache_data(show_spinner=False)
def load_all():
    px = data.load_prices([a for a in ASSETS if a != "US_MARKET"])
    rate = data.load_fred("DTB3")
    out = {}
    for a in ASSETS:
        if a == "US_MARKET":
            u = data.us_market_daily()
            out[a] = (u["MARKET"], u["RF"])
        else:
            p = px[a].dropna()
            out[a] = (p, T.daily_cash_returns(rate, p.index))
    return out


def exposure_for(p: pd.Series, s: dict) -> pd.Series:
    r = s["rule"]
    if r == "trend_filter":
        return T.trend_filter(p, s["tf_window"], check=s["tf_check"])
    if r == "golden_cross":
        return T.golden_cross(p, s["gc_fast"], s["gc_slow"])
    if r == "vol_target":
        return T.vol_target(p, s["vt_target"] / 100, s["vt_lookback"])
    if r == "buy_the_dip":
        return T.buy_the_dip(p, 2, s["dip_entry"], s["dip_exit"], 200 if s["dip_trend"] else None)
    if r == "trailing_stop":
        return T.trailing_stop(p, s["st_stop"] / 100, s["st_ma"])
    if r == "trend_vol":
        return T.combine(T.trend_filter(p, 200, check="monthly"), T.vol_target(p, s["vt_target"] / 100, s["vt_lookback"]))
    raise ValueError(r)


def stats(nav: pd.Series, cash: pd.Series) -> dict:
    c = (1 + cash.reindex(nav.index).fillna(0.0).iloc[1:]).prod()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    rf = c ** (1 / yrs) - 1 if yrs > 0 else 0.0
    lp = risk.loss_profile(nav)
    return {"CAGR": m.cagr(nav), "Volatility": m.annualized_vol(nav, 252), "Sharpe": m.sharpe(nav, rf, 252),
            "Max drawdown": lp["max_drawdown"], "Worst year": lp["worst_year"], "rf": rf, "lp": lp}


@st.cache_data(max_entries=300, show_spinner=False)
def run(settings_json: str):
    s = json.loads(settings_json)
    p, cash = load_all()[s["asset"]]
    e = exposure_for(p, s)
    res = T.rule_backtest(p, e, cash, lag=s["lag"], cost_bps=s["cost"], name="Rule")
    start = res.nav.index[0]
    bh = T.rule_backtest(p, T.buy_and_hold(p), cash, lag=1, cost_bps=0, start=start, name="Buy and hold")
    tb = (1 + cash.loc[start:].iloc[1:]).cumprod()
    tb = pd.concat([pd.Series([1.0], index=[start]), tb]) * 100
    return res, bh, tb, e


@st.cache_data(max_entries=60, show_spinner=False)
def run_luck(settings_json: str, n: int):
    s = json.loads(settings_json)
    p, cash = load_all()[s["asset"]]
    return T.luck_test(p, exposure_for(p, s), cash, n=n, lag=s["lag"], cost_bps=s["cost"])


@st.cache_data(max_entries=300, show_spinner=False)
def run_window(settings_json: str, start: str | None, end: str | None):
    s = json.loads(settings_json)
    p, cash = load_all()[s["asset"]]
    e = exposure_for(p, s)
    res = T.rule_backtest(p, e, cash, lag=s["lag"], cost_bps=s["cost"], start=start, end=end)
    bh = T.rule_backtest(p, T.buy_and_hold(p), cash, lag=1, cost_bps=0, start=res.nav.index[0], end=end)
    return res, bh, cash


# --------------------------------------------------------------------------- state and presets

for k_, v_ in DEFAULTS.items():
    st.session_state.setdefault(k_, v_)
st.session_state.setdefault("rr_preset", "custom")


def apply_preset():
    key = st.session_state.rr_preset
    if key in PRESET_SETTINGS:
        for k2, v2 in {**DEFAULTS, **PRESET_SETTINGS[key]}.items():
            st.session_state[k2] = v2


def to_custom():
    st.session_state.rr_preset = "custom"


st.title("Rules & risk")
st.caption("DIS toolkit #5 · Session 6 · Arc stages: **Rules → Backtest → Robustness → Implementation** · every number comes from the shared `dis_lab` engine")
st.markdown("> **The decision:** a YouTube trader shows a strategy on Apple that turned \\$10k into a fortune. Would you put €100k of your own money behind it? "
            "And whatever rule you choose: **how much could you lose?**")

with st.sidebar:
    st.selectbox("Preset", list(PRESETS), format_func=PRESETS.get, key="rr_preset", on_change=apply_preset)
    st.selectbox("Asset", list(ASSETS), format_func=ASSETS.get, key="asset", on_change=to_custom)
    st.selectbox("Rule", RULE_KEYS, format_func=lambda k: tx.RULES_PLAIN[k][0], key="rule", on_change=to_custom)
    rule = st.session_state.rule
    with st.expander("Rule parameters", expanded=True):
        if rule == "trend_filter":
            st.slider("Average of the last N days", 20, 300, step=10, key="tf_window", on_change=to_custom)
            st.radio("Check the signal", ["daily", "monthly"], key="tf_check", horizontal=True, on_change=to_custom,
                     help="Monthly = only on the last trading day of each month: fewer trades, later exits.")
        elif rule == "golden_cross":
            st.slider("Fast average (days)", 10, 100, step=5, key="gc_fast", on_change=to_custom)
            st.slider("Slow average (days)", 100, 300, step=10, key="gc_slow", on_change=to_custom)
        elif rule in ("vol_target", "trend_vol"):
            st.slider("Target volatility (% a year)", 6, 20, key="vt_target", on_change=to_custom,
                      help="The S&P 500's long-run volatility is about 15-18%. 12% means holding less than 100% most of the time.")
            st.select_slider("Volatility measured over (days)", [21, 63, 126], key="vt_lookback", on_change=to_custom)
        elif rule == "buy_the_dip":
            st.slider("Buy when the 2-day RSI is below", 2, 30, key="dip_entry", on_change=to_custom,
                      help="RSI = 0-100; a 2-day RSI below 10 means two sharp down days.")
            st.slider("Sell when the close is above its N-day average", 3, 10, key="dip_exit", on_change=to_custom)
            st.checkbox("Only when above the 200-day average", key="dip_trend", on_change=to_custom)
        elif rule == "trailing_stop":
            st.slider("Sell after a fall from the peak of (%)", 5, 30, key="st_stop", on_change=to_custom)
            st.slider("Buy back above the N-day average", 20, 200, step=10, key="st_ma", on_change=to_custom)
    st.radio("Timing", list(LAGS), format_func=LAGS.get, key="lag", on_change=to_custom,
             help="A signal computed with today's close can only earn tomorrow's return.")
    st.slider("Trading cost (bps one-way)", 0, 50, key="cost", on_change=to_custom,
              help="Spread + commission + slippage per trade, on the value traded. 5 bps is a liquid ETF at a cheap broker.")
    st.caption(ui.DISCLAIMER)

S = {k: st.session_state[k] for k in DEFAULTS if k != "split"}  # the split only matters in tab 4
SJ = json.dumps(S, sort_keys=True)
res, bh, tbill, EXPO = run(SJ)
P, CASH = load_all()[S["asset"]]
rs, bs = stats(res.nav, CASH), stats(bh.nav, CASH)
rule_name = tx.RULES_PLAIN[S["rule"]][0]

if S["lag"] == 0:
    st.error("**Look-ahead is ON**: the position decided with today's close earns today's return. Nobody can trade like this. Switch Timing to 'Next day'.")
if S["cost"] == 0:
    st.warning("Costs are zero. Every trade pays a spread and a commission; set at least 5 bps.")
if S["asset"] == "AAPL":
    st.warning("Apple is today's winner: testing a rule on it is testing on a stock chosen with hindsight. Try the same rule on SPY or QQQ.")
if rs["Sharpe"] > 1.5 and S["asset"] != "BTC-USD":
    st.error(f"Sanity alarm: Sharpe {rs['Sharpe']:.2f}. A simple rule with a Sharpe above 1.5 is almost always a bug. Check the timing.")

tabs = st.tabs(["1 · Results", "2 · How much can I lose?", "3 · Better than luck?", "4 · Tournament & periods", "5 · Rule card",
                "Build your own", "How this works"])

# --------------------------------------------------------------------------- 1 results
with tabs[0]:
    st.markdown(f"**{rule_name}** on **{ASSETS[S['asset']]}**, {res.nav.index[0]:%d %b %Y} – {res.nav.index[-1]:%d %b %Y}. "
                f"_{tx.RULES_PLAIN[S['rule']][1]}_")
    c = st.columns(5)
    c[0].metric("CAGR", ui.pct(rs["CAGR"]), f"{(rs['CAGR'] - bs['CAGR']) * 100:+.1f} pts vs buy & hold")
    c[1].metric("Max drawdown", ui.pct(rs["Max drawdown"]), f"buy & hold {ui.pct(bs['Max drawdown'])}", delta_color="off")
    c[2].metric("Sharpe (net of T-bills)", ui.num(rs["Sharpe"]), f"buy & hold {ui.num(bs['Sharpe'])}", delta_color="off")
    c[3].metric("Time in the market", ui.pct(res.time_in_market, 0))
    c[4].metric("Trades per year", ui.num(res.trades_per_year, 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res.nav.index, y=res.nav, name=rule_name, line=dict(color=ui.SERIES_COLORS[0])))
    fig.add_trace(go.Scatter(x=bh.nav.index, y=bh.nav, name="Buy and hold", line=dict(color=ui.BENCHMARK_COLOR, dash="dash")))
    fig.add_trace(go.Scatter(x=tbill.index, y=tbill, name="T-bills", line=dict(color=ui.SERIES_COLORS[2], dash="dot")))
    fig.update_layout(height=380, yaxis_type="log", yaxis_title="growth of 100 (log scale)", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    fig2 = go.Figure(go.Scatter(x=res.held.index, y=res.held, fill="tozeroy", line=dict(color=ui.SERIES_COLORS[0], width=1), name="% invested"))
    fig2.update_layout(height=160, yaxis_tickformat=".0%", yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% in the asset")
    st.plotly_chart(fig2, width="stretch")
    tbl = pd.DataFrame({rule_name: rs, "Buy and hold": bs}).drop(index=["lp", "rf"])
    tbl.loc["Time in the market"] = [res.time_in_market, 1.0]
    tbl.loc["Trades per year"] = [res.trades_per_year, 0.0]
    tbl.loc["Cost paid per year"] = [res.annual_cost, 0.0]
    fmt = {i: (ui.num if i in ("Sharpe", "Trades per year") else (lambda x: ui.pct(x, 2)) if i == "Cost paid per year" else ui.pct) for i in tbl.index}
    st.dataframe(pd.DataFrame({col: [fmt[i](tbl.loc[i, col]) for i in tbl.index] for col in tbl.columns}, index=tbl.index), width="stretch")
    last_e = EXPO.dropna()
    st.info(f"**Today's signal** (close of {last_e.index[-1]:%d %b %Y}): **{last_e.iloc[-1]:.0%} in {S['asset']}**, "
            f"{1 - last_e.iloc[-1]:.0%} in T-bills. T-bill rate used for Sharpe: {rs['rf']:.1%} a year on average.")

# --------------------------------------------------------------------------- 2 how much can I lose
with tabs[1]:
    st.markdown("**Before you ask how much a rule makes, ask how much it can lose, and whether you would hold on.** All numbers are history "
                "on this asset and window. The future can be worse: a short history has not seen a 1929, a 1973–74 or a 2008.")
    lr, lb = rs["lp"], bs["lp"]
    rows = []
    for k, lab in risk.LOSS_LABELS.items():
        rows.append({"": lab, rule_name: ui.pct(lr[k]), "Buy and hold": ui.pct(lb[k])})
    rows.append({"": "Longest time under water", rule_name: f"{lr['longest_under_water_years']:.1f} years", "Buy and hold": f"{lb['longest_under_water_years']:.1f} years"})
    rows.append({"": "Max drawdown dates", rule_name: f"{lr['peak_date']:%b %Y} → {lr['trough_date']:%b %Y}", "Buy and hold": f"{lb['peak_date']:%b %Y} → {lb['trough_date']:%b %Y}"})
    rows.append({"": "Share of 12-month windows that lost money", rule_name: ui.pct(lr["share_12m_negative"], 0), "Buy and hold": ui.pct(lb["share_12m_negative"], 0)})
    st.dataframe(pd.DataFrame(rows).set_index(""), width="stretch")
    dd_r, dd_b = m.drawdown_series(res.nav), m.drawdown_series(bh.nav)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd_b.index, y=dd_b, name="Buy and hold", line=dict(color=ui.BENCHMARK_COLOR, dash="dash")))
    fig.add_trace(go.Scatter(x=dd_r.index, y=dd_r, name=rule_name, fill="tozeroy", line=dict(color=ui.SERIES_COLORS[1], width=1)))
    fig.update_layout(height=280, yaxis_tickformat=".0%", yaxis_title="below the previous peak", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Your loss budget")
    a, b_, c_ = st.columns(3)
    total = a.number_input("Money you have (€)", 1_000, 10_000_000, 100_000, step=5_000, key="lb_total")
    can_lose = b_.number_input("Loss you could live with (€)", 500, 10_000_000, 20_000, step=1_000, key="lb_lose",
                               help="Not what you expect to lose: the loss after which you would sell everything in panic.")
    safety = c_.slider("Safety factor on the worst drawdown", 1.0, 2.5, 1.5, 0.1, key="lb_safety",
                       help="1.5 = assume the next bad episode is half as bad again as the worst in this sample.")
    in_rule = risk.loss_budget(can_lose, lr["max_drawdown"], safety, total)
    in_bh = risk.loss_budget(can_lose, lb["max_drawdown"], safety, total)
    k1, k2 = st.columns(2)
    k1.metric(f"Maximum in '{rule_name}'", f"€{in_rule:,.0f}", f"{in_rule / total:.0%} of your money", delta_color="off")
    k2.metric("Maximum in buy and hold", f"€{in_bh:,.0f}", f"{in_bh / total:.0%} of your money", delta_color="off")
    st.caption(f"Rule of thumb: amount = loss you can live with ÷ (|worst drawdown| × {safety:.1f}). The rest stays in cash or short bonds. "
               "A rule that halves the drawdown lets you invest more of your money with the same sleep, even if its CAGR is lower.")

# --------------------------------------------------------------------------- 3 luck
with tabs[2]:
    st.markdown("**Is the rule's timing better than luck?** Each 'monkey' copies the rule's habits exactly (same time in the market, same number of "
                "trades, same holding periods) but at random dates. If the rule's timing has value, it should beat most monkeys.")
    n = st.select_slider("Number of monkeys", [100, 200, 500], 200, key="luck_n")
    if st.button("Release the monkeys (a few seconds)", key="luck_go"):
        st.session_state["luck_for"] = (SJ, n)
    if st.session_state.get("luck_for") == (SJ, n):
        lt = run_luck(SJ, n)
        rule_row, mk = lt.iloc[0], lt.iloc[1:]
        p_c = float((mk["cagr"] < rule_row["cagr"]).mean())
        p_d = float((mk["max_drawdown"] < rule_row["max_drawdown"]).mean())
        a, b_ = st.columns(2)
        a.metric("Monkeys with a lower CAGR", f"{p_c:.0%}", f"rule {ui.pct(rule_row['cagr'])} vs median monkey {ui.pct(mk['cagr'].median())}", delta_color="off")
        b_.metric("Monkeys with a deeper drawdown", f"{p_d:.0%}", f"rule {ui.pct(rule_row['max_drawdown'])} vs median {ui.pct(mk['max_drawdown'].median())}", delta_color="off")
        fig = go.Figure(go.Histogram(x=mk["cagr"], nbinsx=30, marker_color=ui.BENCHMARK_COLOR, name="monkeys"))
        fig.add_vline(x=rule_row["cagr"], line_color=ui.SERIES_COLORS[1], line_width=3, annotation_text="the rule")
        fig.update_layout(height=300, xaxis_tickformat=".0%", xaxis_title="CAGR", yaxis_title="number of monkeys", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Reading it: above 95% = the timing is unlikely to be pure luck on this sample (it still says nothing about the future). "
                   "Around 50% = the rule's results come from how much it is invested, not from when.")
    else:
        st.caption("Press the button to run the test for the current settings.")

# --------------------------------------------------------------------------- 4 tournament & periods
with tabs[3]:
    st.markdown("**The tournament.** Pre-register your rule (asset, rule, parameters) *before* you look at the hold-out. Design it on the in-sample years, "
                "post your in-sample numbers, then reveal the hold-out. The class's best in-sample rule is rarely the best afterwards.")
    first_year = res.nav.index[0].year + 1
    last_year = res.nav.index[-1].year
    lo_y, hi_y = min(first_year + 5, last_year - 2), last_year - 1
    st.session_state["split"] = min(max(st.session_state["split"], lo_y), hi_y)  # keep it inside this asset's history
    split = st.slider("Hold-out starts in", lo_y, hi_y, key="split")
    split_d = f"{split}-01-01"
    ins, ins_b, cash_ = run_window(SJ, None, f"{split - 1}-12-31")
    s_in, s_inb = stats(ins.nav, cash_), stats(ins_b.nav, cash_)
    st.subheader(f"In-sample: {ins.nav.index[0]:%Y} – {split - 1}")
    show = pd.DataFrame({"": ["CAGR", "Max drawdown", "Sharpe"], rule_name: [ui.pct(s_in["CAGR"]), ui.pct(s_in["Max drawdown"]), ui.num(s_in["Sharpe"])],
                         "Buy and hold": [ui.pct(s_inb["CAGR"]), ui.pct(s_inb["Max drawdown"]), ui.num(s_inb["Sharpe"])]}).set_index("")
    st.dataframe(show, width="stretch")
    if st.checkbox("I have registered my rule: reveal the hold-out", key="reveal"):
        out, out_b, _ = run_window(SJ, split_d, None)
        s_o, s_ob = stats(out.nav, cash_), stats(out_b.nav, cash_)
        st.subheader(f"Hold-out: {split} – {out.nav.index[-1]:%Y}")
        show2 = pd.DataFrame({"": ["CAGR", "Max drawdown", "Sharpe"], rule_name: [ui.pct(s_o["CAGR"]), ui.pct(s_o["Max drawdown"]), ui.num(s_o["Sharpe"])],
                              "Buy and hold": [ui.pct(s_ob["CAGR"]), ui.pct(s_ob["Max drawdown"]), ui.num(s_ob["Sharpe"])]}).set_index("")
        st.dataframe(show2, width="stretch")
        st.caption("Post both Sharpes in the class poll. In-sample minus hold-out is the 'too good to be true' part of your backtest.")

    st.subheader("Does it work in every era?")
    yr = pd.DataFrame({rule_name: m.calendar_year_returns(res.nav)["return"], "Buy and hold": m.calendar_year_returns(bh.nav)["return"]})
    decade = (1 + yr).groupby((yr.index // 10) * 10).prod() ** (1 / yr.groupby((yr.index // 10) * 10).size().to_numpy()[:, None]) - 1
    decade.index = [f"{d}s" for d in decade.index]
    decade["Rule − buy & hold (pts)"] = (decade[rule_name] - decade["Buy and hold"]) * 100
    st.dataframe(decade.style.format({rule_name: "{:.1%}", "Buy and hold": "{:.1%}", "Rule − buy & hold (pts)": "{:+.1f}"}), width="stretch")
    st.caption("Average return per year within each decade (partial decades at the ends). Try the century preset: trend rules and dip buying swapped "
               "places around 1990.")

# --------------------------------------------------------------------------- 5 rule card
with tabs[4]:
    st.markdown("**Write your rule down so that someone else (or an AI agent) could run it without asking you anything.** The card below is plain "
                "English for you and JSON for a machine: in the agentic-finance session, an agent reads this card every week and asks you before acting.")
    params = {k: S[k] for k in DEFAULTS if k.startswith({"trend_filter": "tf_", "golden_cross": "gc_", "vol_target": "vt_", "trend_vol": "vt_",
                                                          "buy_the_dip": "dip_", "trailing_stop": "st_"}[S["rule"]])}
    a, b_ = st.columns(2)
    stop_rule = a.text_area("I will stop using this rule if…", "it trails a 60/40 portfolio by more than 3 points a year over 3 years, "
                            "or its drawdown exceeds 1.5× the worst in its backtest.", key="card_stop")
    amount = b_.number_input("Money allocated to it (€)", 0, 10_000_000, int(min(in_rule, total)), step=1_000, key="card_amt")
    card = {
        "name": rule_name, "rule_in_plain_english": tx.RULES_PLAIN[S["rule"]][1], "asset": S["asset"], "parameters": params,
        "check": "monthly" if S.get("tf_check") == "monthly" and S["rule"] == "trend_filter" else ("monthly" if S["rule"] in ("vol_target", "trend_vol") else "daily close"),
        "execution": "next trading day after the signal, market-on-close or at the open", "cost_bps_one_way": S["cost"],
        "allocation_eur": amount, "loss_budget": {"historical_max_drawdown": round(lr["max_drawdown"], 3), "safety_factor": safety},
        "stop_using_if": stop_rule, "backtest": {"from": f"{res.nav.index[0]:%Y-%m-%d}", "to": f"{res.nav.index[-1]:%Y-%m-%d}",
                                                  "cagr": round(rs["CAGR"], 4), "max_drawdown": round(rs["Max drawdown"], 4)},
        "human_approval_required": True, "disclaimer": "Educational; not investment advice.",
    }
    st.code(json.dumps(card, indent=2, ensure_ascii=False), language="json")
    st.download_button("Download my rule card (JSON)", json.dumps(card, indent=2, ensure_ascii=False), "my_rule_card.json", "application/json", key="card_dl")

# --------------------------------------------------------------------------- build your own
with tabs[5]:
    st.markdown("**Build your own rule playground with any AI assistant** (free tiers work). Paste the prompt, read its restatement of the rules "
                "before it writes code, then run the audit prompt. Keep the file: it runs in your browser, with fresh data every month.")
    st.markdown(f"Data (daily, refreshed monthly): `{tx.KIT_URL}` · 100 years of US stocks: `{tx.LONG_URL}`")
    st.subheader("The build prompt")
    st.code(tx.BUILD_PROMPT, language="text")
    st.subheader("The audit prompt")
    st.code(tx.AUDIT_PROMPT, language="text")

# --------------------------------------------------------------------------- how this works
with tabs[6]:
    st.markdown("**How this works.** Daily closes with dividends reinvested (Yahoo Finance via the course engine, latest monthly refresh; "
                "the US market since 1926 from the Ken French data library). Cash earns the 3-month T-bill rate (FRED DTB3; one-month bills "
                "for the 1926 series). A signal uses closes up to day *t* and earns returns from day *t+1* ('next day'). A position that is partly "
                "invested drifts with prices; a trade happens only when the rule changes its target, from the drifted weight, paying the cost on the "
                "value traded. CAGR on calendar days / 365.25; volatility = std of daily returns × √252; Sharpe = (CAGR − average T-bill return) / volatility; "
                "maximum drawdown on the value path.")
    st.subheader("The rules")
    st.dataframe(pd.DataFrame([{"rule": v[0], "in plain English": v[1]} for v in tx.RULES_PLAIN.values()]), hide_index=True, width="stretch")
    st.subheader("Seven traps to check in any backtest of a trading rule")
    st.dataframe(pd.DataFrame(tx.TRAPS, columns=["trap", "what it does"]), hide_index=True, width="stretch")
    st.caption(ui.DISCLAIMER)
