"""Session 6 texts shared by the Rules & risk page and the session documents (one source for every prompt)."""

KIT_URL = "https://raw.githubusercontent.com/jose-suarezlledo/dis_lab/main/data/kits/rules_data_s6.csv"
LONG_URL = "https://raw.githubusercontent.com/jose-suarezlledo/dis_lab/main/data/kits/us_market_1926_s6.csv"
APP_URL = "https://dislab-strategy-lab.streamlit.app/rules"
GAME_URL = "real_or_random.html"

RULES_PLAIN = {
    "trend_filter": ("200-day trend filter",
                     "Hold the ETF while its price is above its 200-day average; otherwise hold T-bills. Check once a month (last trading day)."),
    "golden_cross": ("Golden cross (50/200)",
                     "Hold the ETF while its 50-day average is above its 200-day average; otherwise T-bills."),
    "vol_target": ("Volatility targeting",
                   "Hold less when markets are turbulent: % in the ETF = 12% ÷ its volatility over the last 3 months (never above 100%), "
                   "reviewed monthly in 10% steps; the rest in T-bills."),
    "buy_the_dip": ("Buy the dip (2-day RSI)",
                    "When the ETF is above its 200-day average and its 2-day RSI falls below 10 (two sharp down days), buy; sell when it closes "
                    "above its 5-day average. Otherwise T-bills."),
    "trailing_stop": ("Trailing stop",
                      "Hold the ETF; sell if it falls 10% below its highest close since you bought; buy back when it closes above its 50-day average."),
    "trend_vol": ("Trend + volatility target",
                  "The 200-day filter decides whether to be in; volatility targeting decides how much. Both checked monthly."),
    "buy_and_hold": ("Buy and hold", "Hold the ETF all the time."),
}

BUILD_PROMPT = f"""You are my quant analyst. Build me a single-file HTML page (HTML + CSS + plain JavaScript, Plotly from a CDN, no build step) called my_rule_playground.html.

DATA. Fetch this CSV (daily closes, dividends reinvested, lines starting with # are notes): {KIT_URL}
Columns: date, SPY, QQQ, IWM, EFA, EEM, TLT, GLD, BTC-USD, AAPL, TBILL (value of cash), TBILL_RATE_PCT. A blank means the asset did not exist yet: skip it, never treat it as a 0% return. If the fetch fails, add a file picker for the same CSV.

WHAT THE PAGE DOES. I pick one asset and one long-only rule; the rest of the money sits in cash (TBILL). No short selling, no leverage. Rules, each with its parameters as inputs:
1. Trend filter: in while the close is above its N-day average (N = 200), checked daily or only on the last trading day of each month.
2. Golden cross: in while the 50-day average is above the 200-day average.
3. Volatility targeting: % in the asset = target (12%) / annualized volatility of the last 63 daily returns, capped at 100%, reviewed monthly, rounded down to 10% steps.
4. Buy the dip: buy when the close is above its 200-day average and the 2-day RSI (Wilder) is below 10; sell when the close is above its 5-day average.
5. Trailing stop: sell when the close is 10% below the highest close since buying; buy back when the close is above its 50-day average.

TIMING (most important). A signal computed with the close of day t can only earn the return of day t+1 onward. Add a switch "same-day signal (look-ahead trap)" that is OFF by default.
COSTS. Charge 5 basis points one-way on the value traded each time the position changes (an input).
A position that is partly invested drifts with prices between trades.

SHOW, for the rule and for buy-and-hold of the same asset over the same dates:
- growth of 100 (log scale) and the % invested over time;
- CAGR (calendar days / 365.25), volatility (daily std x sqrt(252)), Sharpe net of the T-bill return, maximum drawdown (on the value path), time in the market, trades per year;
- a "How much can I lose?" table: worst day, worst calendar month, worst 12 months, the 5th percentile of all 12-month returns ("a bad year, 1 in 20"), worst calendar year, maximum drawdown with its dates, longest time under water;
- a loss-budget box: "I have EUR A and can stand to lose EUR L" -> maximum to put in this rule = L / (|max drawdown| x 1.5), and the same for buy-and-hold;
- an in-sample / hold-out split: results 1993-2016 shown; results 2017-today hidden behind a button "I have registered my rule: reveal the hold-out".

Before writing code, restate every rule in one plain-English sentence and list your assumptions. Keep the code readable, with comments that say what each step does. Educational use only, not investment advice (write it in the footer)."""

AUDIT_PROMPT = """Audit the page you built, step by step, and show me the evidence:
1. Pick one trade: show the date the signal changed, the closes and the indicator values used, and the first day whose return the new position earned. Is it the next day?
2. Turn the same-day switch on and off: how much do CAGR and Sharpe change? Explain why.
3. Remove the last year of data: do any past signals or returns change? (If the past moves when you remove the future, the future was in the past.)
4. Check the first 200 days: is the 200-day average blank until it has 200 closes? Is any moving average started at 0?
5. Set costs to 0, 5 and 20 bps: how much does each rule lose? How many trades per year?
6. Compare your numbers with the course app (Strategy Lab, Rules & risk page) for the same rule, asset and dates. Explain any gap above 0.3 points of CAGR."""

TRAPS = [
    ("Same-day signal", "The position decided with today's close earns today's return. A 200-day rule on SPY jumps from about 9% to 20% a year with it."),
    ("Moving average started at 0", "An exponential average seeded at 0 sits far below the price for months: 'price above average' is stuck on."),
    ("No costs", "Buy the dip trades about 16 times a year: each 5 bps of cost takes almost a point of return a year (7.9% at 0 bps, 7.0% at 5 on SPY), before taxes."),
    ("A stock picked with hindsight", "Testing on Apple, today's largest company, is testing on the winner. Use broad ETFs."),
    ("Only one period", "The daily trend rule beat the US market before 1990 and lagged after; buying dips did the opposite. Split the sample."),
    ("Too many tries", "Try 50 variants and keep the best: the best looks great by luck. Pre-register, then test once on the hold-out."),
    ("Ignoring the worst case", "A backtest shows the worst loss of its own sample. Size the position for 1.5x that loss, and look at 1929, 1987 and 2008."),
]
