"""DIS Lab engine: shared data loading and metrics for every DIS app and notebook.

    from engine import data, metrics
    prices = data.load_prices(["SPY", "AGG"])
    metrics.summary_table(prices, benchmark="SPY", rf=0.02)
"""

from . import backtest, checks, data, factors, fx, metrics, portfolio, regimes, risk, robo, robustness, signals, stylized, technical

__version__ = "0.8.0"
__all__ = ["backtest", "checks", "data", "factors", "fx", "metrics", "portfolio", "regimes", "risk", "robo", "robustness", "signals",
           "stylized", "technical"]
