"""Minimal vendored yft_max — only what the daily pipeline uses.

The real ``yft-max`` package eagerly imports torch for its forecasting
models. The pipeline only needs the Yahoo-data helpers, which depend on
pandas / numpy / yfinance / requests / tqdm — so this shim provides them
without the ML stack. Functionality is identical to yft_max 0.2.0.
"""

from .yft_macro import generate_horizon_report
from .yft_screener import YahooFinanceAPI, TickerScreener, run_extraction

__all__ = [
    "generate_horizon_report",
    "YahooFinanceAPI",
    "TickerScreener",
    "run_extraction",
]
