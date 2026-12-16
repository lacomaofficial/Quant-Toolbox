"""Deterministic Growth / Value / Stability scoring.

The calculation intentionally matches the pipeline's established behavior:
winsorized percentile normalization, component-level minimum-data rules, and
weight renormalization when partial components are unavailable.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def safe_float(value: Any) -> float | None:
    """Convert a value to a finite float, or return ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def percent_to_decimal(value: float | None) -> float | None:
    """Convert a percentage value such as ``37.5`` to ``0.375``."""
    return value / 100 if value is not None else None


def clean_symbol(raw: str) -> str:
    """Normalize a ticker symbol while preserving dots and hyphens."""
    return re.sub(r"[^A-Za-z0-9.\-]", "", str(raw).strip()).upper()


def sanitize_financial_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace implausible or non-positive financial metrics with NaN."""
    result = frame.copy()
    bounded = {
        "ROE": (-2, 2),
        "ROA": (-2, 2),
        "Profit_Margin": (-2, 2),
        "Gross_Margin": (-2, 2),
        "Revenue_Growth": (-1, 5),
        "EPS_Growth": (-1, 5),
    }
    for column, (lower, upper) in bounded.items():
        if column in result.columns:
            result[column] = result[column].where(
                result[column].between(lower, upper, inclusive="both"), np.nan
            )
    for column in ("Debt_to_Equity", "Dividend_Yield"):
        if column in result.columns:
            result[column] = result[column].where(result[column] >= 0, np.nan)
    for column in ("PE_Ratio", "Price_to_Book"):
        if column in result.columns:
            result[column] = result[column].where(
                result[column].gt(0) & result[column].lt(1000), np.nan
            )
    for column in ("Market_Cap", "EBITDA"):
        if column in result.columns:
            result[column] = result[column].where(result[column] > 0, np.nan)
    if "Current_Price" in result.columns:
        result["Current_Price"] = result["Current_Price"].where(
            result["Current_Price"] > 0, np.nan
        )
    return result


def normalize(series: pd.Series, reverse: bool = False) -> pd.Series:
    """Winsorize and map a metric to a 0-10 cross-sectional score."""
    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    if valid.nunique() <= 1:
        return pd.Series(5.0, index=series.index, dtype=float)
    low, high = valid.quantile(0.10), valid.quantile(0.90)
    if high <= low:
        return pd.Series(5.0, index=series.index, dtype=float)
    clipped = series.clip(low, high)
    normalized = ((clipped - low) / (high - low)).clip(0, 1)
    return 10 * (1 - normalized) if reverse else 10 * normalized


def calculate_scores(
    frame: pd.DataFrame,
    growth_weight: float,
    value_weight: float,
    risk_weight: float,
) -> pd.DataFrame:
    """Calculate Growth, Value, No-Risk, and Total scores."""
    required = {
        "Revenue_Growth",
        "ROE",
        "ROA",
        "PE_Ratio",
        "Price_to_Book",
        "Dividend_Yield",
        "Debt_to_Equity",
        "Profit_Margin",
        "Market_Cap",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing fundamental columns: {', '.join(missing)}")

    scored = frame.copy()
    scored["Revenue_Growth_Score"] = normalize(frame["Revenue_Growth"])
    scored["ROE_Score"] = normalize(frame["ROE"])
    scored["ROA_Score"] = normalize(frame["ROA"])
    growth_columns = ["Revenue_Growth_Score", "ROE_Score", "ROA_Score"]
    scored["Growth_Score"] = scored[growth_columns].mean(axis=1).where(
        scored[growth_columns].notna().sum(axis=1) >= 2
    )

    scored["PE_Ratio_Score"] = normalize(frame["PE_Ratio"], reverse=True)
    scored["Price_to_Book_Score"] = normalize(frame["Price_to_Book"], reverse=True)
    scored["Dividend_Yield_Score"] = normalize(frame["Dividend_Yield"])
    value_columns = ["PE_Ratio_Score", "Price_to_Book_Score", "Dividend_Yield_Score"]
    scored["Value_Score"] = scored[value_columns].mean(axis=1).where(
        scored[value_columns].notna().sum(axis=1) >= 2
    )

    scored["Debt_to_Equity_No_Risk_Score"] = normalize(
        frame["Debt_to_Equity"], reverse=True
    )
    scored["Profit_Margin_No_Risk_Score"] = normalize(frame["Profit_Margin"])
    scored["Market_Cap_No_Risk_Score"] = normalize(frame["Market_Cap"])
    risk_columns = [
        "Debt_to_Equity_No_Risk_Score",
        "Profit_Margin_No_Risk_Score",
        "Market_Cap_No_Risk_Score",
    ]
    scored["No_Risk_Score"] = scored[risk_columns].mean(axis=1).where(
        scored[risk_columns].notna().sum(axis=1) >= 2
    )

    total_weight = growth_weight + value_weight + risk_weight
    if total_weight == 0:
        growth_weight = value_weight = risk_weight = 1 / 3
    else:
        growth_weight /= total_weight
        value_weight /= total_weight
        risk_weight /= total_weight

    component_weights = pd.Series(
        {
            "Growth_Score": growth_weight,
            "Value_Score": value_weight,
            "No_Risk_Score": risk_weight,
        }
    )
    components = scored[list(component_weights.index)]
    available_weight = components.notna().mul(component_weights, axis=1).sum(axis=1)
    scored["Total_Score"] = (
        components.fillna(0).mul(component_weights, axis=1).sum(axis=1)
        / available_weight.replace(0, np.nan)
    )
    return scored


def to_markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table."""
    if frame.empty:
        return "_no data_"
    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for _, row in frame.iterrows()
    ]
    return "\n".join([header, separator, *rows])


def render_fundamentals_markdown(
    scored: pd.DataFrame,
    top_n: int = 20,
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
    generated_at: str | None = None,
) -> str:
    """Render the top-scored fundamentals as a compact Markdown report."""
    columns = [
        "Ticker",
        "Current_Price",
        "Total_Score",
        "Growth_Score",
        "Value_Score",
        "No_Risk_Score",
        "PE_Ratio",
        "Price_to_Book",
        "ROE",
        "Revenue_Growth",
        "Debt_to_Equity",
        "Market_Cap",
    ]
    top = scored.head(top_n)[[column for column in columns if column in scored.columns]].copy()
    for column in ("ROE", "Revenue_Growth"):
        if column in top.columns:
            top[column] = top[column].map(
                lambda value: f"{value * 100:.1f}%" if pd.notna(value) else "N/A"
            )
    for column in ("PE_Ratio", "Price_to_Book", "Debt_to_Equity"):
        if column in top.columns:
            top[column] = top[column].map(
                lambda value: f"{value:.2f}" if pd.notna(value) else "N/A"
            )
    if "Current_Price" in top.columns:
        top["Current_Price"] = top["Current_Price"].map(
            lambda value: f"${value:,.2f}" if pd.notna(value) else "N/A"
        )
    if "Market_Cap" in top.columns:
        top["Market_Cap"] = top["Market_Cap"].map(
            lambda value: f"${value / 1e9:,.1f}B" if pd.notna(value) else "N/A"
        )
    for column in ("Total_Score", "Growth_Score", "Value_Score", "No_Risk_Score"):
        if column in top.columns:
            top[column] = top[column].round(2)

    timestamp = generated_at or str(pd.Timestamp.now())
    return (
        "# Fundamental Analysis — Growth / Value / Stability\n\n"
        f"Generated: {timestamp} | tickers scored: {len(scored)} | "
        f"weights growth={weights[0]:.2f} value={weights[1]:.2f} "
        f"risk={weights[2]:.2f}\n\n"
        "Scores are winsorized 0–10 per component (higher = better).\n\n"
        f"{to_markdown_table(top)}\n"
    )

