"""Return-window calculations and cross-sectional sector aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from yc_quant.config import SECTOR_MAPPING, collect_universe

DEFAULT_WINDOWS = {"1w": 5, "1m": 21, "3m": 63}


def ticker_returns(
    closes: pd.DataFrame,
    windows: Mapping[str, int] | None = None,
    min_history: int | None = None,
) -> pd.DataFrame:
    """Calculate trailing percentage returns for every ticker in a close panel.

    The index is expected to contain chronological dates and each column one
    ticker.  The result is indexed by ticker and contains ``ret_<window>``
    columns.
    """
    window_map = dict(DEFAULT_WINDOWS if windows is None else windows)
    required_history = min_history or (max(window_map.values()) + 5)
    rows: list[dict[str, object]] = []
    for ticker in closes.columns:
        series = closes[ticker].dropna()
        if len(series) < required_history:
            continue
        row: dict[str, object] = {"Ticker": ticker}
        for label, days in window_map.items():
            row[f"ret_{label}"] = (
                (series.iloc[-1] / series.iloc[-1 - days] - 1) * 100
                if len(series) > days
                else np.nan
            )
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["Ticker", *(f"ret_{key}" for key in window_map)]).set_index(
            "Ticker"
        )
    return pd.DataFrame(rows).set_index("Ticker")


def aggregate_returns(
    returns: pd.DataFrame,
    members: Sequence[str],
    name: str,
    sector: str | None = None,
    return_column: str = "ret_1m",
) -> dict[str, object] | None:
    """Aggregate ticker returns for one sector or subsector."""
    available = [ticker for ticker in members if ticker in returns.index]
    if not available:
        return None
    subset = returns.reindex(available)
    monthly = subset[return_column]
    return {
        "name": name,
        "sector": sector or "",
        "n_tickers": len(subset),
        "ret_1w_med": round(subset["ret_1w"].median(), 2),
        "ret_1m_med": round(monthly.median(), 2),
        "ret_3m_med": round(subset["ret_3m"].median(), 2),
        "pct_pos_1m": round((monthly > 0).mean() * 100, 0),
        "best_1m": monthly.idxmax(),
        "best_1m_ret": round(monthly.max(), 2),
        "worst_1m": monthly.idxmin(),
        "worst_1m_ret": round(monthly.min(), 2),
    }


def build_heat(
    returns: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
    sector_mapping: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Build the sector and subsector heat table from ticker returns."""
    group_map = dict(collect_universe() if groups is None else groups)
    sector_map = dict(SECTOR_MAPPING if sector_mapping is None else sector_mapping)
    rows: list[dict[str, object]] = []
    for subsector, members in group_map.items():
        sector = next(
            (name for name, names in sector_map.items() if subsector in names), None
        )
        row = aggregate_returns(returns, members, subsector, sector)
        if row:
            rows.append({**row, "level": "subsector"})
    for sector, subsectors in sector_map.items():
        members = [ticker for name in subsectors for ticker in group_map.get(name, [])]
        row = aggregate_returns(returns, members, sector, sector)
        if row:
            rows.append({**row, "level": "sector"})
    columns = [
        "level",
        "name",
        "sector",
        "n_tickers",
        "ret_1w_med",
        "ret_1m_med",
        "ret_3m_med",
        "pct_pos_1m",
        "best_1m",
        "best_1m_ret",
        "worst_1m",
        "worst_1m_ret",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows)[columns]


def _heat_table(heat: pd.DataFrame, level: str) -> str:
    subset = heat[heat["level"] == level].sort_values("ret_1m_med", ascending=False)
    lines = [
        f"## {level.title()} heat — median returns",
        "",
        "| Name | Sector | N | 1W | 1M | 3M | %pos 1M | Best | Worst |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in subset.iterrows():
        lines.append(
            f"| {row['name']} | {row['sector'] or '—'} | {int(row['n_tickers'])} "
            f"| {row['ret_1w_med']:+.1f}% | {row['ret_1m_med']:+.1f}% "
            f"| {row['ret_3m_med']:+.1f}% | {row['pct_pos_1m']:.0f}% "
            f"| {row['best_1m']} ({row['best_1m_ret']:+.1f}%) "
            f"| {row['worst_1m']} ({row['worst_1m_ret']:+.1f}%) |"
        )
    lines.append("")
    return "\n".join(lines)


def render_heat_markdown(
    heat: pd.DataFrame,
    ticker_count: int | None = None,
    fetched_count: int | None = None,
) -> str:
    """Render the heat table as Markdown."""
    count = len(heat)
    fetched = f"{fetched_count}/{count}" if fetched_count is not None else str(count)
    return "\n".join(
        [
            "# Subsector & Sector Heat",
            "",
            f"*{ticker_count or count} tickers with ≥68d history · median returns · "
            f"{fetched} fetched*",
            "",
            _heat_table(heat, "sector"),
            _heat_table(heat, "subsector"),
        ]
    )

