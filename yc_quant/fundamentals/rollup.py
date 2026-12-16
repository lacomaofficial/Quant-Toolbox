"""Per-subsector and per-sector fundamental aggregation."""

from __future__ import annotations

import pandas as pd

from yc_quant.config import ticker_maps

from .scoring import to_markdown_table

ROLLUP_METRICS = [
    "PE_Ratio",
    "ROE",
    "Revenue_Growth",
    "Profit_Margin",
    "Debt_to_Equity",
    "Market_Cap",
]


def _rollup_rows(store: pd.DataFrame, level: str, column: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if store.empty or "Total_Score" not in store.columns:
        return rows
    for name, group in store.groupby(column, dropna=True):
        if name == "unclassified" or group.empty:
            continue
        best = group.loc[group["Total_Score"].idxmax()]
        worst = group.loc[group["Total_Score"].idxmin()]
        rows.append(
            {
                "level": level,
                "name": name,
                "n_scored": len(group),
                "pe_med": round(group["PE_Ratio"].median(), 1),
                "roe_med": round(group["ROE"].median(), 3),
                "rev_growth_med": round(group["Revenue_Growth"].median(), 3),
                "margin_med": round(group["Profit_Margin"].median(), 3),
                "debt_med": round(group["Debt_to_Equity"].median(), 2),
                "score_mean": round(group["Total_Score"].mean(), 2),
                "pct_strong": round((group["Total_Score"] >= 7).mean() * 100),
                "best": best["Ticker"],
                "worst": worst["Ticker"],
            }
        )
    return rows


def build_subsector_rollup(store: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a per-ticker fundamentals store into sector buckets."""
    if store.empty:
        return pd.DataFrame()
    subsector_of, sector_of = ticker_maps()
    classified = store.copy()
    classified["Subsector"] = classified["Ticker"].map(subsector_of).fillna("unclassified")
    classified["Sector"] = classified["Ticker"].map(sector_of).fillna("unclassified")
    rows = _rollup_rows(classified, "sector", "Sector") + _rollup_rows(
        classified, "subsector", "Subsector"
    )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["level", "score_mean"], ascending=[True, False]
    ).reset_index(drop=True)


def render_rollup_markdown(rollup: pd.DataFrame, ticker_count: int | None = None) -> str:
    """Render a fundamentals rollup as Markdown."""
    count = len(rollup)
    lines = [
        "# Subsector Fundamentals",
        "",
        f"*{count} ticker buckets scored (latest per ticker) · medians · "
        "score_mean = avg Total Score 0-10 · pct_strong = % scoring ≥7*",
        "",
    ]
    for level in ("sector", "subsector"):
        subset = rollup[rollup["level"] == level].sort_values(
            "score_mean", ascending=False
        )
        lines.extend(
            [
                f"## {level.title()} fundamentals",
                "",
                "| Name | N | P/E | ROE | RevGr | Margin | D/E | Score | %≥7 | Best | Worst |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for _, row in subset.iterrows():
            lines.append(
                f"| {row['name']} | {int(row['n_scored'])} | {row['pe_med']} "
                f"| {row['roe_med']} | {row['rev_growth_med']} | {row['margin_med']} "
                f"| {row['debt_med']} | {row['score_mean']} | {row['pct_strong']}% "
                f"| {row['best']} | {row['worst']} |"
            )
        lines.append("")
    if ticker_count is not None:
        lines[2] = f"*{ticker_count} tickers scored (latest per ticker) · medians · " \
                   "score_mean = avg Total Score 0-10 · pct_strong = % scoring ≥7*"
    return "\n".join(lines)


__all__ = [
    "ROLLUP_METRICS",
    "build_subsector_rollup",
    "render_rollup_markdown",
    "to_markdown_table",
]

