"""Market-price proxies for the global liquidity-cycle framework.

These are heuristics, not a central-bank liquidity nowcast.  The package
computes the indicators and regime; the analyst interprets them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFENSIVE_SECTORS = {"Consumer", "Healthcare", "Real Estate & Utilities"}
CYCLICAL_SECTORS = {
    "Technology",
    "Industrials & Defense",
    "Energy & Materials",
    "Financials",
}


@dataclass(frozen=True)
class LiquidityReading:
    """One liquidity indicator and its plain-language interpretation."""

    indicator: str
    value: str
    read: str


@dataclass(frozen=True)
class LiquidityPanel:
    """Liquidity readings, composite signals, and classified regime."""

    regime: str
    readings: tuple[LiquidityReading, ...]
    signals: dict[str, float] = field(default_factory=dict)


def return_pct(series: pd.Series, days: int) -> float:
    """Percentage return over ``days`` observations."""
    if len(series) <= days:
        return float("nan")
    return (series.iloc[-1] / series.iloc[-1 - days] - 1) * 100


def drawdown_pct(series: pd.Series, window: int = 252) -> float:
    """Percentage drawdown from the trailing high."""
    if series.empty:
        return float("nan")
    return (series.iloc[-1] / series.tail(window).max() - 1) * 100


def aligned_ratio(left: pd.Series, right: pd.Series) -> pd.Series:
    """Divide two price series after aligning them by date."""
    joined = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    return joined["left"] / joined["right"]


def regime_label(signals: Mapping[str, float]) -> str:
    """Classify the composite liquidity signal as easing, neutral, or tightening."""
    score = 0.0
    credit = signals.get("hyg_lqd_3m", float("nan"))
    if not np.isnan(credit):
        score += 1 if credit > 2 else (-1 if credit < -2 else 0)
    gold = signals.get("gold_3m", float("nan"))
    if not np.isnan(gold):
        score += 1 if gold > 3 else (-1 if gold < -3 else 0)
    rotation = signals.get("def_cyc_1m", float("nan"))
    if not np.isnan(rotation):
        score += -1 if rotation > 4 else (1 if rotation < -4 else 0)
    if score >= 2:
        return "EASING (liquidity expanding)"
    if score <= -2:
        return "TIGHTENING (liquidity contracting)"
    return "NEUTRAL / MIXED"


def build_liquidity_panel(
    prices: Mapping[str, pd.Series],
    heat: pd.DataFrame | None = None,
) -> LiquidityPanel:
    """Build liquidity readings from price series and optional sector heat data."""
    gold = prices.get("Gold")
    silver = prices.get("Silver")
    copper = prices.get("Copper")
    high_yield = prices.get("High-yield credit (HYG)")
    investment_grade = prices.get("IG credit (LQD)")
    bitcoin = prices.get("Bitcoin")
    treasury = prices.get("10Y Treasury yield")

    readings: list[LiquidityReading] = []
    signals: dict[str, float] = {}

    if gold is not None and silver is not None:
        gold_silver = aligned_ratio(gold, silver)
        level = gold_silver.iloc[-1]
        change = return_pct(gold_silver, 20)
        relative = return_pct(silver, 20) - return_pct(gold, 20)
        signals["gold_3m"] = return_pct(gold, 63)
        read = (
            "silver outperforming — monetary bull confirm"
            if relative > 2
            else "gold outperforming — silver lagging, no bull confirm"
            if relative < -2
            else "in line"
        )
        readings.append(
            LiquidityReading(
                "Gold/Silver ratio",
                f"{level:.1f}",
                f"20d {change:+.1f}% | Ag/Au 20d rel {relative:+.1f}% — {read}",
            )
        )

    if copper is not None and gold is not None:
        copper_gold = aligned_ratio(copper, gold)
        relative_3m = return_pct(copper, 63) - return_pct(gold, 63)
        readings.append(
            LiquidityReading(
                "Copper/Gold",
                f"{copper_gold.iloc[-1] * 1000:.2f}e-3",
                f"20d {return_pct(copper_gold, 20):+.1f}% | "
                f"3M rel {relative_3m:+.1f}% — growth vs fear",
            )
        )

    if high_yield is not None and investment_grade is not None:
        credit = aligned_ratio(high_yield, investment_grade)
        drawdown = drawdown_pct(high_yield)
        signals["hyg_lqd_3m"] = return_pct(credit, 63)
        readings.append(
            LiquidityReading(
                "HYG/LQD ratio",
                f"{credit.iloc[-1]:.3f}",
                f"3M {return_pct(credit, 63):+.1f}% | HYG 52w dd {drawdown:+.1f}% "
                "— credit risk appetite",
            )
        )

    if bitcoin is not None and gold is not None:
        relative_90d = return_pct(bitcoin, 63) - return_pct(gold, 63)
        readings.append(
            LiquidityReading(
                "BTC vs Gold 90d rel",
                f"{relative_90d:+.1f}%",
                "digital vs physical monetary hedge",
            )
        )

    if treasury is not None:
        readings.append(
            LiquidityReading(
                "10Y Treasury yield",
                f"{treasury.iloc[-1]:.2f}%",
                f"20d {return_pct(treasury, 20):+.0f}bp — rate direction",
            )
        )

    if heat is not None and not heat.empty:
        sectors = heat[heat["level"] == "sector"]
        defensive = sectors[sectors["name"].isin(DEFENSIVE_SECTORS)]["ret_1m_med"].mean()
        cyclical = sectors[sectors["name"].isin(CYCLICAL_SECTORS)]["ret_1m_med"].mean()
        spread = defensive - cyclical
        signals["def_cyc_1m"] = spread
        read = (
            "defensives leading — late-cycle rotation"
            if spread > 4
            else "cyclicals leading — early/mid-cycle"
            if spread < -4
            else "mixed"
        )
        readings.append(
            LiquidityReading(
                "Defensives vs cyclicals 1M",
                f"{spread:+.1f}%",
                read,
            )
        )

    return LiquidityPanel(
        regime=regime_label(signals),
        readings=tuple(readings),
        signals=signals,
    )


def render_liquidity_markdown(panel: LiquidityPanel, generated_at: str | None = None) -> str:
    """Render the liquidity panel as Markdown."""
    timestamp = generated_at or pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    lines = [
        "# Liquidity Cycle Panel",
        f"*Generated {timestamp} — market-price proxies for the global liquidity "
        "cycle (Howell/CrossBorder framework).*",
        "",
        "## Indicators",
        "",
        "| Indicator | Value | Read |",
        "|---|---|---|",
    ]
    for reading in panel.readings:
        lines.append(f"| {reading.indicator} | {reading.value} | {reading.read} |")
    lines.extend(
        [
            "",
            "## Regime",
            "",
            f"**{panel.regime}** — composite of credit appetite, metals bid, "
            "and defensive rotation. This is a heuristic read of price action, "
            "NOT the CrossBorder liquidity nowcast.",
            "",
            "## How to read it (Howell order)",
            "",
            "Assets respond to liquidity in sensitivity order:",
            "1. **Precious metals / BTC** — first responders",
            "2. **Credit (HYG/LQD)** — spreads widen as stress builds",
            "3. **Equities** — defensive rotation is a late-cycle warning",
            "",
            "Bull confirmation for metals: **silver outperforming gold**.",
            "",
        ]
    )
    return "\n".join(lines)

