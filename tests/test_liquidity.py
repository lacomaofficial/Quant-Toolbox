from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yc_quant.liquidity import (
    aligned_ratio,
    build_liquidity_panel,
    drawdown_pct,
    regime_label,
    return_pct,
)


def test_return_and_drawdown() -> None:
    series = pd.Series([100.0, 110.0, 99.0])
    assert return_pct(series, 2) == pytest.approx(-1.0)
    assert drawdown_pct(series) == pytest.approx(-10.0)


def test_aligned_ratio_drops_missing_dates() -> None:
    left = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2026-01-01", periods=3))
    right = pd.Series([1.0, 2.0], index=pd.date_range("2026-01-01", periods=2))
    assert aligned_ratio(left, right).tolist() == [1.0, 1.0]


def test_regime_thresholds() -> None:
    assert regime_label({"hyg_lqd_3m": 3, "gold_3m": 4}) == "EASING (liquidity expanding)"
    assert (
        regime_label({"hyg_lqd_3m": -3, "gold_3m": -4, "def_cyc_1m": 5})
        == "TIGHTENING (liquidity contracting)"
    )
    assert regime_label({"hyg_lqd_3m": 0, "gold_3m": 0}) == "NEUTRAL / MIXED"


def test_build_liquidity_panel_with_aligned_series() -> None:
    dates = pd.date_range("2026-01-01", periods=70, freq="D")
    prices = {
        "Gold": pd.Series(np.linspace(100, 130, 70), index=dates),
        "Silver": pd.Series(np.linspace(50, 70, 70), index=dates),
        "Copper": pd.Series(np.linspace(4, 5, 70), index=dates),
        "High-yield credit (HYG)": pd.Series(np.linspace(80, 90, 70), index=dates),
        "IG credit (LQD)": pd.Series(np.linspace(100, 102, 70), index=dates),
        "Bitcoin": pd.Series(np.linspace(1000, 1200, 70), index=dates),
        "10Y Treasury yield": pd.Series(np.linspace(4, 4.3, 70), index=dates),
    }
    heat = pd.DataFrame(
        [
            {"level": "sector", "name": "Technology", "ret_1m_med": 8.0},
            {"level": "sector", "name": "Consumer", "ret_1m_med": 2.0},
        ]
    )
    panel = build_liquidity_panel(prices, heat)
    assert panel.regime in {"EASING (liquidity expanding)", "NEUTRAL / MIXED"}
    assert {reading.indicator for reading in panel.readings} >= {
        "Gold/Silver ratio",
        "HYG/LQD ratio",
        "Defensives vs cyclicals 1M",
    }

