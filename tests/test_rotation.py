from __future__ import annotations

import numpy as np
import pandas as pd

from yc_quant.rotation import aggregate_returns, build_heat, ticker_returns


def _close_panel() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=70, freq="D")
    aaa = np.linspace(100.0, 163.0, num=70)
    aaa[6] = 100.0
    aaa[48] = 163.0 / 1.21
    aaa[64] = 163.0 / 1.10
    return pd.DataFrame(
        {
            "AAA": aaa,
            "BBB": np.full(70, 200.0),
        },
        index=dates,
    )


def test_ticker_returns_uses_five_twenty_one_and_sixty_three_observations() -> None:
    result = ticker_returns(_close_panel())
    assert list(result.index) == ["AAA", "BBB"]
    assert np.isclose(result.loc["AAA", "ret_1w"], 10.0)
    assert np.isclose(result.loc["AAA", "ret_1m"], 21.0)
    assert np.isclose(result.loc["AAA", "ret_3m"], 63.0)
    assert result.loc["BBB", "ret_1m"] == 0.0


def test_short_history_is_excluded() -> None:
    closes = _close_panel().iloc[:20]
    result = ticker_returns(closes)
    assert result.empty


def test_aggregate_returns_uses_median_and_breadth() -> None:
    returns = pd.DataFrame(
        {
            "ret_1w": [1.0, -1.0, 3.0],
            "ret_1m": [10.0, -2.0, 4.0],
            "ret_3m": [20.0, -5.0, 8.0],
        },
        index=["AAA", "BBB", "CCC"],
    )
    result = aggregate_returns(returns, ["AAA", "BBB", "CCC", "MISSING"], "Group", "Sector")
    assert result is not None
    assert result["n_tickers"] == 3
    assert result["ret_1m_med"] == 4.0
    assert result["pct_pos_1m"] == 67.0
    assert result["best_1m"] == "AAA"
    assert result["worst_1m"] == "BBB"


def test_build_heat_creates_subsector_and_sector_rows() -> None:
    returns = ticker_returns(_close_panel())
    heat = build_heat(
        returns,
        groups={"group": ["AAA", "BBB"]},
        sector_mapping={"Sector": ["group"]},
    )
    assert set(heat["level"]) == {"subsector", "sector"}
    assert len(heat) == 2

