from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yc_quant.fundamentals import (
    build_subsector_rollup,
    calculate_scores,
    clean_symbol,
    normalize,
    render_fundamentals_markdown,
    sanitize_financial_data,
    upsert_store,
)


def _fundamental_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Ticker": ["NVDA", "XOM", "JNJ"],
            "Revenue_Growth": [0.20, 0.05, 0.08],
            "ROE": [0.50, 0.20, 0.30],
            "ROA": [0.30, 0.10, 0.15],
            "PE_Ratio": [35.0, 12.0, 18.0],
            "Price_to_Book": [20.0, 2.0, 5.0],
            "Dividend_Yield": [0.001, 0.04, 0.03],
            "Debt_to_Equity": [0.20, 0.30, 0.50],
            "Profit_Margin": [0.50, 0.15, 0.20],
            "Market_Cap": [3.0e12, 5.0e11, 8.0e11],
            "Current_Price": [170.0, 110.0, 160.0],
        }
    )


def test_sanitize_replaces_implausible_values() -> None:
    frame = pd.DataFrame({"PE_Ratio": [10.0, 0.0, 1200.0], "ROE": [2.0, 2.1, -3.0]})
    result = sanitize_financial_data(frame)
    assert result["PE_Ratio"].tolist()[0] == 10.0
    assert np.isnan(result["PE_Ratio"].tolist()[1])
    assert np.isnan(result["PE_Ratio"].tolist()[2])
    assert result["ROE"].tolist()[0] == 2.0
    assert np.isnan(result["ROE"].tolist()[1])


def test_normalize_constant_series_is_five() -> None:
    result = normalize(pd.Series([3.0, 3.0, 3.0]))
    assert result.tolist() == [5.0, 5.0, 5.0]


def test_calculate_scores_produces_finite_total_scores() -> None:
    scored = calculate_scores(_fundamental_frame(), 0.4, 0.4, 0.2)
    assert scored["Total_Score"].notna().all()
    assert scored["Total_Score"].between(0, 10).all()
    assert scored.iloc[0]["Total_Score"] > scored.iloc[1]["Total_Score"]


def test_calculate_scores_requires_metrics() -> None:
    with pytest.raises(ValueError, match="Missing fundamental columns"):
        calculate_scores(pd.DataFrame({"Ticker": ["A"]}), 1, 1, 1)


def test_upsert_store_keeps_last_write_and_sorts() -> None:
    existing = pd.DataFrame({"Ticker": ["B", "A"], "Total_Score": [1.0, 2.0]})
    incoming = pd.DataFrame({"Ticker": ["A"], "Total_Score": [9.0]})
    result = upsert_store(incoming, existing, fetched_at="2026-01-01T00:00:00")
    assert result["Ticker"].tolist() == ["A", "B"]
    assert result.loc[result["Ticker"] == "A", "Total_Score"].iloc[0] == 9.0


def test_subsector_rollup_excludes_unclassified() -> None:
    scored = calculate_scores(_fundamental_frame(), 0.4, 0.4, 0.2)
    scored = scored.assign(Ticker=["NVDA", "XOM", "NOTREAL"])
    rollup = build_subsector_rollup(scored)
    assert "NOTREAL" not in rollup["name"].tolist()
    assert "semiconductors" in rollup["name"].tolist()


def test_render_fundamentals_markdown_formats_values() -> None:
    scored = calculate_scores(_fundamental_frame(), 0.4, 0.4, 0.2)
    report = render_fundamentals_markdown(scored, generated_at="2026-01-01")
    assert "# Fundamental Analysis" in report
    assert "$170.00" in report


def test_clean_symbol() -> None:
    assert clean_symbol(" brk-b ") == "BRK-B"
    assert clean_symbol("BF.B") == "BF.B"
    assert clean_symbol("bad symbol!") == "BADSYMBOL"

