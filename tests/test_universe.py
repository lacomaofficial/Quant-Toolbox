from __future__ import annotations

import pandas as pd

from yc_quant.config import SECTOR_MAPPING, SUBSECTORS, add_sector_columns, ticker_maps


def test_universe_invariants() -> None:
    assert len(SUBSECTORS) == 36
    assert len(SECTOR_MAPPING) == 7
    unique_tickers = {ticker for members in SUBSECTORS.values() for ticker in members}
    assert len(unique_tickers) == 192


def test_ticker_maps_classify_known_and_unknown_symbols() -> None:
    subsector, sector = ticker_maps()
    assert subsector["NVDA"] == "semiconductors"
    assert sector["NVDA"] == "Technology"
    assert subsector["BRK-B"] == "insurance_diversified"
    assert "UNKNOWN" not in subsector


def test_add_sector_columns_does_not_mutate_input() -> None:
    frame = pd.DataFrame({"Symbol": [" nvda ", "UNKNOWN", "BRK-B"]})
    result = add_sector_columns(frame)
    assert result["Subsector"].tolist() == [
        "semiconductors",
        "unclassified",
        "insurance_diversified",
    ]
    assert result["Sector"].tolist() == ["Technology", "unclassified", "Financials"]
    assert "Subsector" not in frame.columns

