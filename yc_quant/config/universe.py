"""The maintained equity universe used by the YC research pipeline.

Subsector order and ticker order are preserved because the upstream research
workflow relies on stable, human-readable output.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

SUBSECTORS: dict[str, list[str]] = {
    "semiconductors": ["NVDA", "AMD", "AVGO", "MRVL", "TSM", "KLAC", "TXN", "QCOM"],
    "semi_equipment": ["ASML", "AMAT", "LRCX", "TER", "ENTG", "KLIC"],
    "hyperscalers": ["MSFT", "GOOGL", "AMZN", "META"],
    "ai_infrastructure": ["ANET", "HPE", "SMCI", "VRT", "POWL", "ETN", "GEV"],
    "software_apps": ["CRM", "NOW", "ADBE", "WDAY", "TEAM", "MANH", "TYL", "FICO"],
    "software_infra": ["ORCL", "SNOW", "DDOG", "MDB", "NET", "PLTR"],
    "cybersecurity": ["CRWD", "ZS", "OKTA", "S", "PANW"],
    "tech_hardware": ["AAPL", "DELL", "HPQ", "NTAP", "STX", "WDC"],
    "defense_primes": ["LMT", "RTX", "NOC", "GD", "LHX"],
    "defense_autonomy": ["KTOS", "AVAV", "AXON", "TXT"],
    "oil_e_and_p": ["FANG", "CVX", "DVN", "XOM", "OXY", "COP"],
    "refiners": ["VLO", "MPC", "PSX", "DINO"],
    "oilfield_services": ["SLB", "HAL", "BKR", "FTI"],
    "tankers": ["DHT", "STNG", "TNK", "FRO", "INSW"],
    "gold_miners": ["FNV", "WPM", "RGLD", "NEM", "GOLD", "AEM"],
    "base_metals": ["FCX", "SCCO", "TECK", "MP"],
    "chemicals": ["LIN", "APD", "SHW", "DD", "DOW"],
    "healthcare_mega": ["LLY", "JNJ", "ABBV", "MRK", "PFE", "ABT"],
    "biopharma": ["AMGN", "REGN", "ARGX", "GILD", "VRTX", "BIIB"],
    "medtech": ["MDT", "ZBH", "PODD", "GEHC", "ISRG", "BSX"],
    "managed_care": ["UNH", "ELV", "CI", "HUM", "MOH", "CNC"],
    "hospitals": ["HCA", "THC", "UHS", "EHC"],
    "pharma_distribution": ["MCK", "COR", "CAH", "HSIC"],
    "consumer_staples": ["WMT", "COST", "PG", "KO", "PEP", "CL"],
    "consumer_disc": ["HD", "LOW", "MCD", "NKE", "TJX", "TGT"],
    "autos_ev": ["TSLA", "GM", "F", "RIVN"],
    "banks": ["JPM", "BAC", "C", "WFC", "GS", "MS"],
    "payments_fintech": ["V", "MA", "AXP", "PYPL"],
    "insurance_diversified": ["BRK-B", "PGR", "ALL", "CB"],
    "utilities": ["NEE", "DUK", "SO", "D", "AEP", "XEL"],
    "reits_diversified": ["PLD", "O", "SPG", "VICI", "PSA"],
    "homebuilders": ["DHI", "LEN", "PHM", "NVR", "TOL"],
    "industrials": ["CAT", "DE", "HON", "EMR", "PH", "GWW"],
    "transports_rail": ["UNP", "CSX", "NSC", "CP", "CNI"],
    "airlines": ["DAL", "UAL", "LUV", "AAL", "ALK"],
    "it_services_gov": ["BAH", "CACI", "LDOS", "SAIC", "KBR"],
}

SECTOR_MAPPING: dict[str, list[str]] = {
    "Technology": [
        "semiconductors",
        "semi_equipment",
        "hyperscalers",
        "ai_infrastructure",
        "software_apps",
        "software_infra",
        "cybersecurity",
        "tech_hardware",
    ],
    "Healthcare": [
        "healthcare_mega",
        "biopharma",
        "medtech",
        "managed_care",
        "hospitals",
        "pharma_distribution",
    ],
    "Financials": ["banks", "payments_fintech", "insurance_diversified"],
    "Industrials & Defense": [
        "defense_primes",
        "defense_autonomy",
        "industrials",
        "transports_rail",
        "airlines",
        "it_services_gov",
    ],
    "Energy & Materials": [
        "oil_e_and_p",
        "refiners",
        "oilfield_services",
        "tankers",
        "gold_miners",
        "base_metals",
        "chemicals",
    ],
    "Consumer": ["consumer_staples", "consumer_disc", "autos_ev"],
    "Real Estate & Utilities": ["utilities", "reits_diversified", "homebuilders"],
}


def collect_universe() -> dict[str, list[str]]:
    """Return a copy of the configured subsector-to-ticker mapping."""
    return {name: list(members) for name, members in SUBSECTORS.items()}


def ticker_maps() -> tuple[dict[str, str], dict[str, str]]:
    """Build ticker-to-subsector and ticker-to-sector lookup tables."""
    subsector_of: dict[str, str] = {}
    sector_of: dict[str, str] = {}
    for sector, subsectors in SECTOR_MAPPING.items():
        for subsector in subsectors:
            for ticker in SUBSECTORS.get(subsector, []):
                symbol = ticker.upper().strip()
                subsector_of[symbol] = subsector
                sector_of[symbol] = sector
    return subsector_of, sector_of


def add_sector_columns(
    frame: pd.DataFrame,
    symbol_col: str = "Symbol",
    mappings: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Add ``Subsector`` and ``Sector`` columns without mutating the input.

    Tickers outside the maintained universe are classified as ``unclassified``.
    ``mappings`` may provide pre-built ``(subsector_map, sector_map)`` pairs to
    avoid rebuilding lookups in repeated analyses.
    """
    if symbol_col not in frame.columns:
        return frame.copy()

    subsector_of, sector_of = tuple(mappings) if mappings is not None else ticker_maps()
    result = frame.copy()
    symbols = result[symbol_col].astype(str).str.upper().str.strip()
    result["Subsector"] = symbols.map(subsector_of).fillna("unclassified")
    result["Sector"] = symbols.map(sector_of).fillna("unclassified")
    return result

