"""Ticker-universe configuration and classification helpers."""

from .universe import (
    SECTOR_MAPPING,
    SUBSECTORS,
    add_sector_columns,
    collect_universe,
    ticker_maps,
)

# Backwards-compatible alias: the original pipeline called this sector_maps().
sector_maps = ticker_maps

__all__ = [
    "SECTOR_MAPPING",
    "SUBSECTORS",
    "add_sector_columns",
    "collect_universe",
    "sector_maps",
    "ticker_maps",
]
