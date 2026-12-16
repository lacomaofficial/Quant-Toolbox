"""Persistent-store operations for per-ticker fundamentals."""

from __future__ import annotations

import pandas as pd


def upsert_store(
    scored: pd.DataFrame,
    existing: pd.DataFrame | None = None,
    fetched_at: str | None = None,
) -> pd.DataFrame:
    """Merge scored rows into a per-ticker store, keeping the newest row.

    This function is pure: it returns the merged frame and does not write files.
    The pipeline remains responsible for persistence.
    """
    if "Ticker" not in scored.columns:
        raise ValueError("Fundamental data must include a 'Ticker' column")
    incoming = scored.copy()
    timestamp = fetched_at or pd.Timestamp.now().isoformat(timespec="seconds")
    incoming["fetched_at"] = timestamp
    if existing is not None and not existing.empty:
        combined = pd.concat([existing, incoming], ignore_index=True)
    else:
        combined = incoming
    return (
        combined.drop_duplicates("Ticker", keep="last")
        .sort_values("Ticker")
        .reset_index(drop=True)
    )

