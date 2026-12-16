"""Step 02 — screen for stocks with strong 52-week gains.

Writes ``new_tickers_52w.csv``.  Needs the private ``yft-max`` package.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from yc_quant.paths import resolve_workspace

from .common import add_sector_columns, configure_stdout, require_yft_max, save_csv

NUMERIC_COLS = ["Price", "Change", "52W High", "52W Low", "Market Cap", "Volume", "Avg Vol (3M)"]
PCT_COLS = ["Change %", "52W Change %"]
DISPLAY_COLS = [
    "Symbol",
    "Name",
    "Price",
    "Change",
    "Change %",
    "Volume",
    "Avg Vol (3M)",
    "Market Cap",
    "52W Change %",
    "52W High",
    "52W Low",
]


def clean_numbers(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip display formatting so the CSV is analyzable."""
    result = frame.copy()
    for column in NUMERIC_COLS:
        if column in result.columns:
            result[column] = result[column].astype(str).str.replace(r"[$,]", "", regex=True)
            result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in PCT_COLS:
        if column in result.columns:
            result[column] = result[column].astype(str).str.replace(r"[%$+,]", "", regex=True)
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def main(argv: list[str] | None = None) -> int:
    """Run step 02."""
    parser = argparse.ArgumentParser(description="Screen for 30-250% 52-week gainers")
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or workspace.latest_dir

    yft_max = require_yft_max("Step 02 (52-week screener)")
    screener = yft_max.TickerScreener()
    results = screener.run()
    if results is None or results.empty:
        print("No results returned.")
        return 1

    results = results[[column for column in DISPLAY_COLS if column in results.columns]]
    clean = add_sector_columns(clean_numbers(results), "Symbol")
    path = save_csv(clean, "new_tickers_52w", out_dir)
    print(f"\nSaved {len(clean)} rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

