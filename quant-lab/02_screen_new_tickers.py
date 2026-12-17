"""02 — Screen for stocks with strong 52-week gains.

Ported from Find_New_Tickers.ipynb. Writes:
  outputs/latest/new_tickers_52w.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LATEST_DIR, add_sector_columns, save_csv  # noqa: E402

from yft_max import TickerScreener  # noqa: E402

NUMERIC_COLS = ["Price", "Change", "52W High", "52W Low", "Market Cap", "Volume", "Avg Vol (3M)"]
PCT_COLS = ["Change %", "52W Change %"]
# Same columns the notebook prints (run() returns the full raw Yahoo quote too)
DISPLAY_COLS = ["Symbol", "Name", "Price", "Change", "Change %", "Volume",
                "Avg Vol (3M)", "Market Cap", "52W Change %", "52W High", "52W Low"]


def clean_numbers(df):
    """TickerScreener.run() returns display-formatted strings ('$32.50', '30.42%').
    Strip formatting so the CSV is analyzable."""
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r"[$,]", "", regex=True)
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in PCT_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r"[%$+,]", "", regex=True)
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen for 30-250% 52-week gainers")
    parser.add_argument("--out", type=Path, default=LATEST_DIR, help="Output directory")
    args = parser.parse_args()

    screener = TickerScreener()
    results = screener.run()

    if results is None or results.empty:
        print("No results returned.")
        return 1

    results = results[[c for c in DISPLAY_COLS if c in results.columns]]
    clean = add_sector_columns(clean_numbers(results), "Symbol")
    path = save_csv(clean, "new_tickers_52w", out_dir=args.out)
    print(f"\nSaved {len(clean)} rows -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
