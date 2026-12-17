"""01 — Macro regime briefing + chaos ratios + Top gainers/losers.

Ported from Macro_Data.ipynb. Writes:
  outputs/latest/macro_briefing.md   (macro panel + chaos ratios, markdown)
  outputs/latest/top_gainers.csv     (Top day gainers)
  outputs/latest/top_losers.csv      (Top day losers)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LATEST_DIR, add_sector_columns, save_csv, save_text, timestamp  # noqa: E402

from yft_max import generate_horizon_report  # noqa: E402
from yft_max.yft_screener import YahooFinanceAPI  # noqa: E402

GAINERS_CONFIG = {"primary": "DAY_GAINERS", "fallback": "day_gainers"}
LOSERS_CONFIG = {"primary": "DAY_LOSERS", "fallback": "day_losers"}
GAINER_COLS = ["Symbol", "Name", "Price", "Change %", "Volume", "Market Cap",
               "Subsector"]


def create_full_briefing(gainer_count: int = 200, loser_count: int = 200) -> str:
    print("GENERATING FULL MARKET BRIEFING...")

    macro_report = generate_horizon_report(print_report=False)

    api = YahooFinanceAPI()
    df_gainers = api.fetch_screener(GAINERS_CONFIG, count=gainer_count)
    df_losers = api.fetch_screener(LOSERS_CONFIG, count=loser_count)
    if df_gainers is not None:
        df_gainers = add_sector_columns(df_gainers, "Symbol")
    if df_losers is not None:
        df_losers = add_sector_columns(df_losers, "Symbol")

    full_report = ["# 🌍 MACRO REGIME & CHAOS SIGNALS", macro_report, "\n---\n",
                   "# TOP DAY GAINERS (MICRO ALPHA)"]

    if df_gainers is not None and not df_gainers.empty:
        available_cols = [c for c in GAINER_COLS if c in df_gainers.columns]
        display_df = df_gainers[available_cols].head(gainer_count)
        full_report.append(display_df.to_markdown(index=False))
        save_csv(df_gainers, "top_gainers")
    else:
        full_report.append("❌ No gainer data retrieved.")

    full_report += ["\n---\n", "# TOP DAY LOSERS (DOWNSIDE ALPHA)"]

    if df_losers is not None and not df_losers.empty:
        available_cols = [c for c in GAINER_COLS if c in df_losers.columns]
        display_df = df_losers[available_cols].head(loser_count)
        full_report.append(display_df.to_markdown(index=False))
        save_csv(df_losers, "top_losers")
    else:
        full_report.append("❌ No loser data retrieved.")

    final_output = "\n".join(full_report)
    print(final_output)
    return final_output


def main() -> int:
    parser = argparse.ArgumentParser(description="Macro regime + chaos ratios + top gainers/losers")
    parser.add_argument("--gainers", type=int, default=200, help="Number of day gainers to fetch")
    parser.add_argument("--losers", type=int, default=200, help="Number of day losers to fetch")
    parser.add_argument("--out", type=Path, default=LATEST_DIR, help="Output directory")
    args = parser.parse_args()

    report = create_full_briefing(gainer_count=args.gainers, loser_count=args.losers)
    path = save_text(f"<!-- generated {timestamp()} -->\n\n" + report,
                     "macro_briefing", out_dir=args.out)
    print(f"\nSaved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
