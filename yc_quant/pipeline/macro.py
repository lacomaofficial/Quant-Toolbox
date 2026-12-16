"""Step 01 — macro regime briefing, chaos ratios, and top movers.

Writes ``macro_briefing.md``, ``top_gainers.csv`` and ``top_losers.csv``.
Needs the private ``yft-max`` package for the horizon report and the Yahoo
screener API.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from yc_quant.paths import Workspace, resolve_workspace

from .common import (
    add_sector_columns,
    configure_stdout,
    require_yft_max,
    save_csv,
    save_text,
    timestamp,
)

GAINERS_CONFIG = {"primary": "DAY_GAINERS", "fallback": "day_gainers"}
LOSERS_CONFIG = {"primary": "DAY_LOSERS", "fallback": "day_losers"}
GAINER_COLS = ["Symbol", "Name", "Price", "Change %", "Volume", "Market Cap", "Subsector"]


def create_full_briefing(
    workspace: Workspace,
    out_dir: Path,
    gainer_count: int = 200,
    loser_count: int = 200,
) -> str:
    """Generate the macro report and save the movers."""
    print("GENERATING FULL MARKET BRIEFING...")
    require_yft_max("Step 01 (macro briefing)")
    from yft_max import generate_horizon_report
    from yft_max.yft_screener import YahooFinanceAPI

    macro_report = generate_horizon_report(print_report=False)

    api = YahooFinanceAPI()
    df_gainers = api.fetch_screener(GAINERS_CONFIG, count=gainer_count)
    df_losers = api.fetch_screener(LOSERS_CONFIG, count=loser_count)
    if df_gainers is not None:
        df_gainers = add_sector_columns(df_gainers, "Symbol")
    if df_losers is not None:
        df_losers = add_sector_columns(df_losers, "Symbol")

    full_report = [
        "# 🌍 MACRO REGIME & CHAOS SIGNALS",
        macro_report,
        "\n---\n",
        "# TOP DAY GAINERS (MICRO ALPHA)",
    ]

    if df_gainers is not None and not df_gainers.empty:
        available_cols = [c for c in GAINER_COLS if c in df_gainers.columns]
        display_df = df_gainers[available_cols].head(gainer_count)
        full_report.append(display_df.to_markdown(index=False))
        save_csv(df_gainers, "top_gainers", out_dir)
    else:
        full_report.append("❌ No gainer data retrieved.")

    full_report += ["\n---\n", "# TOP DAY LOSERS (DOWNSIDE ALPHA)"]
    if df_losers is not None and not df_losers.empty:
        available_cols = [c for c in GAINER_COLS if c in df_losers.columns]
        display_df = df_losers[available_cols].head(loser_count)
        full_report.append(display_df.to_markdown(index=False))
        save_csv(df_losers, "top_losers", out_dir)
    else:
        full_report.append("❌ No loser data retrieved.")

    final_output = "\n".join(full_report)
    print(final_output)
    return final_output


def main(argv: list[str] | None = None) -> int:
    """Run step 01."""
    parser = argparse.ArgumentParser(description="Macro regime + chaos ratios + top movers")
    parser.add_argument("--gainers", type=int, default=200, help="Number of day gainers to fetch")
    parser.add_argument("--losers", type=int, default=200, help="Number of day losers to fetch")
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or workspace.latest_dir

    report = create_full_briefing(
        workspace,
        out_dir,
        gainer_count=args.gainers,
        loser_count=args.losers,
    )
    path = save_text(
        f"<!-- generated {timestamp()} -->\n\n" + report,
        "macro_briefing",
        out_dir,
    )
    print(f"\nSaved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

