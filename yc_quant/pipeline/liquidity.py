"""Step 11 — liquidity-cycle panel (Howell / CrossBorder framework).

Writes ``liquidity.md``: a regime label plus an indicator table.  This is a
market-price proxy, not the central-bank nowcast.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from yc_quant.liquidity import build_liquidity_panel, render_liquidity_markdown
from yc_quant.paths import resolve_workspace

from .common import configure_stdout, configure_yfinance_cache, save_text, timestamp

TICKERS = {
    "GC=F": "Gold",
    "SI=F": "Silver",
    "HG=F": "Copper",
    "HYG": "High-yield credit (HYG)",
    "LQD": "IG credit (LQD)",
    "BTC-USD": "Bitcoin",
    "^TNX": "10Y Treasury yield",
}


def fetch_history() -> dict[str, pd.Series]:
    """One-year daily closes for all liquidity tickers."""
    import yfinance as yf

    end = datetime.now()
    start = end - timedelta(days=400)
    frame = yf.download(
        list(TICKERS),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )["Close"]
    out: dict[str, pd.Series] = {}
    for symbol, label in TICKERS.items():
        if symbol in frame.columns:
            series = frame[symbol].dropna()
            if len(series):
                out[label] = series
    return out


def main(argv: list[str] | None = None) -> int:
    """Run step 11."""
    parser = argparse.ArgumentParser(description="Liquidity-cycle panel")
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or workspace.latest_dir
    configure_yfinance_cache(workspace)

    prices = fetch_history()
    if not prices:
        print("liquidity: no price data fetched — skipping")
        return 0

    heat_path = workspace.latest_dir / "subsector_heat.csv"
    heat = None
    if heat_path.exists():
        try:
            heat = pd.read_csv(heat_path)
        except Exception:
            heat = None

    panel = build_liquidity_panel(prices, heat)
    markdown = render_liquidity_markdown(panel, generated_at=timestamp())
    save_text(markdown, "liquidity", out_dir)
    print(f"liquidity panel written — regime: {panel.regime}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

