"""Step 09 — subsector and sector performance heat.

Downloads ~6 months of daily prices for the whole configured universe,
computes 1W/1M/3M returns per ticker, then aggregates to subsectors and
broad sectors.  Writes ``subsector_heat.csv`` and ``subsector_heat.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from yc_quant.config import collect_universe
from yc_quant.paths import resolve_workspace
from yc_quant.rotation import build_heat, render_heat_markdown, ticker_returns

from .common import configure_stdout, configure_yfinance_cache, save_csv, save_text

PERIOD = "6mo"


def fetch_closes(tickers: list[str], period: str = PERIOD) -> pd.DataFrame:
    """Batched download of daily closes (dates x tickers)."""
    import yfinance as yf

    data = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        closes = data.xs("Close", axis=1, level=1)
    else:
        closes = (
            data[["Close"]].rename(columns={"Close": tickers[0]})
            if len(tickers) == 1
            else data
        )
    return closes.sort_index()


def main(argv: list[str] | None = None) -> int:
    """Run step 09."""
    parser = argparse.ArgumentParser(description="Subsector/sector performance heat")
    parser.add_argument("--period", default=PERIOD)
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or workspace.latest_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_yfinance_cache(workspace)

    groups = collect_universe()
    all_tickers = sorted({ticker for members in groups.values() for ticker in members})
    print(f"Universe: {len(groups)} subsectors, {len(all_tickers)} unique tickers")

    closes = fetch_closes(all_tickers, period=args.period)
    fetched = len(closes.columns)
    print(f"Downloaded {fetched}/{len(all_tickers)} tickers ({len(closes)} trading days)")

    returns = ticker_returns(closes)
    print(f"Computed returns for {len(returns)} tickers")

    heat = build_heat(returns, groups)
    save_csv(heat, "subsector_heat", out_dir)

    markdown = render_heat_markdown(
        heat,
        ticker_count=len(returns),
        fetched_count=fetched,
    )
    path = save_text(markdown, "subsector_heat", out_dir)
    print(f"Saved subsector_heat.csv + .md -> {path.parent}")
    if fetched < len(all_tickers):
        missing = sorted(set(all_tickers) - set(closes.columns))
        print(f"  missing tickers ({len(missing)}): {', '.join(missing[:15])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

