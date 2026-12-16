"""Step 06 — fundamental analysis scoring (Growth / Value / Stability).

Writes ``fundamentals.csv/.md``, upserts ``Data/fundamentals/store.csv`` and
regenerates ``subsector_fundamentals.csv/.md``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from yc_quant.config import SUBSECTORS
from yc_quant.fundamentals import (
    build_subsector_rollup,
    calculate_scores,
    clean_symbol,
    render_fundamentals_markdown,
    render_rollup_markdown,
    sanitize_financial_data,
    upsert_store,
)
from yc_quant.paths import Workspace, resolve_workspace

from .common import (
    add_sector_columns,
    configure_stdout,
    configure_yfinance_cache,
    save_csv,
    save_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fundamentals")

WORKERS = 8


def safe_float(value: Any) -> float | None:
    """Convert a value to a finite float, or return ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def percent_to_decimal(value: float | None) -> float | None:
    """Convert a percentage value such as ``37.5`` to ``0.375``."""
    return value / 100 if value is not None else None


@lru_cache(maxsize=300)
def get_financial_data(ticker: str) -> dict[str, Any] | None:
    """Fetch financial metrics for one ticker via yfinance ``.info``."""
    import yfinance as yf

    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        current_price = (
            safe_float(info.get("currentPrice"))
            or safe_float(info.get("regularMarketPrice"))
            or safe_float(info.get("previousClose"))
        )
        dividend_yield = safe_float(info.get("trailingAnnualDividendYield"))
        if dividend_yield is None:
            dividend_rate = safe_float(info.get("dividendRate")) or safe_float(
                info.get("trailingAnnualDividendRate")
            )
            if dividend_rate is not None and current_price:
                dividend_yield = dividend_rate / current_price
        if dividend_yield is None:
            dividend_yield = safe_float(info.get("dividendYield"))
            if dividend_yield is not None and dividend_yield > 1:
                dividend_yield /= 100
        if dividend_yield is None:
            try:
                dividends = stock.dividends
                if dividends is not None and len(dividends):
                    cutoff = dividends.index.max() - pd.Timedelta(days=366)
                    annual_dividend = float(dividends[dividends.index >= cutoff].sum())
                    dividend_yield = annual_dividend / current_price if current_price else None
                else:
                    dividend_yield = 0.0
            except Exception:
                dividend_yield = None

        def _divide(left: Any, right: Any) -> float | None:
            left_value, right_value = safe_float(left), safe_float(right)
            if left_value is None or right_value in (None, 0):
                return None
            return left_value / right_value

        equity = info.get("stockholdersEquity") or info.get("totalStockholderEquity")
        total_debt = info.get("totalDebt")
        total_assets = info.get("totalAssets")
        total_revenue = info.get("totalRevenue")
        net_income = info.get("netIncomeToCommon") or info.get("netIncome")
        market_cap = safe_float(info.get("marketCap"))

        metrics = {
            "Ticker": ticker,
            "PE_Ratio": safe_float(info.get("forwardPE")) or safe_float(info.get("trailingPE")),
            "Debt_to_Equity": percent_to_decimal(safe_float(info.get("debtToEquity")))
            or _divide(total_debt, equity),
            "Revenue_Growth": safe_float(info.get("revenueGrowth")),
            "ROE": safe_float(info.get("returnOnEquity")) or _divide(net_income, equity),
            "ROA": safe_float(info.get("returnOnAssets")) or _divide(net_income, total_assets),
            "Gross_Margin": safe_float(info.get("grossMargins")),
            "EBITDA": safe_float(info.get("ebitda")),
            "Market_Cap": market_cap,
            "Dividend_Yield": dividend_yield,
            "Profit_Margin": safe_float(info.get("profitMargins"))
            or _divide(net_income, total_revenue),
            "EPS_Growth": safe_float(info.get("earningsGrowth"))
            or safe_float(info.get("earningsQuarterlyGrowth")),
            "Price_to_Book": safe_float(info.get("priceToBook")) or _divide(market_cap, equity),
            "Current_Price": current_price,
        }
        if all(value is None for key, value in metrics.items() if key != "Ticker"):
            return None
        return metrics
    except Exception as exc:
        logger.warning("fetch failed for %s: %s", ticker, exc)
        return None


def fetch_all(tickers: list[str]) -> list[dict[str, Any]]:
    """Fetch several tickers concurrently."""
    results: list[dict[str, Any] | None] = [None] * len(tickers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(get_financial_data, ticker): index
            for index, ticker in enumerate(tickers)
        }
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()
    return [result for result in results if result is not None]


def symbols_from_csv(path: Path, limit: int | None = None) -> list[str]:
    """Read ticker symbols from a CSV, first match wins."""
    if not path.exists():
        return []
    try:
        frame = pd.read_csv(path, dtype=str)
        if limit:
            frame = frame.head(limit)
        column = next((c for c in ("Symbol", "Ticker") if c in frame.columns), frame.columns[0])
        return [clean_symbol(symbol) for symbol in frame[column].dropna() if clean_symbol(symbol)]
    except Exception as exc:
        logger.warning("could not read %s: %s", path, exc)
        return []


def daily_tickers(workspace: Workspace) -> list[str]:
    """Today's hot set: top movers plus fresh 52-week names."""
    out: list[str] = []
    mover_files = (
        ("top_gainers.csv", 30),
        ("top_losers.csv", 15),
        ("new_tickers_52w.csv", 25),
    )
    for name, count in mover_files:
        out += symbols_from_csv(workspace.latest_dir / name, limit=count)
    return out


def group_tickers(kind: str, name: str) -> list[str]:
    """Resolve a subsector or sector name to its configured members."""
    if kind == "subsector":
        members = SUBSECTORS.get(name)
        if members is None:
            logger.error("unknown subsector %r — see yc_quant.config.SUBSECTORS", name)
            return []
    else:
        from yc_quant.config import SECTOR_MAPPING

        subsectors = SECTOR_MAPPING.get(name)
        if subsectors is None:
            logger.error(
                "unknown sector %r — options: %s", name, ", ".join(SECTOR_MAPPING)
            )
            return []
        members = [ticker for subsector in subsectors for ticker in SUBSECTORS.get(subsector, [])]
    return [clean_symbol(ticker) for ticker in members if clean_symbol(ticker)]


def candidate_tickers(workspace: Workspace) -> list[str]:
    """Fresh candidates from the latest 52-week and gainers files."""
    seen: set[str] = set()
    out: list[str] = []
    for name in ("new_tickers_52w.csv", "top_gainers.csv"):
        for symbol in symbols_from_csv(workspace.latest_dir / name):
            if symbol not in seen:
                seen.add(symbol)
                out.append(symbol)
    return out


def universe_tickers() -> list[str]:
    """Every ticker in the maintained universe, in definition order."""
    seen: set[str] = set()
    out: list[str] = []
    for members in SUBSECTORS.values():
        for raw in members:
            symbol = clean_symbol(raw)
            if symbol and symbol not in seen:
                seen.add(symbol)
                out.append(symbol)
    return out


def write_subsector_rollup(workspace: Workspace) -> None:
    """Aggregate the persistent store into per-subsector/sector tables."""
    store_path = workspace.fundamentals_store
    if not store_path.exists():
        return
    store = pd.read_csv(store_path, dtype={"Ticker": str})
    if store.empty:
        return
    rollup = build_subsector_rollup(store)
    if rollup.empty:
        return
    save_csv(rollup, "subsector_fundamentals", workspace.latest_dir)
    save_text(
        render_rollup_markdown(rollup, ticker_count=len(store)),
        "subsector_fundamentals",
        workspace.latest_dir,
    )


def main(argv: list[str] | None = None) -> int:
    """Run step 06."""
    parser = argparse.ArgumentParser(description="Fundamental analysis scoring (local, yfinance)")
    parser.add_argument("--tickers", help="comma-separated tickers (overrides sources)")
    parser.add_argument(
        "--daily", action="store_true", help="today's hot set: top movers + 52W names"
    )
    parser.add_argument("--subsector", metavar="NAME", help="score one configured subsector")
    parser.add_argument("--sector", metavar="NAME", help="score one broad sector")
    parser.add_argument("--all", action="store_true", help="score the full configured universe")
    parser.add_argument("--top", type=int, default=20, help="rows in the markdown report")
    parser.add_argument("--growth", type=float, default=0.4)
    parser.add_argument("--value", type=float, default=0.4)
    parser.add_argument("--risk", type=float, default=0.2)
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or workspace.latest_dir
    configure_yfinance_cache(workspace)

    if args.tickers:
        tickers = [clean_symbol(t) for t in args.tickers.split(",") if clean_symbol(t)]
        source = "--tickers"
    elif args.daily:
        tickers = daily_tickers(workspace)
        source = "--daily (movers + 52W)"
    elif args.subsector:
        tickers = group_tickers("subsector", args.subsector)
        source = f"--subsector {args.subsector}"
    elif args.sector:
        tickers = group_tickers("sector", args.sector)
        source = f"--sector {args.sector}"
    elif args.all:
        tickers = universe_tickers()
        source = "configured universe (all)"
    else:
        tickers = candidate_tickers(workspace)
        source = "latest/ candidates (new_tickers_52w + top_gainers)"

    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        logger.error("no tickers resolved — run the daily pipeline first or pass --tickers/--all")
        return 1

    if args.quiet:
        pass  # logger disabled for quiet mode
    else:
        logger.info("scoring %d tickers from %s", len(tickers), source)
    rows = fetch_all(tickers)
    if not args.quiet:
        logger.info("fetched fundamentals for %d/%d tickers", len(rows), len(tickers))
    if not rows:
        if not args.quiet:
            logger.error("no data returned — Yahoo may be rate-limiting; retry later")
        else:
            print("no data returned — Yahoo may be rate-limiting; retry later", file=sys.stderr)
        return 1

    frame = sanitize_financial_data(pd.DataFrame(rows))
    score_columns = [
        "Revenue_Growth",
        "ROE",
        "ROA",
        "PE_Ratio",
        "Price_to_Book",
        "Dividend_Yield",
        "Debt_to_Equity",
        "Profit_Margin",
        "Market_Cap",
    ]
    present = [column for column in score_columns if column in frame.columns]
    complete = frame[present].notna().all(axis=1)
    dropped = frame.loc[~complete, "Ticker"].tolist()
    if dropped:
        logger.info(
            "dropping %d tickers with missing metrics: %s",
            len(dropped),
            ", ".join(dropped[:10]),
        )
        frame = frame.loc[complete].reset_index(drop=True)
    if frame.empty:
        logger.error("no tickers left after filtering incomplete data")
        return 1

    frame = calculate_scores(frame, args.growth, args.value, args.risk)
    frame = (
        frame.dropna(subset=["Total_Score"])
        .sort_values("Total_Score", ascending=False)
        .reset_index(drop=True)
    )
    frame = add_sector_columns(frame, "Ticker")
    if frame.empty:
        logger.error("no tickers left after scoring")
        return 1

    existing = None
    if workspace.fundamentals_store.exists():
        try:
            existing = pd.read_csv(workspace.fundamentals_store, dtype={"Ticker": str})
        except Exception as exc:
            logger.warning("could not read store, overwriting: %s", exc)
    merged = upsert_store(frame, existing)
    workspace.fundamentals_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(workspace.fundamentals_store, index=False)
    write_subsector_rollup(workspace)
    logger.info("store now holds %d tickers; subsector rollup refreshed", len(merged))

    csv_path = save_csv(frame, "fundamentals", out_dir)
    report = render_fundamentals_markdown(
        frame,
        top_n=args.top,
        weights=(args.growth, args.value, args.risk),
    )
    md_path = save_text(report, "fundamentals", out_dir)

    logger.info("saved %s (%d rows) and %s", csv_path, len(frame), md_path)
    print("\nTop 10:\n")
    print(
        frame.head(10)[
            ["Ticker", "Total_Score", "Growth_Score", "Value_Score", "No_Risk_Score"]
        ]
        .round(2)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

