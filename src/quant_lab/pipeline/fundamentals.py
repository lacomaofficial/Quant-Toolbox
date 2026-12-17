"""06 — Fundamental analysis scoring (Growth / Value / Stability).

Ported from the Fundamental_Financial_Analysis Gradio app — same yfinance
metrics, sanitization, winsorized normalization and weighted scoring, minus
the UI. Runs fully local; no app or cloud needed.

Ticker sources (first match wins):
  --tickers "AAPL,MSFT,..."   explicit list
  --daily                     today's hot set: top 30 gainers
                              + top 15 losers + top 25 52W names (~≤100) —
                              what run_daily.py uses
  --subsector NAME            one config/tickers.py subsector (e.g. gold_miners)
  --sector NAME               one broad sector (all its subsectors)
  --all                       every ticker in config/tickers.py (~250 names)
  (default)                   union of Symbol columns from latest/
                              new_tickers_52w.csv + top_gainers.csv — the
                              fresh candidates, which is when fundamentals
                              matter most

Every run also UPSERTS results into Data/fundamentals/store.csv (latest
metrics per ticker) and regenerates subsector_fundamentals.csv/.md — the
per-subsector rollup that joins with subsector_heat. Coverage grows over
time, which keeps Yahoo's .info endpoint happy.

Writes to outputs/latest/:
  fundamentals.csv   all metrics + scores for the scored set
  fundamentals.md    top-20 summary table
  subsector_fundamentals.csv/.md   per-subsector/sector rollup of the store

    python 06_fundamentals.py                 # fresh candidates
    python 06_fundamentals.py --daily         # run_daily's bounded set
    python 06_fundamentals.py --subsector gold_miners
    python 06_fundamentals.py --all           # full config universe
    python 06_fundamentals.py --tickers NVDA,AMD --top 10
"""

import argparse
import asyncio
import concurrent.futures
import logging
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from quant_lab.common import DATA_DIR, LATEST_DIR, add_sector_columns, save_csv, save_text, sector_maps
from quant_lab.config import tickers as tickers_mod

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fundamentals")

WORKERS = 8  # polite concurrency for Yahoo's .info endpoint


# ---------------------------------------------------------------------------
# Data fetch (ported from the app)
# ---------------------------------------------------------------------------

def safe_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def percent_to_decimal(value: Optional[float]) -> Optional[float]:
    return value / 100 if value is not None else None


@lru_cache(maxsize=300)
def get_financial_data(ticker: str) -> Optional[Dict[str, Any]]:
    """Fetch financial metrics for one ticker via yfinance .info."""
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
                divs = stock.dividends
                if divs is not None and len(divs):
                    cutoff = divs.index.max() - pd.Timedelta(days=366)
                    annual_div = float(divs[divs.index >= cutoff].sum())
                    dividend_yield = annual_div / current_price if current_price else None
                else:
                    dividend_yield = 0.0
            except Exception:
                dividend_yield = None

        def _div(a, b):
            a, b = safe_float(a), safe_float(b)
            return a / b if a is not None and b not in (None, 0) else None

        equity = info.get("stockholdersEquity") or info.get("totalStockholderEquity")
        total_debt = info.get("totalDebt")
        total_assets = info.get("totalAssets")
        total_revenue = info.get("totalRevenue")
        net_income = info.get("netIncomeToCommon") or info.get("netIncome")
        market_cap = safe_float(info.get("marketCap"))

        metrics = {
            "Ticker": ticker,
            "PE_Ratio": safe_float(info.get("forwardPE")) or safe_float(info.get("trailingPE")),
            "Debt_to_Equity": percent_to_decimal(safe_float(info.get("debtToEquity"))) or _div(total_debt, equity),
            "Revenue_Growth": safe_float(info.get("revenueGrowth")),
            "ROE": safe_float(info.get("returnOnEquity")) or _div(net_income, equity),
            "ROA": safe_float(info.get("returnOnAssets")) or _div(net_income, total_assets),
            "Gross_Margin": safe_float(info.get("grossMargins")),
            "EBITDA": safe_float(info.get("ebitda")),
            "Market_Cap": market_cap,
            "Dividend_Yield": dividend_yield,
            "Profit_Margin": safe_float(info.get("profitMargins")) or _div(net_income, total_revenue),
            "EPS_Growth": safe_float(info.get("earningsGrowth")) or safe_float(info.get("earningsQuarterlyGrowth")),
            "Price_to_Book": safe_float(info.get("priceToBook")) or _div(market_cap, equity),
            "Current_Price": current_price,
        }
        if all(v is None for k, v in metrics.items() if k != "Ticker"):
            return None
        return metrics
    except Exception as e:
        logger.warning("fetch failed for %s: %s", ticker, e)
        return None


def fetch_all(tickers: List[str]) -> List[Dict[str, Any]]:
    results: List[Optional[Dict[str, Any]]] = [None] * len(tickers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(get_financial_data, t): i for i, t in enumerate(tickers)}
        for fut in concurrent.futures.as_completed(futures):
            results[futures[fut]] = fut.result()
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Scoring (ported from the app)
# ---------------------------------------------------------------------------

def sanitize_financial_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["ROE", "ROA", "Profit_Margin", "Gross_Margin"]:
        if col in df.columns:
            df[col] = df[col].where((df[col] >= -2) & (df[col] <= 2), np.nan)
    for col in ["Revenue_Growth", "EPS_Growth"]:
        if col in df.columns:
            df[col] = df[col].where((df[col] >= -1) & (df[col] <= 5), np.nan)
    for col in ["Debt_to_Equity", "Dividend_Yield"]:
        if col in df.columns:
            df[col] = df[col].where(df[col] >= 0, np.nan)
    for col in ["PE_Ratio", "Price_to_Book"]:
        if col in df.columns:
            df[col] = df[col].where((df[col] > 0) & (df[col] < 1000), np.nan)
    for col in ["Market_Cap", "EBITDA"]:
        if col in df.columns:
            df[col] = df[col].where(df[col] > 0, np.nan)
    if "Current_Price" in df.columns:
        df["Current_Price"] = df["Current_Price"].where(df["Current_Price"] > 0, np.nan)
    return df


def normalize(series: pd.Series, reverse: bool = False) -> pd.Series:
    valid = series.dropna()
    if len(valid) == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)
    if len(valid.unique()) <= 1:
        return pd.Series(5.0, index=series.index, dtype=float)
    q_low, q_high = valid.quantile(0.10), valid.quantile(0.90)
    if q_high <= q_low:
        return pd.Series(5.0, index=series.index, dtype=float)
    clipped = series.clip(q_low, q_high)
    normalized = ((clipped - q_low) / (q_high - q_low)).clip(0, 1)
    return 10 * (1 - normalized) if reverse else 10 * normalized


def calculate_scores(df: pd.DataFrame, growth_w: float, value_w: float, risk_w: float) -> pd.DataFrame:
    scored = df.copy()

    scored["Revenue_Growth_Score"] = normalize(df["Revenue_Growth"])
    scored["ROE_Score"] = normalize(df["ROE"])
    scored["ROA_Score"] = normalize(df["ROA"])
    growth_cols = ["Revenue_Growth_Score", "ROE_Score", "ROA_Score"]
    scored["Growth_Score"] = scored[growth_cols].mean(axis=1).where(
        scored[growth_cols].notna().sum(axis=1) >= 2
    )

    scored["PE_Ratio_Score"] = normalize(df["PE_Ratio"], reverse=True)
    scored["Price_to_Book_Score"] = normalize(df["Price_to_Book"], reverse=True)
    scored["Dividend_Yield_Score"] = normalize(df["Dividend_Yield"])
    value_cols = ["PE_Ratio_Score", "Price_to_Book_Score", "Dividend_Yield_Score"]
    scored["Value_Score"] = scored[value_cols].mean(axis=1).where(
        scored[value_cols].notna().sum(axis=1) >= 2
    )

    scored["Debt_to_Equity_No_Risk_Score"] = normalize(df["Debt_to_Equity"], reverse=True)
    scored["Profit_Margin_No_Risk_Score"] = normalize(df["Profit_Margin"])
    scored["Market_Cap_No_Risk_Score"] = normalize(df["Market_Cap"])
    risk_cols = ["Debt_to_Equity_No_Risk_Score", "Profit_Margin_No_Risk_Score", "Market_Cap_No_Risk_Score"]
    scored["No_Risk_Score"] = scored[risk_cols].mean(axis=1).where(
        scored[risk_cols].notna().sum(axis=1) >= 2
    )

    total = growth_w + value_w + risk_w
    if total == 0:
        growth_w = value_w = risk_w = 1 / 3
    else:
        growth_w, value_w, risk_w = growth_w / total, value_w / total, risk_w / total

    comp_weights = pd.Series({"Growth_Score": growth_w, "Value_Score": value_w, "No_Risk_Score": risk_w})
    comp = scored[list(comp_weights.index)]
    avail = comp.notna().mul(comp_weights, axis=1).sum(axis=1)
    scored["Total_Score"] = (
        comp.fillna(0).mul(comp_weights, axis=1).sum(axis=1) / avail.replace(0, np.nan)
    )
    return scored


# ---------------------------------------------------------------------------
# Ticker sources
# ---------------------------------------------------------------------------

def clean_symbol(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]", "", str(raw).strip()).upper()


STORE_DIR = DATA_DIR / "fundamentals"
STORE_CSV = STORE_DIR / "store.csv"


def symbols_from_csv(path: Path, limit: Optional[int] = None) -> List[str]:
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path, dtype=str)
        if limit:
            df = df.head(limit)
        col = next((c for c in ("Symbol", "Ticker") if c in df.columns), df.columns[0])
        return [clean_symbol(s) for s in df[col].dropna() if clean_symbol(s)]
    except Exception as e:
        logger.warning("could not read %s: %s", path, e)
        return []


def daily_tickers() -> List[str]:
    """Today's hot set: top movers + fresh 52W names."""
    out = []
    for name, n in (("top_gainers.csv", 30), ("top_losers.csv", 15),
                    ("new_tickers_52w.csv", 25)):
        out += symbols_from_csv(LATEST_DIR / name, limit=n)
    return out


def group_tickers(kind: str, name: str) -> List[str]:
    """Resolve a subsector or sector name to its config/tickers.py members."""
    if kind == "subsector":
        members = getattr(tickers_mod, name, None)
        if members is None:
            logger.error("unknown subsector %r — see config/tickers.py", name)
            return []
        raw = members
    else:
        subs = tickers_mod.SECTOR_MAPPING.get(name)
        if subs is None:
            logger.error("unknown sector %r — options: %s",
                         name, ", ".join(tickers_mod.SECTOR_MAPPING))
            return []
        raw = [t for sub in subs for t in getattr(tickers_mod, sub, [])]
    return [clean_symbol(t) for t in raw if clean_symbol(t)]


# ---------------------------------------------------------------------------
# Fundamentals store + subsector rollup
# ---------------------------------------------------------------------------

ROLLUP_METRICS = ["PE_Ratio", "ROE", "Revenue_Growth", "Profit_Margin",
                  "Debt_to_Equity", "Market_Cap"]


def upsert_store(df: pd.DataFrame) -> int:
    """Merge scored rows into the persistent per-ticker store."""
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["fetched_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
    if STORE_CSV.exists():
        try:
            old = pd.read_csv(STORE_CSV, dtype={"Ticker": str})
            df = pd.concat([old, df], ignore_index=True)
        except Exception as e:
            logger.warning("could not read store, overwriting: %s", e)
    df = df.drop_duplicates("Ticker", keep="last").sort_values("Ticker")
    df.to_csv(STORE_CSV, index=False)
    return len(df)


def _rollup_rows(store: pd.DataFrame, level: str, col: str) -> list:
    rows = []
    for name, g in store.groupby(col):
        if name == "unclassified" or g.empty:
            continue
        best = g.loc[g["Total_Score"].idxmax()]
        worst = g.loc[g["Total_Score"].idxmin()]
        rows.append({
            "level": level, "name": name, "n_scored": len(g),
            "pe_med": round(g["PE_Ratio"].median(), 1),
            "roe_med": round(g["ROE"].median(), 3),
            "rev_growth_med": round(g["Revenue_Growth"].median(), 3),
            "margin_med": round(g["Profit_Margin"].median(), 3),
            "debt_med": round(g["Debt_to_Equity"].median(), 2),
            "score_mean": round(g["Total_Score"].mean(), 2),
            "pct_strong": round((g["Total_Score"] >= 7).mean() * 100),
            "best": best["Ticker"], "worst": worst["Ticker"],
        })
    return rows


def write_subsector_rollup() -> None:
    """Aggregate the store into per-subsector/sector fundamentals tables."""
    if not STORE_CSV.exists():
        return
    store = pd.read_csv(STORE_CSV, dtype={"Ticker": str})
    if store.empty:
        return
    sub_of, sec_of = sector_maps()
    store["Subsector"] = store["Ticker"].map(sub_of).fillna("unclassified")
    store["Sector"] = store["Ticker"].map(sec_of).fillna("unclassified")

    rows = _rollup_rows(store, "sector", "Sector") + \
        _rollup_rows(store, "subsector", "Subsector")
    rollup = pd.DataFrame(rows).sort_values(
        ["level", "score_mean"], ascending=[True, False])

    save_csv(rollup, "subsector_fundamentals")

    lines = [
        "# Subsector Fundamentals",
        "",
        f"*{len(store)} tickers scored (latest per ticker) · medians · "
        "score_mean = avg Total Score 0-10 · pct_strong = % scoring ≥7*",
        "",
    ]
    for level in ("sector", "subsector"):
        d = rollup[rollup["level"] == level].sort_values("score_mean",
                                                      ascending=False)
        lines += [
            f"## {level.title()} fundamentals",
            "",
            "| Name | N | P/E | ROE | RevGr | Margin | D/E | Score | "
            "%≥7 | Best | Worst |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in d.iterrows():
            lines.append(
                f"| {r['name']} | {int(r['n_scored'])} | {r['pe_med']} "
                f"| {r['roe_med']} | {r['rev_growth_med']} | {r['margin_med']} "
                f"| {r['debt_med']} | {r['score_mean']} | {r['pct_strong']}% "
                f"| {r['best']} | {r['worst']} |")
        lines.append("")
    save_text("\n".join(lines), "subsector_fundamentals")


def candidate_tickers() -> List[str]:
    seen, out = set(), []
    for name in ("new_tickers_52w.csv", "top_gainers.csv"):
        for sym in symbols_from_csv(LATEST_DIR / name):
            if sym not in seen:
                seen.add(sym)
                out.append(sym)
    return out


def universe_tickers() -> List[str]:
    seen, out = set(), []
    for value in vars(tickers_mod).values():
        if isinstance(value, list):
            for raw in value:
                sym = clean_symbol(raw)
                if sym and sym not in seen:
                    seen.add(sym)
                    out.append(sym)
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no data_"
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for _, row in df.iterrows()]
    return "\n".join([header, sep] + rows)


def build_report(scored: pd.DataFrame, top_n: int, weights: tuple) -> str:
    cols = ["Ticker", "Current_Price", "Total_Score", "Growth_Score", "Value_Score", "No_Risk_Score",
            "PE_Ratio", "Price_to_Book", "ROE", "Revenue_Growth", "Debt_to_Equity", "Market_Cap"]
    cols = [c for c in cols if c in scored.columns]
    top = scored.head(top_n)[cols].copy()
    for col in ("ROE", "Revenue_Growth"):
        if col in top.columns:
            top[col] = top[col].apply(lambda x: f"{x * 100:.1f}%" if pd.notnull(x) else "N/A")
    for col in ("PE_Ratio", "Price_to_Book", "Debt_to_Equity"):
        if col in top.columns:
            top[col] = top[col].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")
    for col in ("Current_Price",):
        if col in top.columns:
            top[col] = top[col].apply(lambda x: f"${x:,.2f}" if pd.notnull(x) else "N/A")
    if "Market_Cap" in top.columns:
        top["Market_Cap"] = top["Market_Cap"].apply(
            lambda x: f"${x / 1e9:,.1f}B" if pd.notnull(x) else "N/A"
        )
    for col in ("Total_Score", "Growth_Score", "Value_Score", "No_Risk_Score"):
        if col in top.columns:
            top[col] = top[col].round(2)

    return (
        "# Fundamental Analysis — Growth / Value / Stability\n\n"
        f"Generated: {pd.Timestamp.now()} | tickers scored: {len(scored)} | "
        f"weights growth={weights[0]:.2f} value={weights[1]:.2f} risk={weights[2]:.2f}\n\n"
        "Scores are winsorized 0–10 per component (higher = better).\n\n"
        + to_markdown_table(top)
        + "\n\n_Full data: `fundamentals.csv` in this folder._\n"
    )


SCORE_COLS = [
    "Revenue_Growth", "ROE", "ROA",
    "PE_Ratio", "Price_to_Book", "Dividend_Yield",
    "Debt_to_Equity", "Profit_Margin", "Market_Cap",
]


def metrics_frame(tickers: List[str]) -> pd.DataFrame:
    """Raw fundamentals metrics only — fetch + sanitize, NO scoring,
    NO store writes. Columns: PE_Ratio, Debt_to_Equity, Revenue_Growth,
    ROE, ROA, Gross_Margin, EBITDA, Market_Cap, Dividend_Yield,
    Profit_Margin, EPS_Growth, Price_to_Book, Current_Price."""
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        return pd.DataFrame()
    rows = fetch_all(tickers)
    if not rows:
        return pd.DataFrame()
    return sanitize_financial_data(pd.DataFrame(rows))


def score_tickers(tickers: List[str], growth_w: float = 0.4,
                  value_w: float = 0.4, risk_w: float = 0.2) -> pd.DataFrame:
    """Fetch, sanitize and score a ticker list. Returns the scored
    DataFrame (sorted by Total_Score desc); empty on failure."""
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        return pd.DataFrame()
    logger.info("scoring %d tickers", len(tickers))
    rows = fetch_all(tickers)
    logger.info("fetched fundamentals for %d/%d tickers", len(rows), len(tickers))
    if not rows:
        logger.error("no data returned — Yahoo may be rate-limiting; retry later")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = sanitize_financial_data(df)

    present = [c for c in SCORE_COLS if c in df.columns]
    complete = df[present].notna().all(axis=1)
    dropped = df.loc[~complete, "Ticker"].tolist()
    if dropped:
        logger.info("dropping %d tickers with missing metrics: %s", len(dropped), ", ".join(dropped[:10]))
        df = df.loc[complete].reset_index(drop=True)
    if df.empty:
        logger.error("no tickers left after filtering incomplete data")
        return df

    df = calculate_scores(df, growth_w, value_w, risk_w)
    df = df.dropna(subset=["Total_Score"]).sort_values("Total_Score", ascending=False).reset_index(drop=True)
    df = add_sector_columns(df, "Ticker")
    if df.empty:
        logger.error("no tickers left after scoring")
    return df


# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Fundamental analysis scoring (local, yfinance)")
    parser.add_argument("--tickers", help="comma-separated tickers (overrides sources)")
    parser.add_argument("--daily", action="store_true",
                        help="today's hot set: top movers + 52W names")
    parser.add_argument("--subsector", metavar="NAME",
                        help="score one config/tickers.py subsector (e.g. gold_miners)")
    parser.add_argument("--sector", metavar="NAME",
                        help="score one broad sector (all its subsectors)")
    parser.add_argument("--all", action="store_true", help="score the full config/tickers.py universe")
    parser.add_argument("--top", type=int, default=20, help="rows in the markdown report (default 20)")
    parser.add_argument("--growth", type=float, default=0.4)
    parser.add_argument("--value", type=float, default=0.4)
    parser.add_argument("--risk", type=float, default=0.2)
    args = parser.parse_args()

    if args.tickers:
        tickers = [clean_symbol(t) for t in args.tickers.split(",") if clean_symbol(t)]
        source = "--tickers"
    elif args.daily:
        tickers = daily_tickers()
        source = "--daily (movers + 52W)"
    elif args.subsector:
        tickers = group_tickers("subsector", args.subsector)
        source = f"--subsector {args.subsector}"
    elif args.sector:
        tickers = group_tickers("sector", args.sector)
        source = f"--sector {args.sector}"
    elif args.all:
        tickers = universe_tickers()
        source = "config/tickers.py (all)"
    else:
        tickers = candidate_tickers()
        source = "latest/ candidates (new_tickers_52w + top_gainers)"

    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        logger.error("no tickers resolved — run the daily pipeline first or pass --tickers/--all")
        return 1

    df = score_tickers(tickers, args.growth, args.value, args.risk)
    if df.empty:
        return 1

    n_store = upsert_store(df)
    write_subsector_rollup()
    logger.info("store now holds %d tickers; subsector rollup refreshed", n_store)

    csv_path = save_csv(df, "fundamentals")
    report = build_report(df, args.top, (args.growth, args.value, args.risk))
    md_path = save_text(report, "fundamentals")

    logger.info("saved %s (%d rows) and %s", csv_path, len(df), md_path)
    print("\nTop 10:\n")
    print(df.head(10)[["Ticker", "Total_Score", "Growth_Score", "Value_Score", "No_Risk_Score"]].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
