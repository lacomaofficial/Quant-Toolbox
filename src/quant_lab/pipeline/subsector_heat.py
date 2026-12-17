"""09 — Subsector & sector performance heat -> outputs/latest/.

Downloads ~6mo of daily prices for every ticker in config/tickers.py in one
batched yfinance call, computes 1W/1M/3M returns per ticker, then aggregates
to the 36 subsectors and 7 broad sectors (median return, % positive,
best/worst name).

Writes:
  outputs/latest/subsector_heat.csv
  outputs/latest/subsector_heat.md     (two sorted markdown tables)

This is the encapsulated version of the ad-hoc subsector analysis — same
numbers every run, no improvised agent code.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from quant_lab.common import LATEST_DIR, save_csv, save_text
from quant_lab.config import tickers as T

PERIOD = "6mo"
# Trading-day lookbacks for return windows
W1, M1, M3 = 5, 21, 63


def collect_universe() -> dict[str, list[str]]:
    """subsector_name -> tickers, from every list var in config/tickers.py."""
    groups = {}
    for name in dir(T):
        if name.startswith("_") or name.isupper():
            continue
        val = getattr(T, name)
        if isinstance(val, list) and val and all(isinstance(t, str) for t in val):
            groups[name] = [t.upper() for t in val]
    return groups


def fetch_closes(tickers: list[str], period: str = PERIOD) -> pd.DataFrame:
    """Batched download -> DataFrame of closing prices (dates x tickers)."""
    data = yf.download(
        tickers, period=period, interval="1d", auto_adjust=True,
        group_by="ticker", threads=True, progress=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        closes = data.xs("Close", axis=1, level=1)
    else:
        closes = data[["Close"]].rename(columns={"Close": tickers[0]}) \
            if len(tickers) == 1 else data
    return closes.sort_index()


def ticker_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker 1W/1M/3M % returns from the close panel."""
    rows = []
    for t in closes.columns:
        s = closes[t].dropna()
        if len(s) < M3 + 5:
            continue
        def ret(n):
            if len(s) <= n:
                return np.nan
            return (s.iloc[-1] / s.iloc[-1 - n] - 1) * 100
        rows.append({"Ticker": t, "ret_1w": ret(W1), "ret_1m": ret(M1),
                     "ret_3m": ret(M3)})
    return pd.DataFrame(rows).set_index("Ticker")


def aggregate(df: pd.DataFrame, members: list[str], name: str,
              sector: str | None) -> dict:
    sub = df.reindex([t for t in members if t in df.index])
    if sub.empty:
        return None
    m1 = sub["ret_1m"]
    row = {
        "name": name,
        "sector": sector or "",
        "n_tickers": len(sub),
        "ret_1w_med": round(sub["ret_1w"].median(), 2),
        "ret_1m_med": round(m1.median(), 2),
        "ret_3m_med": round(sub["ret_3m"].median(), 2),
        "pct_pos_1m": round((m1 > 0).mean() * 100, 0),
        "best_1m": m1.idxmax(),
        "best_1m_ret": round(m1.max(), 2),
        "worst_1m": m1.idxmin(),
        "worst_1m_ret": round(m1.min(), 2),
    }
    return row


def heat_table(df: pd.DataFrame, level: str) -> str:
    d = df[df["level"] == level].sort_values("ret_1m_med", ascending=False)
    lines = [
        f"## {level.title()} heat — median returns",
        "",
        "| Name | Sector | N | 1W | 1M | 3M | %pos 1M | Best | Worst |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in d.iterrows():
        lines.append(
            f"| {r['name']} | {r['sector'] or '—'} | {int(r['n_tickers'])} "
            f"| {r['ret_1w_med']:+.1f}% | {r['ret_1m_med']:+.1f}% "
            f"| {r['ret_3m_med']:+.1f}% | {r['pct_pos_1m']:.0f}% "
            f"| {r['best_1m']} ({r['best_1m_ret']:+.1f}%) "
            f"| {r['worst_1m']} ({r['worst_1m_ret']:+.1f}%) |")
    lines.append("")
    return "\n".join(lines)


def compute_heat(period: str = PERIOD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch prices and compute the heat table. Returns (heat_df, closes)."""
    groups = collect_universe()
    all_tickers = sorted({t for ts in groups.values() for t in ts})
    print(f"Universe: {len(groups)} subsectors, {len(all_tickers)} unique tickers")

    closes = fetch_closes(all_tickers, period=period)
    fetched = len(closes.columns)
    print(f"Downloaded {fetched}/{len(all_tickers)} tickers "
          f"({len(closes)} trading days)")

    rets = ticker_returns(closes)
    print(f"Computed returns for {len(rets)} tickers")

    rows = []
    for sub_name, members in groups.items():
        sector = next((s for s, subs in T.SECTOR_MAPPING.items()
                       if sub_name in subs), None)
        row = aggregate(rets, members, sub_name, sector)
        if row:
            rows.append({**row, "level": "subsector"})

    for sector, subs in T.SECTOR_MAPPING.items():
        members = [t for s in subs for t in groups.get(s, [])]
        row = aggregate(rets, members, sector, sector)
        if row:
            rows.append({**row, "level": "sector"})

    heat = pd.DataFrame(rows)
    heat = heat[["level", "name", "sector", "n_tickers", "ret_1w_med",
                 "ret_1m_med", "ret_3m_med", "pct_pos_1m",
                 "best_1m", "best_1m_ret", "worst_1m", "worst_1m_ret"]]
    heat.attrs["fetched"] = fetched
    heat.attrs["total"] = len(all_tickers)
    heat.attrs["all_tickers"] = all_tickers
    heat.attrs["rets"] = rets
    return heat, closes


def main() -> int:
    ap = argparse.ArgumentParser(description="Subsector/sector performance heat")
    ap.add_argument("--period", default=PERIOD)
    ap.add_argument("--out", type=Path, default=LATEST_DIR)
    args = ap.parse_args()

    heat, closes = compute_heat(period=args.period)
    rets = heat.attrs["rets"]
    fetched, total = heat.attrs["fetched"], heat.attrs["total"]
    all_tickers = heat.attrs["all_tickers"]

    save_csv(heat, "subsector_heat", out_dir=args.out)

    md = [
        "# Subsector & Sector Heat",
        "",
        f"*{len(rets)} tickers with ≥{M3 + 5}d history · median returns · "
        f"{fetched}/{len(all_tickers)} fetched*",
        "",
        heat_table(heat, "sector"),
        heat_table(heat, "subsector"),
    ]
    path = save_text("\n".join(md), "subsector_heat", out_dir=args.out)
    print(f"Saved subsector_heat.csv + .md -> {path.parent}")
    if fetched < len(all_tickers):
        missing = sorted(set(all_tickers) - set(closes.columns))
        print(f"  missing tickers ({len(missing)}): {', '.join(missing[:15])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
