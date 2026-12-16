"""Build one condensed, pre-joined digest from local pipeline artifacts.

The builder is deterministic and network-free.  It measures and joins data;
it does not issue investment opinions.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path

import pandas as pd

from yc_quant.config import ticker_maps
from yc_quant.news.selection import RATIO_VALENCE, select_headlines

THEMES = [
    ("gold/silver miners", r"gold|silver|precious|bullion|miner"),
    ("copper/base metals", r"copper|mining|metals"),
    ("uranium/nuclear", r"uranium|nuclear|oklo|nexgen|x-energy|nukewaste|\bsmr\b|nuscale"),
    ("oil & gas", r"\boil\b|petroleum|drilling|refin|crude|opec|shale|offshore"),
    (
        "alt-energy",
            r"geothermal|renewable|solar|\bwind\b|fuel cell|alternative energy"
            r"|clean energy|\bbloom\b|\bfervo\b",
    ),
    ("semis/chips", r"semiconductor|chip|silicon|memory|ssd|flash"),
    ("AI/datacenter", r"artificial intelligence|\bAI\b|data ?center|nvidia|supermicro"),
    ("biotech/pharma", r"therapeutics|biotech|pharma|biosciences|medicines|oncology"),
    ("crypto", r"crypto|bitcoin|blockchain|coinbase"),
    ("defense/aerospace", r"defense|aerospace|military|missile|space"),
    ("banks/fintech", r"bank|financial|fintech|payments|insurance"),
    ("retail/consumer", r"retail|restaurant|apparel|consumer"),
    ("software/cloud", r"software|cloud|saas|cyber|security|internet"),
]

SYMBOL_THEME_HINTS = {
    "DVN": "oil & gas",
    "FANG": "oil & gas",
    "HAL": "oil & gas",
    "BKR": "oil & gas",
    "OXY": "oil & gas",
    "COP": "oil & gas",
    "EOG": "oil & gas",
    "SLB": "oil & gas",
    "HES": "oil & gas",
    "XE": "uranium/nuclear",
    "SMR": "uranium/nuclear",
    "OKLO": "uranium/nuclear",
    "BE": "alt-energy",
    "FRVO": "alt-energy",
    "ENLT": "alt-energy",
    "SEI": "alt-energy",
    "NEE": "alt-energy",
    "CEG": "alt-energy",
}


def parse_percent(value: object) -> float:
    """Parse a percentage string or number into a float."""
    if value is None or pd.isna(value):
        return float("nan")
    try:
        return float(str(value).replace("%", "").replace(",", ""))
    except (TypeError, ValueError):
        return float("nan")


def iter_markdown_tables(text: str) -> Iterator[tuple[list[str], list[list[str]]]]:
    """Yield header and row cells from every Markdown table in text."""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if not lines[index].strip().startswith("|"):
            index += 1
            continue
        header = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        index += 1
        rows: list[list[str]] = []
        while index < len(lines) and lines[index].strip().startswith("|"):
            cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
            if not all(set(cell) <= {"-", ":", " "} for cell in cells):
                rows.append(cells)
            index += 1
        yield header, rows


def parse_macro(text: str) -> dict[str, object]:
    """Extract regime vitals, commodities, currencies, and chaos ratios."""
    result: dict[str, object] = {
        "regime": {},
        "commodities": {},
        "currencies": {},
        "chaos": [],
    }
    regime: dict[str, str] = {}
    commodities: dict[str, dict[str, float | str]] = {}
    currencies: dict[str, dict[str, float | str]] = {}
    chaos: list[dict[str, object]] = []
    for header, rows in iter_markdown_tables(text):
        normalized = [column.lower() for column in header]
        if "metric" in normalized and "value" in normalized:
            for row in rows:
                if len(row) >= 2:
                    regime[row[0]] = row[1]
        elif "commodity" in normalized and "price" in normalized:
            for row in rows:
                if len(row) >= 4:
                    commodities[row[0]] = {
                        "price": row[1],
                        "w": parse_percent(row[2]),
                        "m": parse_percent(row[3]),
                    }
        elif "pair" in normalized and "price" in normalized:
            for row in rows:
                if len(row) >= 4:
                    currencies[row[0]] = {
                        "price": row[1],
                        "w": parse_percent(row[2]),
                        "m": parse_percent(row[3]),
                    }
        elif "ratio" in normalized and "current" in normalized:
            for row in rows:
                if len(row) >= 5:
                    chaos.append(
                        {
                            "name": row[0],
                            "cur": row[1],
                            "w": parse_percent(row[2]),
                            "m": parse_percent(row[3]),
                            "q": parse_percent(row[4]) if len(row) > 4 else float("nan"),
                        }
                    )
    result["regime"] = regime
    result["commodities"] = commodities
    result["currencies"] = currencies
    result["chaos"] = chaos
    return result


def _change_column(frame: pd.DataFrame) -> str | None:
    if "Change %" in frame.columns:
        return "Change %"
    if "Change%" in frame.columns:
        return "Change%"
    return next(
        (
            column
            for column in frame.columns
            if "change" in str(column).lower() and "%" in str(column)
        ),
        None,
    )


def movers_block(
    frame: pd.DataFrame,
    top_n: int,
    sign: int,
    subsector_map: Mapping[str, str],
) -> list[str]:
    """Group movers by subsector and surface themes outside the universe."""
    if frame.empty:
        return ["_(no data)_"]
    data = frame.copy()
    change_column = _change_column(data)
    if change_column is None:
        return ["_(no change column)_"]
    data["_pct"] = data[change_column].map(parse_percent)
    data = data.dropna(subset=["_pct"]).sort_values(
        "_pct", ascending=(sign < 0)
    )
    if data.empty:
        return ["_(no data)_"]
    symbol_column = "Symbol" if "Symbol" in data.columns else data.columns[0]
    if "Subsector" not in data.columns:
        data["Subsector"] = (
            data[symbol_column]
            .astype(str)
            .str.upper()
            .str.strip()
            .map(subsector_map)
            .fillna("unclassified")
        )

    groups: dict[str, list[str]] = {}
    for subsector, group in data.groupby("Subsector"):
        members = [
            f"{row[symbol_column]} {row['_pct']:+.1f}%"
            for _, row in group.iterrows()
        ]
        groups[str(subsector)] = members
    counts = data["Subsector"].value_counts().to_dict()
    ordered_subsectors = sorted(groups, key=lambda name: -int(counts.get(name, 0)))

    lines: list[str] = []
    shown = 0
    overflow: list[str] = []
    for subsector in ordered_subsectors:
        if subsector == "unclassified":
            continue
        if shown >= top_n:
            overflow.append(f"{subsector} ({counts[subsector]})")
            continue
        lines.append(
            f"- **{subsector}** ({counts[subsector]}): "
            f"{', '.join(groups[subsector][:4])}"
        )
        shown += 1
    if overflow:
        lines.append(
            f"- _other classified ({len(overflow)} subsectors): "
            f"{', '.join(overflow)}_"
        )

    unclassified = data[data["Subsector"] == "unclassified"]
    if not unclassified.empty:
        name_column = "Name" if "Name" in unclassified.columns else symbol_column
        themed: dict[str, list[str]] = {}
        remainder: list[str] = []
        for _, row in unclassified.iterrows():
            symbol = str(row[symbol_column]).upper()
            searchable = f"{row.get(name_column, '')} {symbol}".lower()
            theme = SYMBOL_THEME_HINTS.get(symbol) or next(
                (name for name, pattern in THEMES if re.search(pattern, searchable)),
                None,
            )
            member = f"{row[symbol_column]} {row['_pct']:+.1f}%"
            if theme:
                themed.setdefault(theme, []).append(member)
            else:
                remainder.append(member)
        selected_themes = sorted(themed.items(), key=lambda item: -len(item[1]))[:5]
        for theme, members in selected_themes:
            lines.append(
                f"- _theme: {theme} ({len(members)}): {', '.join(members[:5])}_"
            )
        selected_members = {
            member for _, members in selected_themes for member in members
        }
        leftover = [
            member
            for _, members in sorted(themed.items(), key=lambda item: -len(item[1]))[5:]
            for member in members
            if member not in selected_members
        ] + remainder
        if leftover:
            lines.append(f"- _other unclassified ({len(leftover)}): {', '.join(leftover[:6])}_")
    return lines


def _read_csv(directory: Path, name: str) -> pd.DataFrame:
    path = directory / name
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _read_text(directory: Path, name: str) -> str:
    path = directory / name
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def build_digest(
    input_dir: Path,
    subsector_map: Mapping[str, str] | None = None,
) -> str:
    """Build the analyst-facing digest from files in ``input_dir``."""
    directory = Path(input_dir)
    lookup = dict(subsector_map) if subsector_map is not None else ticker_maps()[0]
    output = [
        "# Daily Digest",
        "*Condensed state of latest/ — read this first; raw files for drill-down.*\n",
    ]

    # 1. Regime
    macro = parse_macro(_read_text(directory, "macro_briefing.md"))
    output.append("## 1. Regime (macro vitals)\n")
    regime = macro["regime"]
    if regime:
        keep = ["VIX", "S&P 500", "13W T-Bill (^IRX)", "Long Bond (TLT)", "DXY Proxy (UUP)"]
        for expected in keep:
            for actual, value in regime.items():
                if actual.lower().startswith(expected.split(" ")[0].lower()) or actual == expected:
                    output.append(f"- {actual}: {value}")
                    break
    commodities = macro["commodities"]
    for name, commodity in commodities.items():
        line = f"- {name}: {commodity['price']}"
        if commodity["w"] == commodity["w"]:
            line += f" (w/w {commodity['w']:+.1f}%, m/m {commodity['m']:+.1f}%)"
        output.append(line)
    currencies = macro["currencies"]
    if currencies:
        output.append("\nCurrencies (w/w, m/m):")
        for name, currency in currencies.items():
            if currency["w"] == currency["w"]:
                output.append(
                    f"- {name}: {currency['price']} ({currency['w']:+.1f}%, {currency['m']:+.1f}%)"
                )
            else:
                output.append(f"- {name}: {currency['price']}")
    if "Oil WTI" in commodities and "Oil Brent" in commodities:
        try:
            wti = float(str(commodities["Oil WTI"]["price"]).replace("$", "").replace(",", ""))
            brent = float(str(commodities["Oil Brent"]["price"]).replace("$", "").replace(",", ""))
            output.append(f"- Brent-WTI spread: ${brent - wti:.2f} (war/geopolitical premium)")
        except (TypeError, ValueError):
            pass
    chaos = [item for item in macro["chaos"] if item["w"] == item["w"]]
    chaos.sort(key=lambda item: -abs(float(item["w"])))
    if chaos:
        output.append("\nChaos ratios — biggest weekly moves (UP = that behavior rising):\n")
        for item in chaos[:5]:
            up, down = RATIO_VALENCE.get(
                str(item["name"]), ("behavior rising", "behavior falling")
            )
            meaning = up if float(item["w"]) > 0 else down
            quarterly = (
                f", q/q {float(item['q']):+.1f}%" if item["q"] == item["q"] else ""
            )
            output.append(
                f"- {item['name']}: w/w {float(item['w']):+.1f}%, "
                f"m/m {float(item['m']):+.1f}%{quarterly} → {meaning}"
            )
    liquidity_text = _read_text(directory, "liquidity.md")
    if liquidity_text:
        regime_match = re.search(r"\*\*([^*]+)\*\* — composite", liquidity_text)
        if regime_match:
            output.append(f"\nLiquidity cycle: **{regime_match.group(1).strip()}**")
        for key in ("Gold/Silver ratio", "HYG/LQD ratio", "Defensives vs cyclicals"):
            for line in liquidity_text.splitlines():
                if key in line and line.strip().startswith("|"):
                    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                    if cells:
                        output.append(f"- {cells[-1]}")
                    break
        output.append("_(detail: liquidity.md)_")
    output.append("")

    # 2. Rotation map
    heat = _read_csv(directory, "subsector_heat.csv")
    output.append("## 2. Rotation map (subsector heat)\n")
    if not heat.empty:
        sectors = heat[heat["level"] == "sector"].sort_values("ret_1m_med", ascending=False)
        subsectors = heat[heat["level"] == "subsector"].sort_values(
            "ret_1m_med", ascending=False
        )
        output.append("Sectors (1W / 1M / 3M medians, %pos):")
        for _, row in sectors.iterrows():
            output.append(
                f"- {row['name']}: {row['ret_1w_med']:+.1f}% / "
                f"{row['ret_1m_med']:+.1f}% / {row['ret_3m_med']:+.1f}% | "
                f"{row['pct_pos_1m']:.0f}% pos"
            )
        output.append("\nSubsectors — leaders by 1M:")
        for _, row in subsectors.head(6).iterrows():
            reversal = (
                " ⚠️1W-vs-1M reversal"
                if (row["ret_1w_med"] > 0) != (row["ret_1m_med"] > 0)
                and abs(row["ret_1m_med"]) > 3
                else ""
            )
            output.append(
                f"- {row['name']} ({row['sector']}): 1W {row['ret_1w_med']:+.1f}% / "
                f"1M {row['ret_1m_med']:+.1f}% / 3M {row['ret_3m_med']:+.1f}%{reversal}"
            )
        output.append("\nSubsectors — laggards by 1M:")
        for _, row in subsectors.tail(6).iloc[::-1].iterrows():
            output.append(
                f"- {row['name']} ({row['sector']}): 1W {row['ret_1w_med']:+.1f}% / "
                f"1M {row['ret_1m_med']:+.1f}% / 3M {row['ret_3m_med']:+.1f}%"
            )
        weekly_leaders = subsectors.sort_values("ret_1w_med", ascending=False).head(4)
        output.append("\nSubsectors — leaders by 1W (fresh this week):")
        for _, row in weekly_leaders.iterrows():
            output.append(
                f"- {row['name']} ({row['sector']}): 1W {row['ret_1w_med']:+.1f}% / "
                f"1M {row['ret_1m_med']:+.1f}%"
            )
    output.append("")

    # 3. Movers
    gainers = _read_csv(directory, "top_gainers.csv")
    losers = _read_csv(directory, "top_losers.csv")
    output.append("## 3. Today's movers (grouped by subsector)\n")
    output.append("_(theme tags are keyword heuristics — spot-check before citing)_\n")
    output.append("**Top gainers:**")
    output.extend(movers_block(gainers, 8, 1, lookup))
    output.append("\n**Top losers:**")
    output.extend(movers_block(losers, 6, -1, lookup))
    output.append("")

    # 4. News
    output.append("## 4. News — top headlines\n")
    output.extend(select_headlines(_read_text(directory, "news.md")) or ["_(no news.md)_"])
    output.append("")

    # 5. Fundamentals flags
    sector_fundamentals = _read_csv(directory, "subsector_fundamentals.csv")
    fundamentals = _read_csv(directory, "fundamentals.csv")
    output.append("## 5. Fundamentals flags\n")
    if not sector_fundamentals.empty and not heat.empty:
        merged = sector_fundamentals[sector_fundamentals["level"] == "subsector"].merge(
            heat[heat["level"] == "subsector"][["name", "ret_1m_med"]],
            on="name",
            how="inner",
        )
        flags: list[str] = []
        for _, row in merged.iterrows():
            return_1m, score = row["ret_1m_med"], row["score_mean"]
            if return_1m > 3 and score < 4.5:
                flags.append(
                    f"- {row['name']}: price +{return_1m:.1f}%/1M but fund score "
                    f"{score:.1f} — hollow rally?"
                )
            elif return_1m < -5 and score > 5.5:
                flags.append(
                    f"- {row['name']}: price {return_1m:.1f}%/1M but fund score "
                    f"{score:.1f} — beaten-down quality?"
                )
        if flags:
            output.append(
                "Bucket divergences (flags for ticker-level check, not bucket theses):"
            )
            output.extend(flags[:8])
        else:
            output.append("_(no strong bucket divergences)_")
        top_fundamentals = sector_fundamentals[
            sector_fundamentals["level"] == "subsector"
        ].nlargest(4, "score_mean")
        bottom_fundamentals = sector_fundamentals[
            sector_fundamentals["level"] == "subsector"
        ].nsmallest(4, "score_mean")
        output.append(
            "\nFundamental leaders: "
            + ", ".join(
                f"{row['name']} {row['score_mean']:.1f}"
                for _, row in top_fundamentals.iterrows()
            )
        )
        output.append(
            "Fundamental laggards: "
            + ", ".join(
                f"{row['name']} {row['score_mean']:.1f}"
                for _, row in bottom_fundamentals.iterrows()
            )
        )
    if not fundamentals.empty and "Total_Score" in fundamentals.columns:
        scored = fundamentals.dropna(subset=["Total_Score"]).sort_values(
            "Total_Score", ascending=False
        )

        def format_ticker(row: pd.Series) -> str:
            roe = row.get("ROE", float("nan"))
            roe_text = f"{roe * 100:.0f}%" if isinstance(roe, (int, float)) and roe == roe else "?"
            pe = row.get("PE_Ratio", float("nan"))
            pe_text = f"{pe:.0f}" if isinstance(pe, (int, float)) and pe == pe else "?"
            return (
                f"{row['Ticker']} {row['Total_Score']:.1f} "
                f"({row.get('Subsector', '?')}, P/E {pe_text}, ROE {roe_text})"
            )

        output.append("\nScored tickers — strongest:")
        for _, row in scored.head(5).iterrows():
            output.append(f"- {format_ticker(row)}")
        output.append("weakest:")
        for _, row in scored.tail(5).iloc[::-1].iterrows():
            output.append(f"- {format_ticker(row)}")
    output.append("")

    # 6. Cross-flagged names
    output.append(
        "## 6. Cross-flagged names (appear in ≥2 sources — research leads)\n"
    )
    sources: dict[str, set[str]] = {}
    if not gainers.empty:
        sources["gainers"] = set(
            gainers.get("Symbol", pd.Series(dtype=str)).astype(str).str.upper()
        )
    if not losers.empty:
        sources["losers"] = set(
            losers.get("Symbol", pd.Series(dtype=str)).astype(str).str.upper()
        )
    new_tickers = _read_csv(directory, "new_tickers_52w.csv")
    if not new_tickers.empty:
        sources["52w"] = set(new_tickers["Symbol"].astype(str).str.upper())
    if not fundamentals.empty and "Total_Score" in fundamentals.columns:
        score_extremes = fundamentals.dropna(subset=["Total_Score"]).sort_values(
            "Total_Score"
        )
        sources["fund_extremes"] = set(
            score_extremes.head(10)["Ticker"].astype(str).str.upper()
        ) | set(score_extremes.tail(10)["Ticker"].astype(str).str.upper())
    counts: Counter[str] = Counter()
    locations: dict[str, list[str]] = {}
    for source, symbols in sources.items():
        for symbol in symbols:
            counts[symbol] += 1
            locations.setdefault(symbol, []).append(source)
    leads = [
        (symbol, count, locations[symbol])
        for symbol, count in counts.most_common()
        if count >= 2
    ]
    if leads:
        for symbol, _, names in leads[:15]:
            output.append(
                f"- {symbol} ({lookup.get(symbol, 'unclassified')}): {', '.join(names)}"
            )
    else:
        output.append("_(none)_")
    output.append("")
    return "\n".join(output)

