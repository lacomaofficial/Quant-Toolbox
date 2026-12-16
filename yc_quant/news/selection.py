"""Headline filtering, balancing, and market-moving topic detection."""

from __future__ import annotations

import re
from datetime import date

RATIO_VALENCE = {
    "People buying bonds over stocks": (
        "fear rising — hiding in bonds",
        "fear easing — rotating to stocks",
    ),
    "People chasing risky debt": ("risk appetite rising", "credit stress rising"),
    "People betting on inflation": ("inflation bets rising", "disinflation bets"),
    "People betting on growth": ("growth bid — risk-on", "caution — defensives"),
    "Ships vs factories (trade)": ("trade demand optimism", "trade weakness"),
    "China tech vs US tech": ("China tech leading", "US tech leading"),
    "People betting on risky countries": (
        "global risk appetite",
        "hiding in rich countries",
    ),
    "People excited about nuclear": ("uranium/nuclear speculation", "fading"),
    "Chip stocks vs big tech": ("chip leadership", "megacap-led tech"),
    "Clean energy vs oil": ("energy-transition bid", "traditional energy bid"),
    "Small companies vs big companies": ("small-cap speculation", "mega-cap safety bid"),
    "Copper vs gold (growth vs fear)": (
        "growth/reflation bid",
        "fear/safety bid — gold winning",
    ),
    "Copper vs oil (industry vs energy)": ("industrial demand bid", "energy bid"),
}

NON_MARKET = re.compile(
    r"recipe|mom\b|dad\b|doctor|smartwatch|holiday (plan|gift|decor)|"
    r"401\(k\)|personal finance|fashion|celebrity|movie|tv show|"
    r"retirement|annuity|pottery|nurse|who'?s to blame|should i |"
    r"how to|why you should|tips for",
    re.I,
)

FEED_PRIORITY = [
    "CNBC — Markets",
    "CNBC — Top News",
    "Investing.com",
    "MarketWatch — Pulse",
    "Al Jazeera",
    "MarketWatch — Top Stories",
]

MARKET_BOOST = re.compile(
    r"\b(iran|hormuz|strait of hormuz|oil|opec|crude|brent|wti|"
    r"federal reserve|\bfed\b|fomc|powell|inflation|\bpce\b|\bcpi\b|"
    r"tariffs?|rate cuts?|rate hikes?|interest rates?|treasur\w*|"
    r"yields?|jobs report|nonfarm|payrolls?|\bgdp\b|recession|"
    r"earnings|s&p|nasdaq|\bdow\b|wall street|stock market|\bvix\b|"
    r"bitcoin|crypto|\bwar\b|ceasefire|missile|sanctions?|ukraine|"
    r"russia|semiconductors?|nvidia|artificial intelligence|"
    r"\bai\b|shutdown|debt ceiling)\b",
    re.I,
)


def _item_date(when: str, pull_date: date | None) -> date | None:
    match = re.match(r"(\d{2})-(\d{2})", when or "")
    if not match or pull_date is None:
        return None
    month, day = int(match.group(1)), int(match.group(2))
    try:
        parsed = date(pull_date.year, month, day)
    except ValueError:
        return None
    if parsed > pull_date:
        parsed = date(pull_date.year - 1, month, day)
    return parsed


def select_headlines(
    news_markdown: str,
    cap: int = 15,
    max_age_days: int = 4,
) -> list[str]:
    """Select balanced, fresh, market-relevant headlines from ``news.md``."""
    pull_match = re.search(r"Pulled (\d{4})-(\d{2})-(\d{2})", news_markdown)
    pull_date = (
        date(*map(int, pull_match.groups())) if pull_match else None
    )
    items: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    feed = ""
    for line in news_markdown.splitlines():
        if line.startswith("## "):
            feed = line[3:].strip()
        match = re.match(r"- \*\*([^*]+)\*\*\s*(.+?)\s*\[http", line)
        if not match:
            continue
        when, title = match.group(1).strip(), match.group(2).strip()
        if title in seen or NON_MARKET.search(title):
            continue
        seen.add(title)
        items.append((feed, when, title))

    if pull_date is not None:
        dated = [(_item_date(when, pull_date), item) for item in items for when in [item[1]]]
        dated = [(parsed, item) for parsed, item in dated if parsed is not None]
        if dated:
            newest = max(parsed for parsed, _ in dated)
            keep = {
                id(item)
                for parsed, item in dated
                if -1 <= (newest - parsed).days <= max_age_days
            }
            undated = {id(item) for item in items if _item_date(item[1], pull_date) is None}
            items = [item for item in items if id(item) in keep | undated]

    by_feed: dict[str, list[tuple[str, str]]] = {}
    for feed_name, when, title in items:
        by_feed.setdefault(feed_name, []).append((when, title))
    ordered: list[str] = []
    for prefix in FEED_PRIORITY:
        ordered.extend(
            feed_name
            for feed_name in by_feed
            if feed_name.startswith(prefix) and feed_name not in ordered
        )
    ordered.extend(feed_name for feed_name in by_feed if feed_name not in ordered)

    def round_robin(predicate) -> list[str]:
        queues = [
            [item for item in by_feed[feed_name] if predicate(item[1])]
            for feed_name in ordered
        ]
        selected: list[str] = []
        while len(selected) < cap and any(queues):
            for index, queue in enumerate(queues):
                if queue and len(selected) < cap:
                    when, title = queue.pop(0)
                    selected.append(f"- [{ordered[index]}] {when} {title}")
        return selected

    boosted = round_robin(lambda title: bool(MARKET_BOOST.search(title)))
    remainder = round_robin(lambda title: not MARKET_BOOST.search(title))
    return (boosted + remainder)[:cap]

