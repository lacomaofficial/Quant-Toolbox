"""Step 08 — market news pull via free RSS feeds.

Writes ``news.md``.  A dead feed is noted in the output, never a pipeline
failure.
"""

from __future__ import annotations

import argparse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from yc_quant.news import parse_items
from yc_quant.paths import resolve_workspace

from .common import configure_stdout, save_text

FEEDS = {
    "CNBC — Top News": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "CNBC — Markets": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "MarketWatch — Top Stories": "https://feeds.marketwatch.com/marketwatch/topstories/",
    "MarketWatch — Pulse": "https://feeds.marketwatch.com/marketwatch/marketpulse/",
    "Investing.com — News": "https://www.investing.com/rss/news.rss",
    "Al Jazeera — All": "https://www.aljazeera.com/xml/rss/all.xml",
}

PER_FEED = 15
TIMEOUT = 20


def fetch_feed(url: str) -> bytes | None:
    """Download one RSS feed, returning ``None`` when it is unavailable."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
            "Accept": "application/rss+xml, application/xml, text/xml, */*",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.read()
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    """Run step 08."""
    parser = argparse.ArgumentParser(description="Pull market news RSS feeds")
    parser.add_argument("--per-feed", type=int, default=PER_FEED)
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or workspace.latest_dir

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Market News", "", f"*Pulled {generated} — RSS feeds, no keys required.*", ""]
    total = 0

    for name, url in FEEDS.items():
        data = fetch_feed(url)
        items = parse_items(data)[: args.per_feed] if data else []
        lines.append(f"## {name}")
        lines.append("")
        if not items:
            lines.append("*feed unavailable or empty*")
            lines.append("")
            continue
        for item in items:
            stamp = item["dt"].strftime("%m-%d %H:%M") if item["dt"] else str(item["pub"])[:16]
            link = f" [{item['link']}]({item['link']})" if item["link"] else ""
            lines.append(f"- **{stamp}** {item['title']}{link}")
            if item["desc"]:
                lines.append(f"  {item['desc']}")
        lines.append("")
        total += len(items)

    path = save_text("\n".join(lines), "news", out_dir)
    print(f"Saved {total} headlines from {len(FEEDS)} feeds -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

