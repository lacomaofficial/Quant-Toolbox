"""08 — Market news pull via free RSS feeds -> outputs/latest/news.md.

Reuters has no free API/RSS and CNBC has no API, so this uses the feeds
they (and others) actually publish. No API keys required.

    CNBC top news / markets, MarketWatch top stories + market pulse,
    Investing.com news, Al Jazeera all-news.

Always exits 0 — a dead feed is noted in the output, never a pipeline
failure.
"""

import argparse
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LATEST_DIR, save_text  # noqa: E402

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
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def fetch_feed(url: str) -> bytes | None:
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept": "application/rss+xml, application/xml, text/xml, */*",
    })
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.read()
    except Exception:
        return None


def local(tag: str) -> str:
    """Strip XML namespace: '{ns}item' -> 'item'."""
    return tag.rsplit("}", 1)[-1]


def child_text(item: ET.Element, name: str) -> str:
    for el in item.iter():
        if local(el.tag) == name and el.text:
            return el.text.strip()
    return ""


def parse_date(raw: str) -> datetime | None:
    for parser in (parsedate_to_datetime,):
        try:
            dt = parser(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            pass
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw.strip(), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def clean(text: str, limit: int = 220) -> str:
    text = unescape(TAG_RE.sub(" ", text))
    text = WS_RE.sub(" ", text).strip()
    return text[: limit - 1] + "…" if len(text) > limit else text


def parse_items(data: bytes) -> list[dict]:
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return []
    items = []
    for el in root.iter():
        if local(el.tag) != "item":
            continue
        title = clean(child_text(el, "title"), 200)
        link = child_text(el, "link") or child_text(el, "guid")
        desc = clean(child_text(el, "description") or child_text(el, "summary"))
        pub = child_text(el, "pubDate") or child_text(el, "updated") \
            or child_text(el, "published")
        if not title:
            continue
        items.append({
            "title": title, "link": link, "desc": desc,
            "dt": parse_date(pub), "pub": pub,
        })
    items.sort(key=lambda i: i["dt"] or datetime.min.replace(tzinfo=timezone.utc),
               reverse=True)
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="Pull market news RSS feeds")
    ap.add_argument("--per-feed", type=int, default=PER_FEED)
    ap.add_argument("--out", type=Path, default=LATEST_DIR)
    args = ap.parse_args()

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
        for it in items:
            stamp = it["dt"].strftime("%m-%d %H:%M") if it["dt"] else it["pub"][:16]
            link = f" [{it['link']}]({it['link']})" if it["link"] else ""
            lines.append(f"- **{stamp}** {it['title']}{link}")
            if it["desc"]:
                lines.append(f"  {it['desc']}")
        lines.append("")
        total += len(items)

    path = save_text("\n".join(lines), "news", out_dir=args.out)
    print(f"Saved {total} headlines from {len(FEEDS)} feeds -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
