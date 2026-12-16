"""Small dependency-free RSS/Atom parsing helpers."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape

TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def _local(tag: str) -> str:
    """Strip an XML namespace from a tag name."""
    return tag.rsplit("}", 1)[-1]


def _child_text(item: ET.Element, name: str) -> str:
    for element in item.iter():
        if _local(element.tag) == name and element.text:
            return element.text.strip()
    return ""


def parse_date(raw: str) -> datetime | None:
    """Parse common RSS and Atom date formats."""
    try:
        parsed = parsedate_to_datetime(raw)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        pass
    for date_format in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(raw.strip(), date_format).replace(tzinfo=timezone.utc)
        except (AttributeError, ValueError):
            continue
    return None


def clean_text(text: str, limit: int = 220) -> str:
    """Strip markup, normalize whitespace, and optionally truncate text."""
    cleaned = unescape(TAG_RE.sub(" ", text))
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned[: limit - 1] + "…" if len(cleaned) > limit else cleaned


def parse_items(data: bytes | str) -> list[dict[str, object]]:
    """Parse RSS items, newest first."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return []
    items: list[dict[str, object]] = []
    for element in root.iter():
        if _local(element.tag) != "item":
            continue
        title = clean_text(_child_text(element, "title"), 200)
        if not title:
            continue
        link = _child_text(element, "link") or _child_text(element, "guid")
        description = clean_text(
            _child_text(element, "description") or _child_text(element, "summary")
        )
        published = (
            _child_text(element, "pubDate")
            or _child_text(element, "updated")
            or _child_text(element, "published")
        )
        items.append(
            {
                "title": title,
                "link": link,
                "desc": description,
                "dt": parse_date(published),
                "pub": published,
            }
        )
    items.sort(
        key=lambda item: item["dt"] or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return items

