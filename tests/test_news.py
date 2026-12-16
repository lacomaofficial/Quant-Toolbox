from __future__ import annotations

from datetime import UTC, datetime

from yc_quant.news import clean_text, parse_items, select_headlines

RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <channel>
    <item>
      <title>Fed &amp; oil prices move markets</title>
      <link>https://example.com/one</link>
      <description><![CDATA[<b>Latest</b> market news]]></description>
      <pubDate>Mon, 15 Dec 2026 10:30:00 GMT</pubDate>
      <guid>one</guid>
    </item>
    <item>
      <title>Company reports earnings</title>
      <link>https://example.com/two</link>
      <description>Results details</description>
      <pubDate>Sun, 14 Dec 2026 09:00:00 GMT</pubDate>
    </item>
    <item>
      <title></title>
      <link>https://example.com/no-title</link>
    </item>
  </channel>
</rss>
"""


def test_parse_items_cleans_and_sorts_newest_first() -> None:
    items = parse_items(RSS)
    assert len(items) == 2
    assert items[0]["title"] == "Fed & oil prices move markets"
    assert items[0]["dt"] == datetime(2026, 12, 15, 10, 30, tzinfo=UTC)
    assert items[0]["desc"] == "Latest market news"


def test_invalid_xml_returns_empty_list() -> None:
    assert parse_items(b"not xml") == []


def test_clean_text_truncates() -> None:
    assert clean_text("a" * 10, 5) == "aaaa…"


def test_select_headlines_balances_feeds_and_boosts_market_topics() -> None:
    text = """# Market News

*Pulled 2026-12-15 12:00 UTC*

## CNBC — Markets

- **12-15 11:00** Fed signals rate cut [https://example.com/1](https://example.com/1)
- **12-15 10:00** Routine company update [https://example.com/2](https://example.com/2)

## MarketWatch — Pulse

- **12-15 09:00** Oil prices rise on supply concerns [https://example.com/3](https://example.com/3)
- **12-15 08:00** How to plan your finances [https://example.com/4](https://example.com/4)
"""
    selected = select_headlines(text, cap=3)
    assert "Fed signals rate cut" in selected[0]
    assert "Oil prices rise" in selected[1]
    assert all("How to plan" not in item for item in selected)

