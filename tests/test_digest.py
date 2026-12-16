from __future__ import annotations

from pathlib import Path

import pandas as pd

from yc_quant.digest import build_digest, movers_block, parse_macro, parse_percent


def test_parse_percent_and_macro() -> None:
    assert parse_percent("+23.88%") == 23.88
    assert parse_percent("1,234.5") == 1234.5
    text = """# Macro

| Metric | Value | Direction |
|---|---|---|
| VIX | 15.2 | down |

| Commodity | Price | 1W | 1M |
|---|---|---|---|
| Gold | $2,700 | +1.0% | +4.0% |
"""
    parsed = parse_macro(text)
    assert parsed["regime"]["VIX"] == "15.2"
    assert parsed["commodities"]["Gold"]["w"] == 1.0


def test_movers_block_groups_known_and_theme_names() -> None:
    frame = pd.DataFrame(
        {
            "Symbol": ["NVDA", "SMCI", "UUUU"],
            "Name": ["Nvidia", "Super Micro", "Unknown Uranium"],
            "Change %": [3.0, 5.0, 8.0],
        }
    )
    lines = movers_block(frame, 8, 1, {"NVDA": "semiconductors", "SMCI": "ai_infrastructure"})
    text = "\n".join(lines)
    assert "semiconductors" in text
    assert "ai_infrastructure" in text
    assert "theme: uranium/nuclear" in text


def test_build_digest_from_local_artifacts(tmp_path: Path) -> None:
    (tmp_path / "macro_briefing.md").write_text(
        """# Macro

| Metric | Value | Direction |
|---|---|---|
| VIX | 15.2 | down |

| Ratio | Current | 1W | 1M | Q/Q |
|---|---|---|---|---|
| People betting on growth | 1.20 | +4.0% | +8.0% | +12.0% |
""",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "level": "sector",
                "name": "Technology",
                "sector": "Technology",
                "n_tickers": 2,
                "ret_1w_med": 2.0,
                "ret_1m_med": 5.0,
                "ret_3m_med": 8.0,
                "pct_pos_1m": 75,
                "best_1m": "NVDA",
                "best_1m_ret": 7.0,
                "worst_1m": "AMD",
                "worst_1m_ret": 1.0,
            },
            {
                "level": "subsector",
                "name": "semiconductors",
                "sector": "Technology",
                "n_tickers": 2,
                "ret_1w_med": 2.0,
                "ret_1m_med": 5.0,
                "ret_3m_med": 8.0,
                "pct_pos_1m": 75,
                "best_1m": "NVDA",
                "best_1m_ret": 7.0,
                "worst_1m": "AMD",
                "worst_1m_ret": 1.0,
            },
        ]
    ).to_csv(tmp_path / "subsector_heat.csv", index=False)
    pd.DataFrame(
        {"Symbol": ["NVDA", "SMCI"], "Name": ["Nvidia", "Super Micro"], "Change %": [3.0, 5.0]}
    ).to_csv(tmp_path / "top_gainers.csv", index=False)
    pd.DataFrame(
        {"Symbol": ["AMD"], "Name": ["AMD"], "Change %": [-2.0]}
    ).to_csv(tmp_path / "top_losers.csv", index=False)
    pd.DataFrame(
        {
            "Ticker": ["NVDA", "SMCI"],
            "Subsector": ["semiconductors", "ai_infrastructure"],
            "Total_Score": [9.0, 8.0],
            "ROE": [0.5, 0.3],
            "PE_Ratio": [30.0, 20.0],
        }
    ).to_csv(tmp_path / "fundamentals.csv", index=False)
    pd.DataFrame(
        {
            "level": ["subsector"],
            "name": ["semiconductors"],
            "n_scored": [2],
            "score_mean": [8.5],
        }
    ).to_csv(tmp_path / "subsector_fundamentals.csv", index=False)
    pd.DataFrame({"Symbol": ["NVDA"]}).to_csv(tmp_path / "new_tickers_52w.csv", index=False)
    (tmp_path / "news.md").write_text(
        """# Market News

*Pulled 2026-12-15 12:00 UTC*

## CNBC — Markets

- **12-15 11:00** Fed signals rate cut [https://example.com/1](https://example.com/1)
""",
        encoding="utf-8",
    )

    digest = build_digest(tmp_path)
    assert "# Daily Digest" in digest
    assert "## 1. Regime (macro vitals)" in digest
    assert "## 2. Rotation map (subsector heat)" in digest
    assert "## 3. Today's movers" in digest
    assert "Fed signals rate cut" in digest
    assert "NVDA" in digest
    assert "gainers, 52w" in digest

