"""Analysis API — import quant_lab and analyze like the local scripts.

    import quant_lab.analysis as A

    A.read_latest("digest.md")                 # any file in outputs/latest/
    A.digest_text()                            # rebuild digest from latest/ (pure)
    A.macro_briefing()                         # regime + chaos ratios (fetches)
    A.score_fundamentals(tickers=["NVDA","AMD"])# scored DataFrame
    A.score_fundamentals(daily=True)           # today's mover set
    A.subsector_heat()                         # heat DataFrame (fetches ~192 tickers)
    A.liquidity_panel()                        # {"regime", "signals", "markdown"}
    A.pull_data() / A.run_daily()              # see quant_lab.api

Every function accepts ``data_dir`` to read/write a specific Data folder;
default is the resolved DATA_DIR (./Data, $QUANT_DATA_DIR, or checkout).
"""

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from quant_lab.api import pull_data, run_daily  # re-exported
from quant_lab.common import DATA_DIR

PathLike = Union[str, Path, None]


def _latest(data_dir: PathLike = None) -> Path:
    root = Path(data_dir) if data_dir else DATA_DIR
    return root / "outputs" / "latest"


def read_latest(name: str, data_dir: PathLike = None):
    """Read a file from outputs/latest/. Returns DataFrame for .csv,
    str for everything else, None if missing."""
    p = _latest(data_dir) / name
    if not p.exists():
        return None
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return p.read_text(encoding="utf-8", errors="replace")


def digest_text(data_dir: PathLike = None) -> str:
    """Rebuild the daily digest markdown from latest/ contents (no writes,
    no network)."""
    from quant_lab.pipeline.digest import build_digest_text
    return build_digest_text(_latest(data_dir))


def digest_file(data_dir: PathLike = None) -> Optional[str]:
    """Read the saved digest.md (what the pipeline last wrote)."""
    p = _latest(data_dir) / "digest.md"
    return p.read_text(encoding="utf-8") if p.exists() else None


def macro_briefing(gainers: int = 200, losers: int = 200) -> str:
    """Regime panel + chaos ratios + top gainers/losers markdown.
    Fetches from Yahoo; also writes top_gainers/top_losers.csv to latest/."""
    from quant_lab.pipeline.macro_briefing import create_full_briefing
    return create_full_briefing(gainer_count=gainers, loser_count=losers)


def _resolve_tickers(tickers=None, daily=False, subsector=None,
                     sector=None, all_universe=False) -> list:
    """Same source priority as the CLI: explicit > daily > subsector >
    sector > all > latest/ candidates."""
    from quant_lab.pipeline import fundamentals as F
    if tickers:
        return [F.clean_symbol(t) for t in tickers if F.clean_symbol(t)]
    if daily:
        return F.daily_tickers()
    if subsector:
        return F.group_tickers("subsector", subsector)
    if sector:
        return F.group_tickers("sector", sector)
    if all_universe:
        return F.universe_tickers()
    return F.candidate_tickers()


def fundamentals_metrics(tickers: Optional[list] = None,
                         daily: bool = False,
                         subsector: Optional[str] = None,
                         sector: Optional[str] = None,
                         all_universe: bool = False) -> pd.DataFrame:
    """REAL fundamentals — raw metrics per ticker (P/E, ROE, margins,
    growth, debt, market cap...), no scores, no store writes.
    This is the primary fundamentals view; use score_fundamentals()
    only when you want the composite score as a comparison."""
    from quant_lab.pipeline import fundamentals as F
    syms = _resolve_tickers(tickers, daily, subsector, sector, all_universe)
    return F.metrics_frame(syms)


def score_fundamentals(tickers: Optional[list] = None,
                       daily: bool = False,
                       subsector: Optional[str] = None,
                       sector: Optional[str] = None,
                       all_universe: bool = False,
                       growth_w: float = 0.4, value_w: float = 0.4,
                       risk_w: float = 0.2) -> pd.DataFrame:
    """Composite Growth/Value/Stability scores — SECONDARY view, use
    fundamentals_metrics() for the real numbers. Same ticker sources."""
    from quant_lab.pipeline import fundamentals as F
    syms = _resolve_tickers(tickers, daily, subsector, sector, all_universe)
    return F.score_tickers(syms, growth_w, value_w, risk_w)


def subsector_heat(period: str = "6mo") -> pd.DataFrame:
    """Fetch ~6mo prices for the full universe and return the heat
    DataFrame (level/name/ret_1w/1m/3m/pct_pos/best/worst)."""
    from quant_lab.pipeline.subsector_heat import compute_heat
    heat, _closes = compute_heat(period=period)
    return heat


def liquidity_panel(data_dir: PathLike = None):
    """Liquidity-cycle panel (Howell framework).
    Returns {"regime": str, "signals": dict, "markdown": str} or None."""
    from quant_lab.pipeline.liquidity import build_liquidity_panel
    result = build_liquidity_panel(_latest(data_dir))
    if result is None:
        return None
    text, info = result
    return {"regime": info["regime"], "signals": info["signals"],
            "markdown": text}


def fundamentals_store(data_dir: PathLike = None) -> Optional[pd.DataFrame]:
    """Read the persistent per-ticker fundamentals store."""
    root = Path(data_dir) if data_dir else DATA_DIR
    p = root / "fundamentals" / "store.csv"
    return pd.read_csv(p) if p.exists() else None
