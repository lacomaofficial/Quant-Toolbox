"""quant_lab — daily quant data pipeline.

Fetches market/macro data (Yahoo Finance + RSS), scores fundamentals,
builds sector heat / liquidity panels, and writes a condensed digest to a
local ``Data/`` directory. Data is never shipped in the package — point it
at your data root with ``QUANT_DATA_DIR`` or run from a folder containing
``Data/``.

High-level API (lazy — nothing heavy imports until used):

    import quant_lab as q
    q.pull_data()      # sync shared dataset from GitHub
    q.run_daily()      # regenerate fresh data locally
    q.read_digest()    # condensed latest state as text
    q.briefing()       # pull_data + read_digest in one call
"""

__version__ = "0.1.0"

_API_ATTRS = {"pull_data", "run_daily", "read_digest", "briefing",
              "data_dir", "latest_dir"}
_ANALYSIS_ATTRS = {
    "read_latest", "digest_text", "digest_file", "macro_briefing",
    "fundamentals_metrics", "score_fundamentals", "subsector_heat",
    "liquidity_panel", "fundamentals_store",
}


def __getattr__(name: str):
    if name in _API_ATTRS:
        from quant_lab import api
        return getattr(api, name)
    if name in _ANALYSIS_ATTRS:
        from quant_lab import analysis
        return getattr(analysis, name)
    raise AttributeError(f"module 'quant_lab' has no attribute {name!r}")
