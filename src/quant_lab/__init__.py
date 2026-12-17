"""quant_lab — daily quant data pipeline.

Fetches market/macro data (Yahoo Finance + RSS), scores fundamentals,
builds sector heat / liquidity panels, and writes a condensed digest to a
local ``Data/`` directory. Data is never shipped in the package — point it
at your data root with ``QUANT_DATA_DIR`` or run from a folder containing
``Data/``.
"""

__version__ = "0.1.0"
