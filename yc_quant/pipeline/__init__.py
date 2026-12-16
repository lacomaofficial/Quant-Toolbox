"""The packaged daily pipeline.

Every step is an importable module *and* a runnable entry point:

.. code-block:: powershell

    python -m yc_quant.pipeline.run_daily
    python -m yc_quant.pipeline.digest --data-dir Data

Steps that need the private ``yft-max`` distribution (macro briefing, 52-week
screener, trend extraction) report a clear message and skip when it is not
installed; every other step still runs.
"""

from __future__ import annotations

__all__ = [
    "common",
    "digest",
    "fundamentals",
    "heat",
    "liquidity",
    "macro",
    "news",
    "run_daily",
    "screen_new",
    "screeners",
    "trends",
]

