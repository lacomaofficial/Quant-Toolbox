"""Reusable deterministic analysis primitives for the YC quant pipeline.

The package deliberately separates calculation from interpretation.  Python
calculates and joins; an analyst or LLM interprets the resulting evidence.
Network-dependent market data acquisition is not part of the core API.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "artifacts",
    "config",
    "digest",
    "fundamentals",
    "liquidity",
    "news",
    "rotation",
]

