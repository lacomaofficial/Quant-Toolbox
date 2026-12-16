"""Step 05 — top trending stocks extraction.

Writes markdown + CSV under ``outputs/latest/trends/``.  Needs the private
``yft-max`` package.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from yc_quant.paths import resolve_workspace

from .common import configure_stdout, require_yft_max


def main(argv: list[str] | None = None) -> int:
    """Run step 05."""
    parser = argparse.ArgumentParser(description="Extract top trending stocks")
    parser.add_argument("--count", type=int, default=200, help="Number of stocks to fetch")
    parser.add_argument(
        "--format",
        choices=["both", "csv", "md"],
        default="both",
        help="Output format",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    parser.add_argument("--quiet", action="store_true", help="Suppress detailed logs")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or (workspace.latest_dir / "trends")

    yft_max = require_yft_max("Step 05 (trend extraction)")
    yft_max.run_extraction(
        count=args.count,
        output_dir=str(out_dir),
        output_format=args.format,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

