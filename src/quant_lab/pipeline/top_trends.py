"""05 — Top trending stocks extraction.

Ported from Top_Trends.ipynb. Writes markdown + csv under
outputs/latest/trends/ by default.
"""

import argparse
import sys
from pathlib import Path

from quant_lab.common import LATEST_DIR
from quant_lab.yft_max import run_extraction


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract top trending stocks")
    parser.add_argument("--count", type=int, default=200, help="Number of stocks to fetch")
    parser.add_argument("--format", choices=["both", "csv", "md"], default="both",
                        help="Output format")
    parser.add_argument("--out", type=Path, default=LATEST_DIR / "trends",
                        help="Output directory")
    parser.add_argument("--quiet", action="store_true", help="Suppress detailed logs")
    args = parser.parse_args()

    run_extraction(
        count=args.count,
        output_dir=str(args.out),
        output_format=args.format,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
