"""Run the full daily pipeline and archive results.

Executes every pipeline step in order, refreshes
outputs/latest/manifest.json, then snapshots latest/ into
outputs/YYYY-MM-DD/ and appends to history.jsonl.

Usage:
    python -m quant_lab.pipeline.run_daily [--skip STEP ...] [--no-archive]
    quant-lab run-daily [--skip STEP ...] [--no-archive]
"""

import argparse
import subprocess
import sys

from quant_lab.common import archive_latest, write_manifest

# Ordered pipeline steps. Entries may be (module, [extra args]).
STEPS = [
    "macro_briefing",
    "screen_new_tickers",
    "subsector_screeners",
    "top_trends",
    "subsector_heat",
    ("fundamentals", ["--daily"]),  # scores today's mover names
    "news",
    "liquidity",  # liquidity-cycle panel (Howell framework)
    "digest",  # last: condensed state of everything above
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full daily data pipeline")
    parser.add_argument("--skip", nargs="*", default=[], metavar="STEP",
                        help="step names to skip (e.g. --skip top_trends news)")
    parser.add_argument("--no-archive", action="store_true",
                        help="Refresh latest/ but don't snapshot to a dated folder")
    args = parser.parse_args()

    failures = []
    for step in STEPS:
        module, extra = step if isinstance(step, tuple) else (step, [])
        if module in args.skip:
            print(f"\n>>> SKIP {module}")
            continue
        print(f"\n{'=' * 70}\n>>> RUN {module}{' ' + ' '.join(extra) if extra else ''}\n{'=' * 70}")
        result = subprocess.run(
            [sys.executable, "-m", f"quant_lab.pipeline.{module}", *extra],
        )
        if result.returncode != 0:
            failures.append(module)
            print(f"!!! {module} FAILED (exit {result.returncode}) — continuing")

    manifest = write_manifest()
    print(f"\nManifest written: {manifest}")

    if args.no_archive:
        print("Archive skipped (--no-archive).")
    else:
        dest = archive_latest()
        print(f"Archived latest/ -> {dest}")

    if failures:
        print(f"\nCompleted with failures: {', '.join(failures)}")
        return 1
    print("\nDaily pipeline complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
