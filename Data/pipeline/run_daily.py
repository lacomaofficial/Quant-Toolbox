"""Run the full daily pipeline and archive results.

Executes every numbered script in order, refreshes outputs/latest/manifest.json,
then snapshots latest/ into outputs/YYYY-MM-DD/ and appends to history.jsonl.

Usage:
    python run_daily.py [--skip NAME ...] [--no-archive]
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import archive_latest, write_manifest  # noqa: E402

HERE = Path(__file__).resolve().parent

# Ordered pipeline steps. Entries may be (script, [extra args]).
STEPS = [
    "01_macro_briefing.py",
    "02_screen_new_tickers.py",
    "04_subsector_screeners.py",
    "05_top_trends.py",
    "09_subsector_heat.py",
    ("06_fundamentals.py", ["--daily"]),  # scores today's mover names
    "08_news.py",
    "11_liquidity.py",  # liquidity-cycle panel (Howell framework)
    "10_digest.py",  # last: condensed state of everything above
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full daily data pipeline")
    parser.add_argument("--skip", nargs="*", default=[], metavar="STEP",
                        help="Script names to skip (e.g. --skip 05_top_trends.py)")
    parser.add_argument("--no-archive", action="store_true",
                        help="Refresh latest/ but don't snapshot to a dated folder")
    args = parser.parse_args()

    steps = list(STEPS)

    failures = []
    for step in steps:
        script, extra = step if isinstance(step, tuple) else (step, [])
        if script in args.skip:
            print(f"\n>>> SKIP {script}")
            continue
        print(f"\n{'=' * 70}\n>>> RUN {script}{' ' + ' '.join(extra) if extra else ''}\n{'=' * 70}")
        result = subprocess.run([sys.executable, str(HERE / script), *extra], cwd=str(HERE))
        if result.returncode != 0:
            failures.append(script)
            print(f"!!! {script} FAILED (exit {result.returncode}) — continuing")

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
