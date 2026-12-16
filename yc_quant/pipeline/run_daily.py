"""Run the full daily pipeline and archive the results.

Executes every step in order, refreshes ``outputs/latest/manifest.json``,
then snapshots ``latest/`` into ``outputs/YYYY-MM-DD/`` and appends to
``history.jsonl``.

.. code-block:: powershell

    python -m yc_quant.pipeline.run_daily
    python -m yc_quant.pipeline.run_daily --skip heat trends --no-archive
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from yc_quant.paths import resolve_workspace

from .common import archive_latest, configure_stdout, write_manifest

STEPS: list[str | tuple[str, list[str]]] = [
    "macro",
    "screen_new",
    "screeners",
    "trends",
    "heat",
    ("fundamentals", ["--daily"]),
    "news",
    "liquidity",
    "digest",
]


def _module_for(step: str) -> str:
    return f"yc_quant.pipeline.{step}"


def main(argv: list[str] | None = None) -> int:
    """Run every pipeline step, then write the manifest and archive."""
    parser = argparse.ArgumentParser(description="Run the full daily data pipeline")
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        metavar="STEP",
        help="step names to skip (e.g. --skip heat trends)",
    )
    parser.add_argument(
        "--no-archive", action="store_true", help="refresh latest/ without snapshotting"
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument(
        "--quiet", action="store_true", help="suppress per-step progress output"
    )
    args = parser.parse_args(argv)

    configure_stdout(quiet=args.quiet)
    workspace = resolve_workspace(args.data_dir)
    workspace.ensure()

    skipped = {name.lower() for name in args.skip}
    failures: list[str] = []
    for step in STEPS:
        name, extra = step if isinstance(step, tuple) else (step, [])
        if name in skipped:
            if not args.quiet:
                print(f"\n>>> SKIP {name}")
            continue
        if not args.quiet:
            extra_args = " " + " ".join(extra) if extra else ""
            print(f"\n{'=' * 70}\n>>> RUN {name}{extra_args}\n{'=' * 70}")
        command = [sys.executable, "-m", _module_for(name)]
        if args.data_dir:
            command += ["--data-dir", str(args.data_dir)]
        if args.quiet:
            command += ["--quiet"]
        result = subprocess.run(command, cwd=str(Path.cwd()))
        if result.returncode != 0:
            failures.append(name)
            if not args.quiet:
                print(f"!!! {name} FAILED (exit {result.returncode}) — continuing")
            else:
                print(f"!!! {name} FAILED")

    manifest = write_manifest(workspace.latest_dir)
    if not args.quiet:
        print(f"\nManifest written: {manifest}")

    if args.no_archive:
        if not args.quiet:
            print("Archive skipped (--no-archive).")
    else:
        dest = archive_latest(workspace)
        if not args.quiet:
            print(f"Archived latest/ -> {dest}")

    if failures:
        if not args.quiet:
            print(f"\nCompleted with failures: {', '.join(failures)}")
        else:
            print("Completed with some failures.")
        return 1
    if not args.quiet:
        print("\nDaily pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

