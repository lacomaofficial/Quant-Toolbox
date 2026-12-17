"""quant-lab command line interface.

Usage:
    quant-lab run-daily [--skip STEP ...] [--no-archive]
    quant-lab run-step STEP [step args...]
    quant-lab clear-cache
    quant-lab manifest
"""

import argparse
import runpy
import sys
from pathlib import Path

from quant_lab import __version__
from quant_lab.common import DATA_DIR, LATEST_DIR

STEPS_DIR = Path(__file__).resolve().parent / "pipeline"
STEP_MODULES = {
    "macro_briefing": "macro_briefing",
    "screen_new_tickers": "screen_new_tickers",
    "subsector_screeners": "subsector_screeners",
    "top_trends": "top_trends",
    "fundamentals": "fundamentals",
    "news": "news",
    "subsector_heat": "subsector_heat",
    "digest": "digest",
    "liquidity": "liquidity",
}


def _run_module(module: str, argv: list[str]) -> int:
    """Run a pipeline module's main() with the given argv."""
    old_argv = sys.argv
    sys.argv = [f"quant_lab.pipeline.{module}", *argv]
    try:
        runpy.run_module(f"quant_lab.pipeline.{module}", run_name="__main__")
        return 0
    except SystemExit as e:
        return int(e.code or 0)
    finally:
        sys.argv = old_argv


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="quant-lab",
        description="Daily quant data pipeline (writes to local Data/)",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_daily = sub.add_parser("run-daily", help="run the full pipeline + archive")
    p_daily.add_argument("--skip", nargs="*", default=[], metavar="STEP",
                         help="step names to skip (e.g. --skip news liquidity)")
    p_daily.add_argument("--no-archive", action="store_true",
                         help="refresh latest/ but don't snapshot to a dated folder")

    p_step = sub.add_parser("run-step", help="run a single pipeline step")
    p_step.add_argument("step", choices=sorted(STEP_MODULES),
                        help="step name (see run-daily --help order in pipeline/run_daily.py)")
    p_step.add_argument("args", nargs=argparse.REMAINDER,
                        help="arguments forwarded to the step script")

    p_pull = sub.add_parser("pull-data", help="download the shared dataset from GitHub (data branch)")
    p_pull.add_argument("--dest", type=Path, default=None,
                        help="target directory (default: resolved DATA_DIR)")
    p_pull.add_argument("--repo", default=None,
                        help="GitHub repo owner/name (default: lacomaofficial/Quant-Toolbox)")
    p_pull.add_argument("--branch", default=None, help="branch to pull (default: data)")

    sub.add_parser("clear-cache", help="clear local caches (.cache, __pycache__)")
    sub.add_parser("manifest", help="show resolved paths")
    sub.add_parser("status", help="show data dir + freshness of latest outputs")

    args = parser.parse_args()

    if args.command == "run-daily":
        argv = ["--skip", *args.skip] if args.skip else []
        if args.no_archive:
            argv.append("--no-archive")
        return _run_module("run_daily", argv)

    if args.command == "run-step":
        module = STEP_MODULES[args.step]
        step_args = [a for a in args.args if a != "--"]
        return _run_module(module, step_args)

    if args.command == "clear-cache":
        return _run_module("clear_cache", [])

    if args.command == "pull-data":
        from quant_lab.data_remote import DEFAULT_REPO, BRANCH, download_data
        dest = args.dest or DATA_DIR
        download_data(dest, repo=args.repo or DEFAULT_REPO,
                      branch=args.branch or BRANCH)
        print(f"Data ready at: {dest}")
        return 0

    if args.command == "status":
        import json
        from datetime import datetime
        print(f"version:  {__version__}")
        print(f"DATA_DIR: {DATA_DIR}")
        manifest = LATEST_DIR / "manifest.json"
        if manifest.exists():
            m = json.loads(manifest.read_text(encoding="utf-8"))
            gen = m.get("generated", "?")
            try:
                age = (datetime.now() - datetime.fromisoformat(gen)).days
                print(f"latest:   generated {gen} ({age}d ago), {len(m.get('files', []))} files")
            except ValueError:
                print(f"latest:   generated {gen}, {len(m.get('files', []))} files")
        else:
            print("latest:   no manifest.json — run `quant-lab run-daily` or `quant-lab pull-data`")
        return 0

    if args.command == "manifest":
        from quant_lab.common import ARCHIVE_ROOT
        print(f"version:    {__version__}")
        print(f"DATA_DIR:   {DATA_DIR}")
        print(f"latest/:    {LATEST_DIR}")
        print(f"outputs/:   {ARCHIVE_ROOT}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
