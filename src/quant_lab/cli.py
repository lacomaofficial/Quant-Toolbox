"""quant-lab command line interface.

Usage:
    quant-lab [--data-dir DIR] run-daily [--skip STEP ...] [--no-archive]
    quant-lab [--data-dir DIR] run-step STEP [step args...]
    quant-lab [--data-dir DIR] status|manifest|clear-cache

--data-dir can appear anywhere (even after the subcommand); it sets
QUANT_DATA_DIR for the whole run. QUANT_DATA_DIR env var works too.
"""

import argparse
import os
import runpy
import sys
from pathlib import Path

from quant_lab import __version__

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


def _extract_data_dir(argv: list[str]) -> list[str]:
    """Pull --data-dir VALUE / --data-dir=VALUE out of argv (any position)
    and export it as QUANT_DATA_DIR before quant_lab.common is imported."""
    out = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--data-dir" and i + 1 < len(argv):
            os.environ["QUANT_DATA_DIR"] = argv[i + 1]
            i += 2
        elif a.startswith("--data-dir="):
            os.environ["QUANT_DATA_DIR"] = a.split("=", 1)[1]
            i += 1
        else:
            out.append(a)
            i += 1
    return out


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
    argv = _extract_data_dir(sys.argv[1:])

    # common resolves DATA_DIR at import — safe now that env is set.
    from quant_lab.common import ARCHIVE_ROOT, DATA_DIR, LATEST_DIR

    parser = argparse.ArgumentParser(
        prog="quant-lab",
        description="Daily quant data pipeline (writes to local Data/)",
        epilog="Data dir resolution: --data-dir > QUANT_DATA_DIR > ./Data > "
               "checkout Data. --data-dir works in any position.",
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
                        help="step name")
    p_step.add_argument("args", nargs=argparse.REMAINDER,
                        help="arguments forwarded to the step script")

    sub.add_parser("clear-cache", help="clear local caches (.cache, __pycache__)")
    sub.add_parser("manifest", help="show resolved paths")
    sub.add_parser("status", help="show data dir + freshness of latest outputs")

    args = parser.parse_args(argv)

    if args.command == "run-daily":
        step_argv = ["--skip", *args.skip] if args.skip else []
        if args.no_archive:
            step_argv.append("--no-archive")
        return _run_module("run_daily", step_argv)

    if args.command == "run-step":
        module = STEP_MODULES[args.step]
        step_args = [a for a in args.args if a != "--"]
        return _run_module(module, step_args)

    if args.command == "clear-cache":
        return _run_module("clear_cache", [])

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
            print("latest:   no manifest.json — run `quant-lab run-daily`")
        return 0

    if args.command == "manifest":
        print(f"version:    {__version__}")
        print(f"DATA_DIR:   {DATA_DIR}")
        print(f"latest/:    {LATEST_DIR}")
        print(f"outputs/:   {ARCHIVE_ROOT}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
