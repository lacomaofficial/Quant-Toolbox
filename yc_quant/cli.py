"""Command-line interface for local yc-quant analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from yc_quant import __version__
from yc_quant.artifacts import check_freshness, read_manifest, write_manifest
from yc_quant.digest import build_digest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yc-quant",
        description="Deterministic local analysis for the YC quant pipeline",
    )
    parser.add_argument("--version", action="version", version=f"yc-quant {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    digest = commands.add_parser(
        "digest", help="build digest.md from a local pipeline output directory"
    )
    digest.add_argument(
        "input_dir", type=Path, help="directory containing the local latest/ artifacts"
    )
    digest.add_argument(
        "--output", type=Path, help="output file (default: INPUT_DIR/digest.md)"
    )

    manifest = commands.add_parser(
        "manifest", help="write a manifest for generated artifacts"
    )
    manifest.add_argument("input_dir", type=Path, help="artifact directory")
    manifest.add_argument(
        "--write", action="store_true", help="write INPUT_DIR/manifest.json"
    )

    check = commands.add_parser("check", help="check artifact freshness")
    check.add_argument("input_dir", type=Path, help="artifact directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface."""
    args = _parser().parse_args(argv)
    if args.command == "digest":
        output = args.output or (args.input_dir / "digest.md")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(build_digest(args.input_dir), encoding="utf-8")
        print(f"Digest written: {output}")
        return 0
    if args.command == "manifest":
        if args.write:
            path = write_manifest(args.input_dir)
            print(f"Manifest written: {path}")
        else:
            manifest = read_manifest(args.input_dir / "manifest.json")
            print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "check":
        manifest = read_manifest(args.input_dir / "manifest.json")
        freshness = check_freshness(manifest)
        print(f"fresh={freshness.fresh} reason={freshness.reason}")
        return 0 if freshness.fresh else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

