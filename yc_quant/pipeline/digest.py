"""Step 10 — daily digest: the condensed state of ``latest/`` for the analyst.

Reads the outputs of the earlier steps and writes ``digest.md``: every layer
measured and pre-joined so an analyst reads one file instead of thirty.
Deterministic, offline, no LLM.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from yc_quant.digest import build_digest
from yc_quant.paths import resolve_workspace

from .common import configure_stdout, save_text


def main(argv: list[str] | None = None) -> int:
    """Run step 10."""
    parser = argparse.ArgumentParser(description="Build the condensed analyst digest")
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    configure_stdout()
    workspace = resolve_workspace(args.data_dir)
    out_dir = args.out or workspace.latest_dir

    text = build_digest(out_dir)
    path = save_text(text, "digest", out_dir)
    print(f"Digest written: {path} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

