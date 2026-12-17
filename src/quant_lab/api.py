"""High-level API — the simple way to use quant_lab.

    import quant_lab as q

    q.run_daily()                  # regenerate fresh data locally
    q.read_digest()                # condensed latest state as text
    q.briefing()                   # condensed latest state as text

All functions accept an optional ``data_dir`` so callers never depend on
the working directory.
"""

from pathlib import Path

from quant_lab.common import DATA_DIR, LATEST_DIR


def data_dir() -> Path:
    """The resolved local data directory."""
    return DATA_DIR


def latest_dir(data_dir: str | Path | None = None) -> Path:
    """Path to outputs/latest/ (optionally under an explicit data dir)."""
    root = Path(data_dir) if data_dir else DATA_DIR
    return root / "outputs" / "latest"


def run_daily(data_dir: str | Path | None = None, skip: list[str] | None = None,
              no_archive: bool = False) -> int:
    """Run the full pipeline in-process. Returns the process exit code."""
    import runpy
    import sys

    from quant_lab.pipeline import run_daily as rd

    argv = []
    if skip:
        argv += ["--skip", *skip]
    if no_archive:
        argv.append("--no-archive")
    old_argv = sys.argv
    sys.argv = ["quant_lab.pipeline.run_daily", *argv]
    try:
        runpy.run_module("quant_lab.pipeline.run_daily", run_name="__main__")
        return 0
    except SystemExit as e:
        return int(e.code or 0)
    finally:
        sys.argv = old_argv


def read_digest(data_dir: str | Path | None = None) -> str:
    """Return the contents of outputs/latest/digest.md as text."""
    path = latest_dir(data_dir) / "digest.md"
    return path.read_text(encoding="utf-8")


def briefing(data_dir: str | Path | None = None, pull: bool = False) -> str:
    """Return the digest text. ``pull`` is kept for backward compatibility
    and is a no-op — data is generated locally via run_daily()."""
    return read_digest(data_dir)
