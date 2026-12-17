"""High-level API — the simple way to use quant_lab.

    import quant_lab as q

    q.pull_data()                  # sync shared dataset from GitHub
    q.run_daily()                  # regenerate fresh data locally
    q.read_digest()                # condensed latest state as text
    q.briefing()                   # pull_data + read_digest in one call

All functions accept an optional ``data_dir`` so callers never depend on
the working directory.
"""

from pathlib import Path

from quant_lab.common import DATA_DIR, LATEST_DIR
from quant_lab.data_remote import DEFAULT_REPO, BRANCH, download_data


def data_dir() -> Path:
    """The resolved local data directory."""
    return DATA_DIR


def latest_dir(data_dir: str | Path | None = None) -> Path:
    """Path to outputs/latest/ (optionally under an explicit data dir)."""
    root = Path(data_dir) if data_dir else DATA_DIR
    return root / "outputs" / "latest"


def pull_data(dest: str | Path | None = None,
              repo: str = DEFAULT_REPO, branch: str = BRANCH) -> Path:
    """Download the shared dataset from GitHub into ``dest`` (merged)."""
    return download_data(Path(dest) if dest else DATA_DIR, repo=repo, branch=branch)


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


def briefing(data_dir: str | Path | None = None, pull: bool = True) -> str:
    """One call: sync the shared dataset, then return the digest text."""
    if pull:
        pull_data(data_dir)
    return read_digest(data_dir)
