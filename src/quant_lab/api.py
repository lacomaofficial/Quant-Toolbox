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
    """Run the full pipeline as a subprocess so QUANT_DATA_DIR resolves
    fresh in every step. Returns the process exit code."""
    import os
    import subprocess
    import sys

    argv = [sys.executable, "-m", "quant_lab.pipeline.run_daily"]
    if skip:
        argv += ["--skip", *skip]
    if no_archive:
        argv.append("--no-archive")
    env = dict(os.environ)
    if data_dir:
        env["QUANT_DATA_DIR"] = str(Path(data_dir).expanduser().resolve())
    return subprocess.call(argv, env=env)


def read_digest(data_dir: str | Path | None = None) -> str:
    """Return the contents of outputs/latest/digest.md as text."""
    path = latest_dir(data_dir) / "digest.md"
    return path.read_text(encoding="utf-8")


def briefing(data_dir: str | Path | None = None, pull: bool = False) -> str:
    """Return the digest text. ``pull`` is kept for backward compatibility
    and is a no-op — data is generated locally via run_daily()."""
    return read_digest(data_dir)
