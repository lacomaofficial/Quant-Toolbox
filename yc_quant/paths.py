"""Workspace path resolution for the YC quant pipeline.

The pipeline used to assume it always lived at ``<repo>/Data/pipeline``.  As a
library it can be installed anywhere, so every path is resolved from a
workspace root instead:

1. an explicit path (CLI ``--data-dir`` or ``resolve_workspace(data_dir=...)``);
2. the ``YC_QUANT_DATA_DIR`` environment variable;
3. ``<cwd>/Data`` when it exists (the normal local workspace);
4. ``<cwd>`` as a fallback, so a fresh machine can start from an empty folder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_VAR = "YC_QUANT_DATA_DIR"


@dataclass(frozen=True)
class Workspace:
    """Resolved locations for one quant workspace."""

    root: Path

    @property
    def data_dir(self) -> Path:
        """The ``Data`` directory holding outputs, fundamentals and reports."""
        return self.root / "Data"

    @property
    def latest_dir(self) -> Path:
        """Freshest pipeline artifacts — the single source of truth."""
        return self.data_dir / "outputs" / "latest"

    @property
    def archive_root(self) -> Path:
        """Root for dated snapshots and the append-only history log."""
        return self.data_dir / "outputs"

    @property
    def history_file(self) -> Path:
        """Append-only run history."""
        return self.archive_root / "history.jsonl"

    @property
    def fundamentals_dir(self) -> Path:
        """Persistent per-ticker fundamentals store."""
        return self.data_dir / "fundamentals"

    @property
    def fundamentals_store(self) -> Path:
        """CSV holding the latest fundamentals per ticker."""
        return self.fundamentals_dir / "store.csv"

    @property
    def reports_dir(self) -> Path:
        """Analyst write-ups."""
        return self.data_dir / "reports"

    @property
    def cache_dir(self) -> Path:
        """Workspace-local cache (yfinance sqlite, etc.)."""
        return self.data_dir / ".cache"

    def ensure(self) -> "Workspace":
        """Create the directories the pipeline writes to."""
        self.latest_dir.mkdir(parents=True, exist_ok=True)
        self.fundamentals_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        return self


def resolve_workspace(data_dir: str | Path | None = None) -> Workspace:
    """Resolve the workspace root for this run.

    ``data_dir`` may point either at the workspace root (the folder that
    contains ``Data/``) or directly at a ``Data`` directory.
    """
    if data_dir:
        candidate = Path(data_dir).expanduser().resolve()
        if candidate.name.lower() == "data":
            return Workspace(candidate.parent)
        return Workspace(candidate)

    env_value = os.environ.get(ENV_VAR)
    if env_value:
        return resolve_workspace(env_value)

    cwd = Path.cwd().resolve()
    if (cwd / "Data").is_dir():
        return Workspace(cwd)
    return Workspace(cwd)


__all__ = ["ENV_VAR", "Workspace", "resolve_workspace"]

