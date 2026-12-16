"""Shared helpers for the packaged pipeline steps."""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from yc_quant.config import add_sector_columns, sector_maps, ticker_maps
from yc_quant.paths import Workspace, resolve_workspace


def configure_stdout() -> None:
    """Make Windows consoles safe for emoji output from upstream packages."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")


def configure_yfinance_cache(workspace: Workspace) -> None:
    """Point yfinance's sqlite cache inside the workspace.

    The platform user-cache directory is not always writable (notably inside
    sandboxes), which makes yfinance fail with ``unable to open database
    file``.  Calling this before any fetch avoids that.
    """
    try:
        import yfinance as yf

        cache_dir = workspace.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(cache_dir / "py-yfinance"))
    except Exception:
        pass


def timestamp() -> str:
    """Compact timestamp used in generated filenames and headers."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def date_str() -> str:
    """Today's date as ``YYYY-MM-DD``."""
    return datetime.now().strftime("%Y-%m-%d")


def save_csv(frame: pd.DataFrame, name: str, out_dir: Path) -> Path:
    """Write a DataFrame as ``<name>.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    frame.to_csv(path, index=False)
    return path


def save_text(text: str, name: str, out_dir: Path, ext: str = "md") -> Path:
    """Write text as ``<name>.<ext>``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.{ext}"
    path.write_text(text, encoding="utf-8")
    return path


def load_frame(path: Path) -> pd.DataFrame:
    """Best-effort CSV read used for manifest row counts."""
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def build_manifest(files: list[Path], base_dir: Path) -> dict:
    """Build the manifest payload for a set of generated files."""
    entries = []
    for path in files:
        if not path.exists():
            continue
        entry = {
            "file": path.relative_to(base_dir).as_posix(),
            "size_bytes": path.stat().st_size,
            "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        }
        if path.suffix == ".csv":
            entry["rows"] = len(load_frame(path))
        entries.append(entry)
    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "date": date_str(),
        "files": entries,
    }


def write_manifest(out_dir: Path) -> Path:
    """Write ``manifest.json`` describing every other file in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        path for path in out_dir.rglob("*") if path.is_file() and path.name != "manifest.json"
    )
    manifest = build_manifest(files, out_dir)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def archive_latest(workspace: Workspace, dest_date: str | None = None) -> Path:
    """Copy ``outputs/latest`` into ``outputs/YYYY-MM-DD`` and log the run."""
    dest_date = dest_date or date_str()
    dest = workspace.archive_root / dest_date
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(workspace.latest_dir, dest)

    manifest_path = dest / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    manifest["archived_to"] = dest.relative_to(workspace.data_dir).as_posix()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    workspace.history_file.parent.mkdir(parents=True, exist_ok=True)
    with workspace.history_file.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "date": dest_date,
                    "archived": manifest["archived_to"],
                    "generated": manifest.get("generated"),
                }
            )
            + "\n"
        )
    return dest


def require_yft_max(feature: str) -> object:
    """Import ``yft_max`` or explain how to install it.

    ``yft-max`` lives in a private GitHub repository, so it cannot be a public
    dependency.  Install the extra that pulls it in:

    .. code-block:: powershell

        pip install "yc-quant[full] @ git+https://github.com/lacomaofficial/Quant-Toolbox.git"
    """
    try:
        import yft_max
    except ImportError as exc:
        raise SystemExit(
            f"{feature} requires the private 'yft-max' package, which is not installed.\n"
            "Install it with:\n"
            '  pip install "yc-quant[full] @ git+https://github.com/lacomaofficial/Quant-Toolbox.git"'
        ) from exc
    return yft_max


__all__ = [
    "add_sector_columns",
    "archive_latest",
    "build_manifest",
    "configure_stdout",
    "configure_yfinance_cache",
    "date_str",
    "load_frame",
    "require_yft_max",
    "resolve_workspace",
    "save_csv",
    "save_text",
    "sector_maps",
    "ticker_maps",
    "timestamp",
    "write_manifest",
]

