"""Manifest creation and freshness checks for generated analysis artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Freshness:
    """Freshness status for a generated artifact directory."""

    fresh: bool
    generated: str | None
    manifest_date: str | None
    reason: str


def _row_count(path: Path) -> int | None:
    try:
        return len(pd.read_csv(path))
    except Exception:
        return None


def build_manifest(
    files: list[Path],
    base_dir: Path,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a serializable manifest for generated files."""
    generated = generated_at or datetime.now()
    entries: list[dict[str, Any]] = []
    for path in sorted(files):
        if not path.exists() or not path.is_file():
            continue
        entry: dict[str, Any] = {
            "file": path.relative_to(base_dir).as_posix(),
            "size_bytes": path.stat().st_size,
            "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        }
        if path.suffix.lower() == ".csv":
            entry["rows"] = _row_count(path)
        entries.append(entry)
    return {
        "generated": generated.isoformat(timespec="seconds"),
        "date": generated.date().isoformat(),
        "files": entries,
    }


def write_manifest(
    output_dir: Path,
    generated_at: datetime | None = None,
) -> Path:
    """Write ``manifest.json`` describing all other files in ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = [
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    ]
    manifest = build_manifest(files, output_dir, generated_at)
    path = output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def read_manifest(path: Path) -> dict[str, Any]:
    """Read a manifest and return an empty mapping when it is invalid."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def check_freshness(
    manifest: dict[str, Any],
    today: date | None = None,
) -> Freshness:
    """Check whether a manifest belongs to the requested calendar day."""
    current_date = today or date.today()
    generated = manifest.get("generated")
    manifest_date = manifest.get("date")
    if not generated and not manifest_date:
        return Freshness(False, generated, manifest_date, "manifest has no generation timestamp")
    if manifest_date:
        try:
            parsed_date = date.fromisoformat(str(manifest_date))
        except ValueError:
            parsed_date = None
        if parsed_date is not None:
            fresh = parsed_date == current_date
            return Freshness(
                fresh,
                generated,
                manifest_date,
                "fresh" if fresh else f"generated on {parsed_date.isoformat()}",
            )
    try:
        generated_date = datetime.fromisoformat(str(generated)).date()
    except (TypeError, ValueError):
        return Freshness(False, generated, manifest_date, "invalid generation timestamp")
    fresh = generated_date == current_date
    return Freshness(
        fresh,
        generated,
        manifest_date,
        "fresh" if fresh else f"generated on {generated_date.isoformat()}",
    )

