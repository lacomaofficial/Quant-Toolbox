from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from yc_quant.artifacts import build_manifest, check_freshness, read_manifest, write_manifest


def test_manifest_records_paths_and_csv_rows(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("ticker,score\nAAA,1\nBBB,2\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("hello", encoding="utf-8")
    files = [tmp_path / "data.csv", tmp_path / "notes.md"]
    manifest = build_manifest(
        files,
        tmp_path,
        generated_at=datetime(2026, 12, 15, 10, 30),
    )
    assert manifest["date"] == "2026-12-15"
    entries = {entry["file"]: entry for entry in manifest["files"]}
    assert entries["data.csv"]["rows"] == 2
    assert "rows" not in entries["notes.md"]


def test_write_and_read_manifest(tmp_path: Path) -> None:
    (tmp_path / "artifact.txt").write_text("value", encoding="utf-8")
    path = write_manifest(tmp_path, generated_at=datetime(2026, 12, 15, 10, 30))
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["date"] == "2026-12-15"
    assert read_manifest(path) == value


def test_check_freshness() -> None:
    fresh = check_freshness(
        {"date": "2026-12-15", "generated": "2026-12-15T10:30:00"}, date(2026, 12, 15)
    )
    stale = check_freshness(
        {"date": "2026-12-14", "generated": "2026-12-14T10:30:00"}, date(2026, 12, 15)
    )
    missing = check_freshness({}, date(2026, 12, 15))
    assert fresh.fresh is True
    assert stale.fresh is False
    assert missing.fresh is False

