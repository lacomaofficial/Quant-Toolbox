from __future__ import annotations

from pathlib import Path

from yc_quant.cli import main


def test_digest_command_writes_output(tmp_path: Path) -> None:
    output = tmp_path / "digest.md"
    result = main(["digest", str(tmp_path), "--output", str(output)])
    assert result == 0
    assert output.exists()
    assert "# Daily Digest" in output.read_text(encoding="utf-8")


def test_manifest_command_writes_manifest(tmp_path: Path) -> None:
    (tmp_path / "artifact.txt").write_text("value", encoding="utf-8")
    assert main(["manifest", str(tmp_path), "--write"]) == 0
    assert (tmp_path / "manifest.json").exists()

