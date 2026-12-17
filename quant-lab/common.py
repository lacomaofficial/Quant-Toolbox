"""Shared helpers for the Data/pipeline scripts.

All scripts write fresh outputs to Data/outputs/latest/ so the quant agent
always reads one stable location. run_daily.py archives latest/ into
dated folders after a full run.
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# yft_max prints emoji; Windows consoles default to cp1252 and crash on them.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import os

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent


def _find_data_dir() -> Path:
    """Locate the Data directory for this run.

    Order: QUANT_DATA_DIR env var -> <root>/Data if it exists -> <root>.
    Works from quant-lab/ at a repo/workspace root, and from the legacy
    Data/pipeline/ layout.
    """
    env = os.environ.get("QUANT_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    candidate = _ROOT / "Data"
    if candidate.is_dir():
        return candidate.resolve()
    return _ROOT


DATA_DIR = _find_data_dir()


def _find_config_dir() -> Path:
    """Locate config/tickers.py next to the scripts (any layout)."""
    for candidate in (_HERE / "config", _HERE.parent / "config",
                      _HERE.parent.parent / "config"):
        if (candidate / "tickers.py").exists():
            return candidate
    return _HERE / "config"


CONFIG_DIR = _find_config_dir()
LATEST_DIR = DATA_DIR / "outputs" / "latest"
ARCHIVE_ROOT = DATA_DIR / "outputs"
HISTORY_FILE = ARCHIVE_ROOT / "history.jsonl"

# yfinance keeps sqlite caches (tkr-tz.db, cookies.db, isin.db) under the
# platform user-cache dir (%LOCALAPPDATA%\py-yfinance), which the DSH
# workspace-write sandbox cannot write — sqlite then fails with
# "unable to open database file". Redirect the cache inside the workspace.
# Must run before any yfinance fetch; common.py is imported first by every
# pipeline script. Harmless when run outside the sandbox.
try:
    import yfinance as _yf

    _yf.set_tz_cache_location(str(DATA_DIR / ".cache" / "py-yfinance"))
except Exception:
    pass


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def date_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def save_csv(df: pd.DataFrame, name: str, out_dir: Path = LATEST_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_text(text: str, name: str, out_dir: Path = LATEST_DIR, ext: str = "md") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.{ext}"
    path.write_text(text, encoding="utf-8")
    return path


_SECTOR_MAP = None


def sector_maps() -> tuple[dict, dict]:
    """Lazy-built ticker -> (subsector, sector) maps from config/tickers.py."""
    global _SECTOR_MAP
    if _SECTOR_MAP is None:
        import sys
        cfg = CONFIG_DIR
        if str(cfg) not in sys.path:
            sys.path.insert(0, str(cfg))
        import tickers as T
        sub_of, sec_of = {}, {}
        for sector, subs in T.SECTOR_MAPPING.items():
            for sub in subs:
                for t in getattr(T, sub, []):
                    sub_of[t.upper()] = sub
                    sec_of[t.upper()] = sector
        _SECTOR_MAP = (sub_of, sec_of)
    return _SECTOR_MAP


def add_sector_columns(df: pd.DataFrame, symbol_col: str = "Symbol") -> pd.DataFrame:
    """Add Subsector + Sector columns via config/tickers.py lookup.
    Tickers outside the universe get 'unclassified'."""
    if symbol_col not in df.columns:
        return df
    sub_of, sec_of = sector_maps()
    syms = df[symbol_col].astype(str).str.upper().str.strip()
    df = df.copy()
    df["Subsector"] = syms.map(sub_of).fillna("unclassified")
    df["Sector"] = syms.map(sec_of).fillna("unclassified")
    return df


def load_frame(path: Path) -> pd.DataFrame:
    """Best-effort CSV -> DataFrame for manifest row counts."""
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def build_manifest(files: list[Path]) -> dict:
    entries = []
    for p in files:
        if not p.exists():
            continue
        entry = {
            "file": str(p.relative_to(DATA_DIR)).replace("\\", "/"),
            "size_bytes": p.stat().st_size,
            "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
        }
        if p.suffix == ".csv":
            entry["rows"] = len(load_frame(p))
        entries.append(entry)
    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "date": date_str(),
        "files": entries,
    }


def write_manifest(out_dir: Path = LATEST_DIR) -> Path:
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = build_manifest(files)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def archive_latest(dest_date: str | None = None) -> Path:
    """Copy outputs/latest/ into outputs/YYYY-MM-DD/ and log to history.jsonl."""
    dest_date = dest_date or date_str()
    dest = ARCHIVE_ROOT / dest_date
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(LATEST_DIR, dest)

    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["archived_to"] = str(dest.relative_to(DATA_DIR)).replace("\\", "/")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"date": dest_date, "archived": manifest["archived_to"],
                            "generated": manifest.get("generated")}) + "\n")
    return dest
