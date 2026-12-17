"""Download the shared dataset from the GitHub ``data`` branch.

No git required — fetches the branch tarball via HTTPS and extracts
``Data/`` into the local data directory. Works on any machine/agent.
"""

import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

DEFAULT_REPO = "lacomaofficial/Quant-Toolbox"
BRANCH = "data"


def _tarball_url(repo: str, branch: str) -> str:
    return f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{branch}"


def download_data(dest: Path, repo: str = DEFAULT_REPO, branch: str = BRANCH,
                  quiet: bool = False) -> Path:
    """Download the data branch and extract its Data/ tree into ``dest``.

    Returns the directory that now holds the data (``dest`` itself, which
    contains outputs/, reports/, agent/, ...).
    """
    url = _tarball_url(repo, branch)
    if not quiet:
        print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as resp:
        blob = resp.read()
    if not quiet:
        print(f"  {len(blob) / 1e6:.1f} MB — extracting Data/")

    dest = Path(dest).expanduser().resolve()
    staging = dest.parent / f".{dest.name}.quantlab-tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            members = [m for m in tar.getmembers()
                       if m.name.split("/", 1)[-1].startswith("Data/")
                       or "/Data/" in m.name]
            # Strip the top-level "<repo>-<sha>/" prefix so Data/ lands at staging root.
            for m in members:
                parts = m.name.split("/", 1)
                if len(parts) == 2:
                    m.name = parts[1]
                if m.name.startswith("Data/") or m.name == "Data":
                    m.name = m.name[len("Data/"):] if m.name.startswith("Data/") else ""
                    if m.name:
                        try:
                            tar.extract(m, staging, filter="data")
                        except TypeError:  # Python < 3.11.4 has no filter arg
                            tar.extract(m, staging)
        data_root = staging
        # If extraction produced a nested Data dir, use it; else staging IS the data dir.
        nested = staging / "Data"
        if nested.is_dir():
            data_root = nested
        if data_root == staging and not (staging / "outputs").exists():
            # Fallback: repo tarball had no Data/ at all.
            raise RuntimeError(f"No Data/ directory found in {repo}@{branch}")

        # Merge into dest: overwrite files but keep local-only files
        # (e.g. briefings/reports not yet pushed).
        dest.mkdir(parents=True, exist_ok=True)
        for item in data_root.iterdir():
            target = dest / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
        return dest
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
