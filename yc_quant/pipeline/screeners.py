"""Step 04 — Yahoo predefined screeners (gainers / losers / active).

Writes ``screeners/screener-*.json``.  Uses only the standard library.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from yc_quant.paths import resolve_workspace

FEEDS = {
    "gainers": ["DAY_GAINERS", "day_gainers"],
    "losers": ["DAY_LOSERS", "day_losers"],
    "active": ["MOST_ACTIVES", "most_actives"],
}

COUNT = 50
YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
}


def fetch_quotes(scr_id: str):
    """Fetch one predefined screener, retrying across Yahoo hosts."""
    last_error = None
    for host in YAHOO_HOSTS:
        url = (
            f"https://{host}/v1/finance/screener/predefined/saved"
            f"?scrIds={scr_id}&count={COUNT}&fmt=json&lang=en-US&region=US"
        )
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = json.loads(response.read().decode("utf-8"))
                result = data.get("finance", {}).get("result") or []
                if result and result[0].get("quotes"):
                    return result[0]["quotes"]
                break
            except Exception as exc:  # noqa: BLE001 - retry next host/attempt
                last_error = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
    if last_error:
        raise last_error
    return None


def main(argv: list[str] | None = None) -> int:
    """Run step 04."""
    parser = argparse.ArgumentParser(description="Fetch Yahoo predefined screeners")
    parser.add_argument("--data-dir", type=Path, default=None, help="Workspace or Data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    args = parser.parse_args(argv)

    workspace = resolve_workspace(args.data_dir)
    out_dir = (args.out or workspace.latest_dir) / "screeners"
    out_dir.mkdir(parents=True, exist_ok=True)
    updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    failures = []

    for key, ids in FEEDS.items():
        quotes = None
        for scr_id in ids:
            try:
                quotes = fetch_quotes(scr_id)
            except Exception as exc:  # noqa: BLE001 - report and try next id
                print(f"[{key}] {scr_id} failed: {exc}", file=sys.stderr)
            if quotes:
                break
        if not quotes:
            failures.append(key)
            continue
        out = out_dir / f"screener-{key}.json"
        out.write_text(
            json.dumps({"updated": updated, "quotes": quotes}, separators=(",", ":")),
            encoding="utf-8",
        )
        print(f"[{key}] wrote {len(quotes)} quotes -> {out.name}")

    if len(failures) == len(FEEDS):
        print(f"All feeds failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    if failures:
        print(f"Partial failures (kept stale data): {', '.join(failures)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

