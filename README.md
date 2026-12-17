# Quant-Toolbox

Daily quant data pipeline + market analysis apps. `quant-lab` fetches
market/macro data (Yahoo Finance + RSS), scores fundamentals, builds
sector heat and liquidity panels, and writes a condensed digest to a
**local `Data/` directory** — data is generated locally, never stored
in the package or on GitHub.

## Install

```powershell
pip install git+https://github.com/lacomaofficial/Quant-Toolbox.git
```

Or from a local clone: `pip install -e .` (from the repo root).

## Get the data

```powershell
quant-lab run-daily     # full pipeline (~5-8 min, downloads from Yahoo)
quant-lab status        # where your data lives + how fresh latest/ is
```

Data lands in `./Data` (cwd), `$QUANT_DATA_DIR`, or next to a source
checkout — `quant-lab status` shows which was picked.

## Commands

| Command | What it does |
|---|---|
| `quant-lab run-daily` | Full pipeline: macro briefing → screeners → trends → heat → fundamentals → news → liquidity → digest; archives to `outputs/YYYY-MM-DD/` |
| `quant-lab run-daily --skip news liquidity` | Skip steps by name |
| `quant-lab run-step news` | Run one step (`macro_briefing`, `screen_new_tickers`, `subsector_screeners`, `top_trends`, `subsector_heat`, `fundamentals`, `news`, `liquidity`, `digest`) |
| `quant-lab status` | Data dir + freshness of `outputs/latest/` |
| `quant-lab manifest` | Show resolved paths |
| `quant-lab clear-cache` | Clear local caches |

## Python API

```python
import quant_lab as q

q.run_daily()                     # refresh data locally
q.digest_text()                   # condensed latest state as text
q.fundamentals_metrics([...])     # REAL metrics: P/E, ROE, margins, growth
q.score_fundamentals(daily=True)  # composite scores (secondary view)
q.subsector_heat()                # heat DataFrame
q.liquidity_panel()               # {"regime", "signals", "markdown"}
```

## Output layout (local Data/)

```
Data/
├── outputs/latest/     # always the freshest — read this first (digest.md)
├── outputs/YYYY-MM-DD/ # dated snapshots
├── fundamentals/       # per-ticker fundamentals store
├── reports/            # analyst writeups
└── agent/              # agent playbook
```

## Repo layout

```
Quant-Toolbox/
├── src/quant_lab/       # the installable package
│   ├── pipeline/        # the daily steps + run_daily orchestrator
│   ├── analysis.py      # importable analysis API
│   ├── config/tickers.py# ~36 subsectors / 7 sectors universe
│   ├── yft_max/         # vendored Yahoo helpers (no torch needed)
│   └── cli.py           # quant-lab command
├── apps/                # Gradio apps (external HF Spaces backups)
└── README.md
```

## Related

- [`Time-Series-Models`](https://github.com/lacomaofficial/Transformer-Time-Series-Model) — Deep learning for time series forecasting
- [`YC Hedge Fund`](https://lacomaofficial.github.io) — Research group homepage
