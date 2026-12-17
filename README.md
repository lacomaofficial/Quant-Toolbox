# Quant-Toolbox

Daily quant data pipeline + market analysis apps. `quant-lab` fetches
market/macro data (Yahoo Finance + RSS), scores fundamentals, builds
sector heat and liquidity panels, and writes a condensed digest to a
**local `Data/` directory** — data is never shipped in the package.

## Install

```powershell
pip install git+https://github.com/lacomaofficial/Quant-Toolbox.git
```

Or from a local clone: `pip install -e .` (from the repo root).

## Get the data

Two ways — pick one:

```powershell
# 1) Download the shared dataset (no git needed; merges into ./Data)
quant-lab pull-data

# 2) Generate fresh data yourself (needs yfinance access)
quant-lab run-daily
```

`quant-lab status` shows where your data lives and how fresh `latest/` is.
Point elsewhere with `QUANT_DATA_DIR=/path/to/Data` or `--dest`.

## Commands

| Command | What it does |
|---|---|
| `quant-lab run-daily` | Full pipeline: macro briefing → screeners → trends → heat → fundamentals → news → liquidity → digest; archives to `outputs/YYYY-MM-DD/` |
| `quant-lab run-daily --skip news liquidity` | Skip steps by name |
| `quant-lab run-step news` | Run one step (`macro_briefing`, `screen_new_tickers`, `subsector_screeners`, `top_trends`, `subsector_heat`, `fundamentals`, `news`, `liquidity`, `digest`) |
| `quant-lab pull-data` | Download the shared dataset from the `data` branch |
| `quant-lab status` | Data dir + freshness of `outputs/latest/` |
| `quant-lab manifest` | Show resolved paths |
| `quant-lab clear-cache` | Clear local caches |

## Output layout (local Data/)

```
Data/
├── outputs/latest/     # always the freshest — read this first (digest.md)
├── outputs/YYYY-MM-DD/ # dated snapshots
├── fundamentals/       # per-ticker fundamentals store
├── reports/            # analyst writeups
└── agent/              # agent playbook (daily_loop.md, persona, rubric)
```

The `data` branch of this repo mirrors `Data/` — GitHub Actions refreshes
it on weekdays (~16:30 ET). `quant-lab pull-data` syncs it down.

## Repo layout

```
Quant-Toolbox/
├── src/quant_lab/       # the installable package
│   ├── pipeline/        # the daily steps + run_daily orchestrator
│   ├── config/tickers.py# ~36 subsectors / 7 sectors universe
│   ├── yft_max/         # vendored Yahoo helpers (no torch needed)
│   └── cli.py           # quant-lab command
├── apps/                # Gradio apps (external HF Spaces backups)
└── .github/workflows/   # CI + scheduled daily pipeline
```

## Related

- [`Time-Series-Models`](https://github.com/lacomaofficial/Transformer-Time-Series-Model) — Deep learning for time series forecasting
- [`YC Hedge Fund`](https://lacomaofficial.github.io) — Research group homepage
