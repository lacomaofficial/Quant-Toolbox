# requirements.txt
# pandas>=2.0.0
# numpy>=1.24.0
# plotly>=5.15.0
# yfinance>=0.2.30
# fredapi>=0.5.1
# pydantic>=2.0.0
# pyarrow>=12.0.0


"""subsector_quality_screener.py — 3/6/12-day momentum + fundamentals + regime context."""
from __future__ import annotations

import json
import logging
import os
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from string import Template
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from fredapi import Fred
from pydantic import BaseModel

ssl._create_default_https_context = ssl._create_unverified_context

# ============================================================================
# CONFIG
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

FRED_API_KEY = os.environ.get("FRED_API_KEY", "23f3511b0ca43918ccd503ef64cb844e")

PRICE_FETCH_DAYS = 90
REGIME_FETCH_START = "2023-01-01"

ALL_WINDOWS = (3, 6, 12)
PRIMARY_PULSE = 6

BREADTH_BROAD = 0.60
LOO_DOMINANCE = 0.35
MIN_MEMBERS = 2
EPS = 1e-9

PULSE_ROW_PX = 46
PULSE_BASE_PX = 150
COLOR_3D = "#f5f0e8"
COLOR_12D = "#6366f1"

CACHE_DIR = Path("cache")
DASHBOARD_PATH = Path("subsector_screener.html")
CSV_PATH = Path("subsector_screener.csv")

THEME = {
    "bg": "#0d1117", "card": "#161b22", "text": "#e6edf3",
    "muted": "#8b949e", "grid": "#21262d", "up": "#3fbf7f", "down": "#e05252",
    "warn": "#e8a33d", "info": "#4c9be8",
    "blue": "#4c9be8", "red": "#e05252",
}

# ============================================================================
# SUBSECTOR UNIVERSE & SECTOR MAPPING
# ============================================================================
SUBSECTORS: dict[str, list[str]] = {
    "semiconductors":       ["NVDA", "AMD", "AVGO", "MRVL", "TSM", "KLAC", "TXN", "QCOM"],
    "semi_equipment":       ["ASML", "AMAT", "LRCX", "TER", "ENTG", "KLIC"],
    "hyperscalers":         ["MSFT", "GOOGL", "AMZN", "META"],
    "ai_infrastructure":    ["ANET", "HPE", "SMCI", "VRT", "POWL", "ETN", "GEV"],
    "software_apps":        ["CRM", "NOW", "ADBE", "WDAY", "TEAM", "MANH", "TYL", "FICO"],
    "software_infra":       ["ORCL", "SNOW", "DDOG", "MDB", "NET", "PLTR"],
    "cybersecurity":        ["CRWD", "ZS", "OKTA", "S", "PANW"],
    "tech_hardware":        ["AAPL", "DELL", "HPQ", "NTAP", "STX", "WDC"],
    "defense_primes":       ["LMT", "RTX", "NOC", "GD", "LHX"],
    "defense_autonomy":     ["KTOS", "AVAV", "AXON", "TXT"],
    "oil_e_and_p":          ["FANG", "CVX", "DVN", "XOM", "OXY", "COP"],
    "refiners":             ["VLO", "MPC", "PSX", "DINO"],
    "oilfield_services":    ["SLB", "HAL", "BKR", "FTI"],
    "tankers":              ["DHT", "STNG", "TNK", "FRO", "INSW"],
    "gold_miners":          ["FNV", "WPM", "RGLD", "NEM", "GOLD", "AEM"],
    "base_metals":          ["FCX", "SCCO", "TECK", "MP"],
    "chemicals":            ["LIN", "APD", "SHW", "DD", "DOW"],
    "healthcare_mega":      ["LLY", "JNJ", "ABBV", "MRK", "PFE", "ABT"],
    "biopharma":            ["AMGN", "REGN", "ARGX", "GILD", "VRTX", "BIIB"],
    "medtech":              ["MDT", "ZBH", "PODD", "GEHC", "ISRG", "BSX"],
    "managed_care":         ["UNH", "ELV", "CI", "HUM", "MOH", "CNC"],
    "hospitals":            ["HCA", "THC", "UHS", "EHC"],
    "pharma_distribution":  ["MCK", "COR", "CAH", "HSIC"],
    "consumer_staples":     ["WMT", "COST", "PG", "KO", "PEP", "CL"],
    "consumer_disc":        ["HD", "LOW", "MCD", "NKE", "TJX", "TGT"],
    "autos_ev":             ["TSLA", "GM", "F", "RIVN"],
    "banks":                ["JPM", "BAC", "C", "WFC", "GS", "MS"],
    "payments_fintech":     ["V", "MA", "AXP", "PYPL"],
    "insurance_diversified":["BRK-B", "PGR", "ALL", "CB"],
    "utilities":            ["NEE", "DUK", "SO", "D", "AEP", "XEL"],
    "reits_diversified":    ["PLD", "O", "SPG", "VICI", "PSA"],
    "homebuilders":         ["DHI", "LEN", "PHM", "NVR", "TOL"],
    "industrials":          ["CAT", "DE", "HON", "EMR", "PH", "GWW"],
    "transports_rail":      ["UNP", "CSX", "NSC", "CP", "CNI"],
    "airlines":             ["DAL", "UAL", "LUV", "AAL", "ALK"],
    "it_services_gov":      ["BAH", "CACI", "LDOS", "SAIC", "KBR"],
}
ALL_TICKERS = sorted({t for lst in SUBSECTORS.values() for t in lst})

SECTOR_MAPPING: dict[str, list[str]] = {
    "Technology": [
        "semiconductors", "semi_equipment", "hyperscalers", "ai_infrastructure",
        "software_apps", "software_infra", "cybersecurity", "tech_hardware"
    ],
    "Healthcare": [
        "healthcare_mega", "biopharma", "medtech", "managed_care",
        "hospitals", "pharma_distribution"
    ],
    "Financials": [
        "banks", "payments_fintech", "insurance_diversified"
    ],
    "Industrials & Defense": [
        "defense_primes", "defense_autonomy", "industrials",
        "transports_rail", "airlines", "it_services_gov"
    ],
    "Energy & Materials": [
        "oil_e_and_p", "refiners", "oilfield_services", "tankers",
        "gold_miners", "base_metals", "chemicals"
    ],
    "Consumer": [
        "consumer_staples", "consumer_disc", "autos_ev"
    ],
    "Real Estate & Utilities": [
        "utilities", "reits_diversified", "homebuilders"
    ],
}
SUBSECTOR_TO_SECTOR: dict[str, str] = {
    sub: sec for sec, subs in SECTOR_MAPPING.items() for sub in subs
}
SECTOR_ORDER: list[str] = list(SECTOR_MAPPING.keys())

# ============================================================================
# REGIME CONFIG
# ============================================================================
REGIMES = ["Resilient", "Fiscal Dominance", "Stagflation", "Risk-Off"]

REGIME_KEY_MAP = {
    "Resilient":         "resilient",
    "Fiscal Dominance":  "fiscal_dominance",
    "Stagflation":       "stagflation",
    "Risk-Off":          "risk_off",
}
REGIME_SHORT = {
    "Resilient":         "Resilient",
    "Fiscal Dominance":  "Fiscal",
    "Stagflation":       "Stagflation",
    "Risk-Off":          "Risk-Off",
}
REGIME_DESCRIPTIONS = {
    "Resilient":         "Growth resilient, credit healthy — capex boom",
    "Fiscal Dominance":  "High rates + gold bid, debt fears → hard assets/defense",
    "Stagflation":       "CPI sticky, USD firm, Fed tight → value/energy/financials",
    "Risk-Off":          "VIX up, credit wider, Cu-Au down → defensives",
}
REGIME_COLORS = {
    "Resilient":         "#4c9be8",
    "Fiscal Dominance":  "#e8a33d",
    "Stagflation":       "#3fbf7f",
    "Risk-Off":          "#e05252",
}
EVIDENCE_TERMS = {
    "Resilient": 2.0, "Fiscal Dominance": 3.0,
    "Stagflation": 2.0, "Risk-Off": 3.0,
}
DOMINANCE_MARGIN_PP = 8.0
EVIDENCE_TEMP = 2.0

REGIME_FIT: dict[str, set[str]] = {
    "semiconductors":       {"Resilient"},
    "semi_equipment":       {"Resilient"},
    "hyperscalers":         {"Resilient"},
    "ai_infrastructure":    {"Resilient"},
    "software_infra":       {"Resilient"},
    "software_apps":        {"Resilient"},
    "cybersecurity":        {"Resilient"},
    "oil_e_and_p":          {"Fiscal Dominance", "Stagflation"},
    "refiners":             {"Fiscal Dominance", "Stagflation"},
    "oilfield_services":    {"Fiscal Dominance", "Stagflation"},
    "gold_miners":          {"Fiscal Dominance"},
    "base_metals":          {"Fiscal Dominance"},
    "chemicals":            {"Fiscal Dominance"},
    "defense_primes":       {"Fiscal Dominance"},
    "industrials":          {"Fiscal Dominance"},
    "transports_rail":      {"Fiscal Dominance", "Stagflation"},
    "banks":                {"Stagflation"},
    "insurance_diversified":{"Stagflation"},
    "payments_fintech":     {"Stagflation"},
    "managed_care":         {"Stagflation", "Risk-Off"},
    "healthcare_mega":      {"Stagflation", "Risk-Off"},
    "biopharma":            {"Stagflation", "Risk-Off"},
    "consumer_staples":     {"Stagflation", "Risk-Off"},
    "tech_hardware":        {"Stagflation"},
    "medtech":              {"Stagflation"},
    "defense_autonomy":     {"Risk-Off"},
    "hospitals":            {"Risk-Off"},
    "pharma_distribution":  {"Risk-Off"},
    "utilities":            {"Risk-Off"},
    "reits_diversified":    {"Risk-Off"},
    "homebuilders":         {"Risk-Off"},
    "tankers":              set(),
    "airlines":             set(),
    "autos_ev":             set(),
    "consumer_disc":        set(),
    "it_services_gov":      {"Fiscal Dominance"},
}

# ============================================================================
# MACRO STRIP
# ============================================================================
MACRO_STRIP = [
    ("10Y yield",  None,          "yield_10y",  "%",   3.0, 4.2,  True,  "high = restrictive"),
    ("CPI YoY",    None,          "cpi_yoy",    "%",   2.5, 3.5,  True,  "high = sticky inflation"),
    ("VIX",        None,          "vix",        "",    15,  22,   True,  "high = stress"),
    ("VIX chg",    "vix_3d",      "vix_12d",    "%",   0,   9.0,  True,  "spiking = risk-off"),
    ("USD chg",    "dollar_3d",   "dollar_12d", "%",   0,   1.8,  True,  "strong = tighter FCI"),
    ("Gold chg",   "gold_3d",     "gold_12d",   "%",   0,   3.0,  True,  "bid = fiscal worry"),
    ("HYG/LQD chg","credit_3d",   "credit_12d", "%",   0,  -1.8,  False, "negative = stress"),
    ("Copper chg", "copper_3d",   "copper_12d", "%",   0,  -3.0,  False, "negative = growth fear"),
]
LEVEL_KEYS = {"yield_10y", "cpi_yoy", "vix"}

# ============================================================================
# PYDANTIC MODELS
# ============================================================================
class RegimeProbabilities(BaseModel):
    resilient: float
    fiscal_dominance: float
    stagflation: float
    risk_off: float

    @property
    def dominant(self) -> str:
        inv = {v: k for k, v in REGIME_KEY_MAP.items()}
        dump = self.model_dump()
        return inv[max(dump, key=dump.get)]


class SubsectorSnapshot(BaseModel):
    sector: str = "Other"
    subsector: str
    n_members: int
    ret_3d: Optional[float] = None
    ret_6d: Optional[float] = None
    ret_12d: Optional[float] = None
    breadth: float
    leader: str
    leader_ret_primary: float
    single_name_driven: bool = False
    aligned_up: bool = False
    aligned_down: bool = False
    median_pe: Optional[float] = None
    earnings_growth_yoy: Optional[float] = None
    revenue_growth_yoy: Optional[float] = None
    regime_fit: bool = False
    fit_regimes: list[str] = []
    quality_score: float = 0.0
    quality_label: str = ""
    is_quality_momentum: bool = False

# ============================================================================
# DATA FETCHERS
# ============================================================================
def fetch_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch daily close prices for a list of tickers in chunks."""
    frames: list[pd.DataFrame] = []
    chunk_size = 25
    total = (len(tickers) + chunk_size - 1) // chunk_size
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        logger.info("Fetching prices chunk %d/%d", i // chunk_size + 1, total)
        try:
            raw = yf.download(chunk, start=start, end=end, progress=False,
                              auto_adjust=True, threads=True)
        except Exception as exc:
            logger.warning("Chunk download failed: %s", exc)
            continue
        if raw.empty:
            continue
        close = (raw["Close"] if isinstance(raw.columns, pd.MultiIndex)
                 else raw[["Close"]].rename(columns={"Close": chunk[0]}))
        frames.append(close.ffill())
    if not frames:
        raise ValueError("Price panel empty")
    combined = pd.concat(frames, axis=1)
    return combined.loc[:, ~combined.columns.duplicated()]


def _fetch_one_fundamental(ticker: str) -> dict:
    """Fetch fundamental metrics for a single ticker."""
    try:
        info = yf.Ticker(ticker).info
        q = info.get("earningsQuarterlyGrowth")
        r = info.get("revenueGrowth")
        pe = info.get("forwardPE")
        return {
            "ticker": ticker,
            "pe": pe if pe is not None and pe > 0 else np.nan,
            "earnings_growth": q * 100 if q is not None else np.nan,
            "revenue_growth": r * 100 if r is not None else np.nan,
        }
    except Exception:
        return {"ticker": ticker, "pe": np.nan, "earnings_growth": np.nan, "revenue_growth": np.nan}


def fetch_fundamentals(tickers: list[str]) -> pd.DataFrame:
    """Fetch fundamental metrics for a list of tickers concurrently."""
    logger.info("Fetching fundamentals for %d tickers (parallel)...", len(tickers))
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_fetch_one_fundamental, tickers))
    return pd.DataFrame(rows)


def fetch_fred_daily(fred: Fred, series_id: str, start: str, end: str) -> pd.Series:
    """Fetch daily FRED series and forward-fill to business days."""
    s = fred.get_series(series_id, observation_start=start, observation_end=end).dropna()
    grid = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="B")
    cal = pd.date_range(s.index.min(), grid[-1], freq="D")
    return s.reindex(cal).ffill().shift(1).reindex(grid).ffill()


def fetch_fred_monthly(fred: Fred, series_id: str, grid: pd.DatetimeIndex) -> pd.Series:
    """Fetch monthly FRED series using realtime vintages to avoid look-ahead bias."""
    df = fred.get_series_all_releases(series_id).dropna(subset=["value"]).sort_values(["realtime_start", "date"])
    if df.empty:
        raise ValueError(f"{series_id}: no vintage data")
    known: dict = {}
    vdates, vvals = [], []
    for rt, grp in df.groupby("realtime_start", sort=True):
        known.update(zip(grp["date"], grp["value"]))
        vdates.append(rt)
        vvals.append(known[max(known)])
    vint = pd.Series(vvals, index=pd.DatetimeIndex(vdates)).sort_index()
    as_of = grid - pd.Timedelta(days=1)
    out = vint.reindex(vint.index.union(as_of)).ffill().reindex(as_of)
    return pd.Series(out.to_numpy(), index=grid).ffill()


def fetch_fred_panel(start: str, end: str) -> pd.DataFrame:
    """Fetch and cache core FRED macro indicators."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"fred_pulse_{start}_{end}.parquet"
    if cache.exists():
        logger.info("FRED cache hit: %s", cache)
        return pd.read_parquet(cache)
    if not FRED_API_KEY:
        raise ValueError("FRED_API_KEY is not set. Add it to the Space/App environment variables.")
    fred = Fred(api_key=FRED_API_KEY)
    grid = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="B")
    frames = []
    for sid, name in {"DGS10": "treasury_10y", "CPIAUCSL": "cpi"}.items():
        logger.info("Fetching FRED series: %s", sid)
        s = fetch_fred_daily(fred, sid, start, end) if sid == "DGS10" else fetch_fred_monthly(fred, sid, grid)
        frames.append(s.rename(name))
    panel = pd.concat(frames, axis=1).ffill()
    panel.to_parquet(cache)
    return panel

# ============================================================================
# REGIME CONTEXT
# ============================================================================
def score_above(val: float, low: float, high: float) -> float:
    """Score a value based on how far above a low threshold it is."""
    if pd.isna(val):
        return 0.0
    return float(np.clip((val - low) / (high - low), 0.0, 1.0))


def score_below(val: float, high: float, low: float) -> float:
    """Score a value based on how far below a high threshold it is."""
    if pd.isna(val):
        return 0.0
    return float(np.clip((high - val) / (high - low), 0.0, 1.0))


def yoy_percent(series: pd.Series) -> pd.Series:
    """Calculate year-over-year percentage change safely."""
    s = series.ffill()
    if len(s) < 2:
        return pd.Series(np.nan, index=s.index)
    try:
        target_index = s.index - pd.DateOffset(years=1)
        lag_vals = s.reindex(target_index, method="ffill").to_numpy()
    except Exception:
        freq_days = (s.index[-1] - s.index[0]).days / max(len(s) - 1, 1)
        lag_vals = (s.shift(12) if freq_days > 20 else s.shift(252)).ffill().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = s.to_numpy() / lag_vals
    out = (ratio - 1.0) * 100.0
    out[~np.isfinite(out)] = np.nan
    return pd.Series(out, index=s.index)


def compute_macro_state(yf_close: pd.DataFrame, fred_close: pd.DataFrame) -> pd.DataFrame:
    """Compute derived macro state variables from price and FRED data."""
    m = fred_close.ffill()
    y = yf_close.reindex(m.index).ffill()
    state = pd.DataFrame(index=m.index)
    if "VIX" in y.columns:
        state["vix"] = y["VIX"]
        state["vix_3d"] = y["VIX"].pct_change(3) * 100
        state["vix_12d"] = y["VIX"].pct_change(12) * 100
    if "treasury_10y" in m.columns:
        state["yield_10y"] = m["treasury_10y"]
    if "cpi" in m.columns:
        state["cpi_yoy"] = yoy_percent(m["cpi"])
    if "UUP" in y.columns:
        state["dollar_3d"] = y["UUP"].pct_change(3) * 100
        state["dollar_12d"] = y["UUP"].pct_change(12) * 100
    if "GLD" in y.columns:
        state["gold_3d"] = y["GLD"].pct_change(3) * 100
        state["gold_12d"] = y["GLD"].pct_change(12) * 100
    if "HYG" in y.columns and "LQD" in y.columns:
        ratio = y["HYG"] / y["LQD"]
        state["credit_3d"] = ratio.pct_change(3) * 100
        state["credit_12d"] = ratio.pct_change(12) * 100
    if "COPPER" in y.columns:
        state["copper_3d"] = y["COPPER"].pct_change(3) * 100
        state["copper_12d"] = y["COPPER"].pct_change(12) * 100
    return state


def calculate_regime_evidence(row: pd.Series) -> dict[str, float]:
    """Calculate raw evidence scores for each macro regime."""
    ev = {r: 0.0 for r in REGIMES}
    yld     = row.get("yield_10y", np.nan)
    credit  = row.get("credit_12d", np.nan)
    gold    = row.get("gold_12d", np.nan)
    cpi     = row.get("cpi_yoy", np.nan)
    dollar  = row.get("dollar_12d", np.nan)
    vix     = row.get("vix", np.nan)
    vix_12  = row.get("vix_12d", np.nan)
    copper  = row.get("copper_12d", np.nan)

    ev["Resilient"]        += score_above(yld, 3.5, 4.5) + score_above(credit, -0.6, 1.2)
    ev["Fiscal Dominance"] += score_above(yld, 3.5, 4.5) + score_above(gold, 0.0, 3.0)
    ev["Stagflation"]      += score_above(cpi, 2.0, 4.0) + score_above(dollar, 0.0, 1.8)
    ev["Risk-Off"]         += max(score_above(vix, 15.0, 25.0), score_above(vix_12, 0.0, 9.0))
    ev["Risk-Off"]         += score_below(credit, 0.0, -1.8)
    cu_minus_au = copper - gold if not (pd.isna(copper) or pd.isna(gold)) else np.nan
    ev["Risk-Off"]         += score_below(cu_minus_au, 0.0, -4.8)
    return ev


def softmax(scores: dict[str, float]) -> dict[str, float]:
    """Apply temperature-scaled softmax to normalize evidence scores to probabilities."""
    norm = {k: EVIDENCE_TEMP * v / EVIDENCE_TERMS[k] for k, v in scores.items()}
    m = max(norm.values())
    exp = {k: float(np.exp(v - m)) for k, v in norm.items()}
    tot = sum(exp.values())
    return {k: v / tot for k, v in exp.items()}


def regime_context() -> tuple[RegimeProbabilities, list[str], pd.Series]:
    """Determine current macro regime probabilities and active regimes."""
    end = datetime.today().strftime("%Y-%m-%d")
    fred_close = fetch_fred_panel(REGIME_FETCH_START, end)

    raw = yf.download(list({"UUP": "UUP", "VIX": "^VIX", "GLD": "GLD",
                            "HYG": "HYG", "LQD": "LQD", "COPPER": "HG=F"}.values()),
                      start=REGIME_FETCH_START, end=end,
                      progress=False, auto_adjust=True, threads=False)
    if raw.empty:
        raise ValueError("Macro proxy panel empty")
    yf_close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    yf_close = yf_close.rename(columns={"UUP": "UUP", "^VIX": "VIX", "GLD": "GLD",
                                         "HYG": "HYG", "LQD": "LQD", "HG=F": "COPPER"})

    state = compute_macro_state(yf_close, fred_close)
    if state.empty:
        raise ValueError("Macro state is empty")

    last = state.iloc[-1]
    if last.isna().any():
        complete = state.dropna()
        if complete.empty:
            raise ValueError("No complete macro row found in state")
        stale_days = (state.index[-1] - complete.index[-1]).days
        logger.warning("Today's macro row incomplete; using %s (%d days stale)",
                       complete.index[-1].date(), stale_days)
        last = complete.iloc[-1]

    probs_dict = softmax(calculate_regime_evidence(last))
    probs = RegimeProbabilities(**{REGIME_KEY_MAP[k]: float(v) for k, v in probs_dict.items()})

    dump = probs.model_dump()
    order = sorted(dump, key=dump.get, reverse=True)
    margin = (dump[order[0]] - dump[order[1]]) * 100
    inv = {v: k for k, v in REGIME_KEY_MAP.items()}
    active = [inv[k] for k in (order[:1] if margin >= DOMINANCE_MARGIN_PP else order[:2])]
    return probs, active, last

# ============================================================================
# ANALYTICS
# ============================================================================
def window_returns(closes: pd.DataFrame, window: int) -> pd.Series:
    """Calculate percentage returns over a specific rolling window."""
    if len(closes) <= window:
        return pd.Series(np.nan, index=closes.columns)
    p0 = closes.iloc[-1 - window].to_numpy(dtype=np.float64)
    p1 = closes.iloc[-1].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = p1 / p0 - 1.0
    rets[~np.isfinite(rets)] = np.nan
    return pd.Series(rets, index=closes.columns)


def is_single_name_driven(rets: np.ndarray) -> bool:
    """Check if a sector's return is disproportionately driven by a single stock."""
    valid = rets[np.isfinite(rets)]
    if len(valid) < MIN_MEMBERS:
        return False
    pooled = float(np.mean(valid))
    if abs(pooled) < EPS:
        return False
    for i in range(len(valid)):
        without = float(np.mean(np.delete(valid, i)))
        if abs(without) > EPS and np.sign(without) != np.sign(pooled):
            return True
        if abs(without) < (1.0 - LOO_DOMINANCE) * abs(pooled):
            return True
    return False


def quality_momentum_score(ret_3d: Optional[float], ret_6d: Optional[float], ret_12d: Optional[float],
                           breadth: float, single_driven: bool, earn_g: Optional[float],
                           rev_g: Optional[float], regime_fit: bool) -> tuple[float, str]:
    """Calculate a composite quality/momentum score and assign a trend label."""
    score = 0.0

    if ret_3d is not None:
        score += float(np.clip(ret_3d / 5.0, -1, 1)) * 10
    if ret_6d is not None:
        score += float(np.clip(ret_6d / 8.0, -1, 1)) * 14
    if ret_12d is not None:
        score += float(np.clip(ret_12d / 10.0, -1, 1)) * 16

    if ret_12d is not None:
        if ret_12d > 0:
            score += 20
        elif ret_12d < 0:
            score -= 10

    score += float(np.clip((breadth - 0.4) / 0.6, 0, 1)) * 12

    if not single_driven:
        score += 8

    if earn_g is not None and earn_g > 0:
        score += float(np.clip(earn_g / 15.0, 0, 1)) * 9
    if rev_g is not None and rev_g > 0:
        score += float(np.clip(rev_g / 15.0, 0, 1)) * 6

    if regime_fit:
        score += 5

    score = float(np.clip(score, 0, 100))

    pos_3 = ret_3d is not None and ret_3d > 0
    pos_6 = ret_6d is not None and ret_6d > 0
    pos_12 = ret_12d is not None and ret_12d > 0
    neg_12 = ret_12d is not None and ret_12d < 0

    if pos_3 and pos_6 and pos_12:
        label = "sustained"
    elif pos_3 and pos_6 and neg_12:
        label = "bounce"
    elif pos_12 and not pos_6:
        label = "fading"
    elif not pos_3 and not pos_6 and not pos_12:
        label = "downtrend"
    else:
        label = "mixed"

    return round(score, 1), label


def build_snapshots(closes: pd.DataFrame, fundamentals: pd.DataFrame, active: list[str]) -> pd.DataFrame:
    """Build point-in-time snapshot metrics for all defined subsectors."""
    rows = []
    for name, members in SUBSECTORS.items():
        valid_members = [t for t in members if t in closes.columns]
        if not valid_members:
            continue
        sub_closes = closes[valid_members]

        r_by_window: dict[int, Optional[float]] = {}
        for w in ALL_WINDOWS:
            rw = window_returns(sub_closes, w).dropna()
            r_by_window[w] = float(rw.mean()) if not rw.empty else None

        r_primary = window_returns(sub_closes, PRIMARY_PULSE).dropna()
        if r_primary.empty:
            continue

        def pct(x: Optional[float]) -> Optional[float]:
            return round(x * 100, 2) if x is not None else None

        rets = {w: pct(r_by_window[w]) for w in ALL_WINDOWS}

        sub_fund = fundamentals[fundamentals["ticker"].isin(valid_members)]
        med_pe = sub_fund["pe"].median() if not sub_fund["pe"].isna().all() else None
        earn_g = sub_fund["earnings_growth"].mean() if not sub_fund["earnings_growth"].isna().all() else None
        rev_g = sub_fund["revenue_growth"].mean() if not sub_fund["revenue_growth"].isna().all() else None
        med_pe_val = round(med_pe, 1) if pd.notna(med_pe) else None
        earn_g_val = round(earn_g, 1) if pd.notna(earn_g) else None
        rev_g_val = round(rev_g, 1) if pd.notna(rev_g) else None

        breadth = float((r_primary > 0).mean())
        single_driven = is_single_name_driven(r_primary.to_numpy())

        all_pos = all(rets[w] is not None and rets[w] > 0 for w in ALL_WINDOWS)
        all_neg = all(rets[w] is not None and rets[w] < 0 for w in ALL_WINDOWS)

        fit_regimes = sorted(set(REGIME_FIT.get(name, set())) & set(active))
        regime_fit = bool(fit_regimes)
        sector = SUBSECTOR_TO_SECTOR.get(name, "Other")

        qscore, qlabel = quality_momentum_score(
            rets[3], rets[6], rets[12],
            breadth, single_driven, earn_g_val, rev_g_val, regime_fit,
        )

        rows.append(SubsectorSnapshot(
            sector=sector,
            subsector=name, n_members=len(r_primary),
            ret_3d=rets[3], ret_6d=rets[6], ret_12d=rets[12],
            breadth=round(breadth, 2),
            leader=str(r_primary.idxmax()),
            leader_ret_primary=round(float(r_primary.max()) * 100, 2),
            single_name_driven=single_driven,
            aligned_up=all_pos, aligned_down=all_neg,
            median_pe=med_pe_val, earnings_growth_yoy=earn_g_val,
            revenue_growth_yoy=rev_g_val,
            regime_fit=regime_fit, fit_regimes=fit_regimes,
            quality_score=qscore, quality_label=qlabel,
        ))

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([r.model_dump() for r in rows])
    df = df.sort_values("ret_6d", ascending=False, na_position="last").reset_index(drop=True)

    df["is_quality_momentum"] = (
        (df["quality_label"] == "sustained") & (df["quality_score"] >= 55)
    )
    return df

# ============================================================================
# DASHBOARD HELPERS
# ============================================================================
def _fmt(v: Optional[float], spec: str = ".1f", dash: str = "—") -> str:
    """Format a float safely with a fallback dash."""
    return dash if v is None or pd.isna(v) else format(float(v), spec)


def _ret(v: Optional[float]) -> str:
    """Format return percentages with explicit signs."""
    return "—" if v is None or pd.isna(v) else f"{float(v):+.1f}"


def heat_style(val: Optional[float]) -> str:
    """Return inline CSS styling for heatmap cells based on value magnitude."""
    if val is None or pd.isna(val):
        return "background:#0d1117;color:#4a5560"
    v = float(val)
    if v >= 10:   return "background:rgba(63,191,127,0.70);color:#fff;font-weight:600"
    if v >= 5:    return "background:rgba(63,191,127,0.45);color:#fff"
    if v >= 2:    return "background:rgba(63,191,127,0.25);color:#e6edf3"
    if v >= 0:    return "background:rgba(63,191,127,0.12);color:#e6edf3"
    if v >= -2:   return "background:rgba(224,82,82,0.12);color:#e6edf3"
    if v >= -5:   return "background:rgba(224,82,82,0.25);color:#e6edf3"
    if v >= -10:  return "background:rgba(224,82,82,0.45);color:#fff"
    return "background:rgba(224,82,82,0.70);color:#fff;font-weight:600"


def label_tag(label: str) -> str:
    """Generate HTML span for momentum label tags."""
    if not label:
        return "—"
    cls = {
        "sustained": "lbl-sustained",
        "bounce":    "lbl-bounce",
        "fading":    "lbl-fading",
        "downtrend": "lbl-downtrend",
        "mixed":     "lbl-mixed",
    }.get(label, "")
    return f"<span class='lbl {cls}'>{label}</span>"

# ============================================================================
# PLOTS
# ============================================================================
def base_layout(title: str, height: int) -> go.Layout:
    """Generate standard dark-themed Plotly layout."""
    return go.Layout(
        title=dict(text=title, font=dict(size=14, color=THEME["text"]), x=0.02, xanchor="left"),
        template="plotly_dark", height=height,
        paper_bgcolor=THEME["card"], plot_bgcolor=THEME["card"],
        font=dict(color=THEME["text"], family="Inter, Segoe UI, Arial, sans-serif", size=12),
        margin=dict(l=170, r=90, t=50, b=45),
        xaxis=dict(gridcolor=THEME["grid"], zerolinecolor=THEME["grid"]),
        yaxis=dict(gridcolor=THEME["grid"], zerolinecolor=THEME["grid"]),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom",
                    y=1.02, xanchor="right", x=1),
    )


def plot_sector_pulse(df: pd.DataFrame, sector: str) -> go.Figure:
    """Compact grouped horizontal bar chart of 3d vs 12d returns for one sector's subsectors."""
    sub = df[df["sector"] == sector].copy()
    if sub.empty:
        fig = go.Figure(layout=base_layout(f"{sector} — Pulse", 300))
        fig.add_annotation(text="No data", showarrow=False, font=dict(color=THEME["muted"]))
        return fig

    sub = sub.sort_values("ret_6d", ascending=True, na_position="first")
    height = len(sub) * PULSE_ROW_PX + PULSE_BASE_PX

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=sub["subsector"].tolist(), x=sub["ret_3d"].tolist(), name="3d",
        orientation="h", marker_color=COLOR_3D,
        hovertemplate="<b>%{y}</b><br>3d: %{x:.2f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=sub["subsector"].tolist(), x=sub["ret_12d"].tolist(), name="12d",
        orientation="h", marker_color=COLOR_12D,
        hovertemplate="<b>%{y}</b><br>12d: %{x:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"{sector} — Pulse (3d vs 12d)",
                   font=dict(size=14, color=THEME["text"]), x=0.02, xanchor="left"),
        template="plotly_dark", height=height,
        paper_bgcolor=THEME["card"], plot_bgcolor=THEME["card"],
        font=dict(color=THEME["text"], family="Inter, Segoe UI, Arial, sans-serif", size=12),
        margin=dict(l=160, r=40, t=60, b=40),
        barmode="group",
        xaxis=dict(gridcolor=THEME["grid"], zerolinecolor=THEME["grid"], title="pooled return (%)"),
        yaxis=dict(showgrid=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom",
                    y=1.02, xanchor="right", x=1),
    )
    fig.add_vline(x=0.0, line_dash="dot", line_color=THEME["muted"], opacity=0.4)
    return fig


def plot_regime_donut(probs: RegimeProbabilities) -> go.Figure:
    """Generate a donut chart showing regime probability distribution."""
    dump = probs.model_dump()
    labels = list(REGIME_KEY_MAP.keys())
    values = [dump[REGIME_KEY_MAP[r]] * 100.0 for r in labels]
    fig = go.Figure(layout=base_layout("Regime", 320))
    fig.add_trace(go.Pie(
        labels=labels, values=values, hole=0.62, sort=False,
        marker=dict(colors=[REGIME_COLORS[r] for r in labels],
                    line=dict(color=THEME["card"], width=2)),
        textinfo="percent", textfont=dict(size=12),
        hovertemplate="<b>%{label}</b><br>%{value:.1f}%<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>{probs.dominant}</b><br>{max(dump.values()) * 100:.0f}%",
                       showarrow=False, font=dict(size=13, color=THEME["text"]))
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def plot_returns_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of 3d/6d/12d pooled returns across subsectors."""
    if df.empty:
        return go.Figure(layout=base_layout("Returns Heatmap", 360))

    d = df.copy()
    sector_ranks = {s: i for i, s in enumerate(SECTOR_ORDER)}
    d["sector_rank"] = d["sector"].map(sector_ranks).fillna(len(SECTOR_ORDER))
    d = d.sort_values(["sector_rank", "quality_score"], ascending=[True, False]).reset_index(drop=True)

    windows = [f"ret_{w}d" for w in ALL_WINDOWS]
    z = d[windows].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y_labels = (d["sector"].astype(str) + " / " + d["subsector"].astype(str)).tolist()

    fig = go.Figure(go.Heatmap(
        z=z,
        x=[f"{w}d" for w in ALL_WINDOWS],
        y=y_labels,
        colorscale="RdYlGn",
        zmid=0,
        text=np.round(z, 1),
        texttemplate="%{text}%",
        colorbar=dict(title="return %"),
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Subsector Returns Heatmap", font=dict(size=14, color=THEME["text"]), x=0.02, xanchor="left"),
        template="plotly_dark",
        height=max(380, len(d) * 30 + 120),
        paper_bgcolor=THEME["card"], plot_bgcolor=THEME["card"],
        font=dict(color=THEME["text"], family="Inter, Segoe UI, Arial, sans-serif", size=12),
        margin=dict(l=220, r=40, t=50, b=50),
        yaxis=dict(autorange="reversed", gridcolor=THEME["grid"], zerolinecolor=THEME["grid"]),
        xaxis=dict(gridcolor=THEME["grid"], zerolinecolor=THEME["grid"]),
    )
    return fig


def macro_state_table(state: pd.Series) -> pd.DataFrame:
    """Tabular version of the macro strip for Gradio outputs."""
    rows = []
    for label, key_3d, key_12d, unit, _good, _bad, _invert, desc in MACRO_STRIP:
        row = {"Metric": label, "3d": "—", "12d/Level": "—", "Note": desc}
        if key_3d is None:
            v = state.get(key_12d, float("nan")) if key_12d in state.index else float("nan")
            row["12d/Level"] = "—" if pd.isna(v) else f"{float(v):.2f}{unit}"
        else:
            v3 = state.get(key_3d, float("nan")) if key_3d in state.index else float("nan")
            v12 = state.get(key_12d, float("nan")) if key_12d in state.index else float("nan")
            row["3d"] = "—" if pd.isna(v3) else f"{float(v3):+.1f}{unit}"
            row["12d/Level"] = "—" if pd.isna(v12) else f"{float(v12):+.1f}{unit}"
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================
# HTML RENDERERS
# ============================================================================
def render_macro_strip(state: pd.Series) -> str:
    """Render the top macro indicator strip."""
    cells = []
    for label, key_3d, key_12d, unit, good, bad, invert, desc in MACRO_STRIP:

        if key_3d is None:
            v = state.get(key_12d, float("nan")) if key_12d in state.index else float("nan")
            if pd.isna(v):
                color, text = THEME["muted"], "—"
            else:
                if invert:
                    color = THEME["down"] if v >= bad else (THEME["up"] if v <= good else THEME["warn"])
                else:
                    color = THEME["up"] if v >= good else (THEME["down"] if v <= bad else THEME["warn"])
                text = f"{float(v):.2f}{unit}" if unit else f"{float(v):.1f}"
            cells.append(
                f"<div class='macro-cell' title='{desc}'>"
                f"<span class='macro-label'>{label}</span>"
                f"<span class='macro-val' style='color:{color}'>{text}</span>"
                f"</div>"
            )
            continue

        v3  = state.get(key_3d,  float("nan")) if key_3d  in state.index else float("nan")
        v12 = state.get(key_12d, float("nan")) if key_12d in state.index else float("nan")

        def _color(v: float) -> str:
            if pd.isna(v):
                return THEME["muted"]
            if invert:
                return THEME["down"] if v >= bad else (THEME["up"] if v <= good else THEME["warn"])
            return THEME["up"] if v >= good else (THEME["down"] if v <= bad else THEME["warn"])

        c3, c12 = _color(v3), _color(v12)
        t3  = "—" if pd.isna(v3)  else f"{float(v3):+.1f}"
        t12 = "—" if pd.isna(v12) else f"{float(v12):+.1f}"

        cells.append(
            f"<div class='macro-cell' title='{desc}'>"
            f"<span class='macro-label'>{label}</span>"
            f"<span class='macro-val' style='color:{c12}'>{t12}{unit}</span>"
            f"<span class='macro-sub' style='color:{c3}'>3d {t3}{unit}</span>"
            f"</div>"
        )
    return f"<div class='macro-strip'>{''.join(cells)}</div>"


def render_regime_legend() -> str:
    """Render the regime color legend."""
    items = "".join(
        f"<div class='legend-row'><span class='legend-dot' style='background:{REGIME_COLORS[r]}'></span>"
        f"<b>{r}</b> <span class='legend-desc'>— {REGIME_DESCRIPTIONS[r]}</span></div>"
        for r in REGIMES
    )
    return f"<div class='regime-legend'>{items}</div>"


def render_heatmap(df: pd.DataFrame) -> str:
    """Render the multi-window returns heatmap with data-sector attrs for client-side filtering."""
    if df.empty:
        return "<p class='muted'>No data.</p>"

    df_copy = df.copy()
    sector_ranks = {s: i for i, s in enumerate(SECTOR_ORDER)}
    df_copy["sector_rank"] = df_copy["sector"].map(sector_ranks).fillna(len(SECTOR_ORDER))
    d = df_copy.sort_values(["sector_rank", "quality_score"], ascending=[True, False]).reset_index(drop=True)

    head = ("<thead><tr><th style='width:140px'>Sector</th><th>Subsector</th><th>Label</th>"
            "<th>3d</th><th>6d</th><th>12d</th><th>Score</th></tr></thead>")
    body_rows: list[str] = []

    current_sector: Optional[str] = None
    for _, r in d.iterrows():
        if r.sector != current_sector:
            current_sector = r.sector
            body_rows.append(
                f"<tr class='sector-header' data-sector='{current_sector}'>"
                f"<td colspan='7'>{current_sector}</td></tr>"
            )

        cells = [
            "<td></td>",
            f"<td class='tk'>{r.subsector}</td>",
            f"<td>{label_tag(r.quality_label)}</td>",
        ]
        for w in ALL_WINDOWS:
            v = r[f"ret_{w}d"]
            cells.append(f"<td style='{heat_style(v)}'>{_ret(v)}</td>")
        sc = r.quality_score
        sc_style = ("color:#3fbf7f;font-weight:600" if sc >= 70
                    else "color:#e8a33d" if sc >= 50
                    else "color:#8b949e")
        cells.append(f"<td style='{sc_style};font-weight:600'>{sc:.0f}</td>")
        body_rows.append(f"<tr data-sector='{r.sector}'>{''.join(cells)}</tr>")

    return (f"<table class='heatmap compact' id='deep-heatmap'>"
            f"{head}<tbody>{''.join(body_rows)}</tbody></table>")


def render_top_quality(df: pd.DataFrame) -> str:
    """Render the top 5 quality momentum picks table."""
    if df.empty:
        return "<p class='muted'>No data.</p>"
    top = df[df["is_quality_momentum"]].sort_values("quality_score", ascending=False).head(5)
    if top.empty:
        return "<p class='muted'>No sustained-trend quality picks this run — market is in bounce/consolidation mode.</p>"
    head = ("<thead><tr><th>#</th><th>Sector</th><th>Subsector</th><th>Label</th>"
            "<th>3d</th><th>6d</th><th>12d</th>"
            "<th>Breadth</th><th>Score</th><th>Fit</th></tr></thead>")
    rows = []
    for i, (_, r) in enumerate(top.iterrows(), 1):
        fit_str = ", ".join(REGIME_SHORT.get(g, g) for g in r.fit_regimes) or "—"
        rows.append(
            f"<tr>"
            f"<td>{i}</td>"
            f"<td style='color:{THEME['muted']}; font-size:11px;'>{r.sector}</td>"
            f"<td class='tk'>{r.subsector}</td>"
            f"<td>{label_tag(r.quality_label)}</td>"
            f"<td>{_ret(r.ret_3d)}</td>"
            f"<td>{_ret(r.ret_6d)}</td>"
            f"<td>{_ret(r.ret_12d)}</td>"
            f"<td>{r.breadth:.0%}</td>"
            f"<td style='color:#3fbf7f;font-weight:600'>{r.quality_score:.0f}</td>"
            f"<td>{fit_str}</td>"
            f"</tr>"
        )
    return f"<table class='screen top5'>{head}<tbody>{''.join(rows)}</tbody></table>"


def render_sector_pulse(df: pd.DataFrame) -> tuple[str, str]:
    """Build the sector dropdown options and per-sector chart panels for the Market Pulse tab."""
    if df.empty:
        return "", "<p class='muted'>No data.</p>"

    present_set = set(df["sector"].unique())
    present = [s for s in SECTOR_ORDER if s in present_set]
    if "Other" in present_set:
        present.append("Other")
    if not present:
        return "", "<p class='muted'>No data.</p>"

    option_parts: list[str] = []
    panel_parts: list[str] = []
    for i, sector in enumerate(present):
        active = " active" if i == 0 else ""
        selected = " selected" if i == 0 else ""
        option_parts.append(f"<option value='{sector}'{selected}>{sector}</option>")
        fig_html = plot_sector_pulse(df, sector).to_html(full_html=False, include_plotlyjs=False)
        panel_parts.append(
            f"<div class='sector-chart{active}' data-sector='{sector}'>{fig_html}</div>"
        )
    return "".join(option_parts), "".join(panel_parts)


def render_table_sector_options(df: pd.DataFrame) -> str:
    """Build the sector filter dropdown for the Tables tab, defaulting to All sectors."""
    if df.empty:
        return "<option value='all' selected>All sectors</option>"

    present_set = set(df["sector"].unique())
    present = [s for s in SECTOR_ORDER if s in present_set]
    if "Other" in present_set:
        present.append("Other")

    parts = ["<option value='all' selected>All sectors</option>"]
    for s in present:
        parts.append(f"<option value='{s}'>{s}</option>")
    return "".join(parts)


def subsector_detail_json(df: pd.DataFrame) -> str:
    """Serialize the DataFrame to a compact JSON for the interactive selector."""
    records: list[dict] = []
    if df.empty:
        return json.dumps(records)

    d = df.sort_values("quality_score", ascending=False).reset_index(drop=True)

    for _, r in d.iterrows():
        def _n(v: Optional[float]) -> Optional[float]:
            return None if v is None or pd.isna(v) else round(float(v), 2)

        records.append({
            "sector": r.sector,
            "name": r.subsector,
            "n_members": int(r.n_members),
            "label": r.quality_label or "",
            "score": round(float(r.quality_score), 1),
            "ret_3d": _n(r.ret_3d),
            "ret_6d": _n(r.ret_6d),
            "ret_12d": _n(r.ret_12d),
            "breadth": round(float(r.breadth), 2),
            "leader": r.leader,
            "leader_ret": _n(r.leader_ret_primary),
            "pe": _n(r.median_pe),
            "earn": _n(r.earnings_growth_yoy),
            "rev": _n(r.revenue_growth_yoy),
            "fit": list(r.fit_regimes) if isinstance(r.fit_regimes, list) else [],
            "single": bool(r.single_name_driven),
            "aligned_up": bool(r.aligned_up),
            "aligned_down": bool(r.aligned_down),
        })
    return json.dumps(records)

# ============================================================================
# TEMPLATE
# ============================================================================
DASHBOARD_TEMPLATE = Template("""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Subsector Quality Screener</title>
<script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
<style>
 body { background:$bg; color:$text; font-family:Inter,'Segoe UI',Arial,sans-serif;
        margin:0; padding:24px; max-width:1600px; }
 .header { border-bottom:1px solid $grid; padding-bottom:14px; margin-bottom:18px; }
 .header h1 { margin:0; font-size:22px; letter-spacing:2px; }
 .header p { color:$muted; margin:6px 0 0; font-size:13px; }
 .macro-strip { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:18px; }
 .macro-cell { background:$card; border:1px solid $grid; border-radius:6px;
               padding:8px 12px; min-width:120px; display:flex; flex-direction:column; }
 .macro-label { font-size:10px; color:$muted; letter-spacing:0.5px; text-transform:uppercase; }
 .macro-val { font-size:16px; font-weight:600; font-variant-numeric:tabular-nums; margin-top:2px; }
 .macro-sub { font-size:10px; margin-top:-1px; font-variant-numeric:tabular-nums; opacity:0.85; }

 /* Tabs */
 .tabs { display:flex; gap:4px; border-bottom:1px solid $grid; margin-bottom:16px; flex-wrap:wrap; }
 .tab-btn { background:transparent; border:1px solid transparent; border-bottom:none;
            color:$muted; padding:10px 18px; font-size:12px; font-weight:600;
            letter-spacing:0.7px; text-transform:uppercase; cursor:pointer;
            border-radius:6px 6px 0 0; font-family:inherit; transition:background .15s,color .15s; }
 .tab-btn:hover { color:$text; background:rgba(255,255,255,0.04); }
 .tab-btn.active { color:$info; background:$card; border-color:$grid;
                   box-shadow:inset 0 2px 0 $info; }
 .tab-panel { display:none; animation:fadeIn .18s ease-out; }
 .tab-panel.active { display:block; }
 @keyframes fadeIn { from { opacity:0; transform:translateY(3px); } to { opacity:1; transform:none; } }

 /* Sector pulse panels */
 .sector-chart { display:none; }
 .sector-chart.active { display:block; }

 .grid { display:grid; grid-template-columns:2fr 1fr; gap:14px; margin-bottom:14px; }
 .card { background:$card; border:1px solid $grid; border-radius:10px;
         padding:10px 14px; margin-bottom:14px; }
 .card h3 { margin:4px 0 10px; font-size:14px; font-weight:600; letter-spacing:0.5px; }
 .regime-legend { padding:8px 0 0; font-size:11px; color:$muted; line-height:1.8; }
 .legend-row { display:flex; align-items:center; gap:8px; }
 .legend-dot { display:inline-block; width:9px; height:9px; border-radius:2px; flex-shrink:0; }
 .legend-desc { color:$muted; }

 /* Tables */
 table { width:100%; border-collapse:collapse; font-size:13px; }
 table th { color:$muted; text-align:left; padding:8px 10px;
            border-bottom:1px solid $grid; user-select:none; white-space:nowrap; }
 table td { padding:7px 10px; border-bottom:1px solid $grid; font-variant-numeric:tabular-nums; }
 table tr:hover td { background:rgba(255,255,255,0.03); }
 table.top5 th { cursor:default; }
 table.top5 th:first-child { width:30px; }
 .heatmap { font-size:12px; }
 .heatmap th { text-align:center; padding:6px 8px; cursor:default; }
 .heatmap th:first-child, .heatmap th:nth-child(2) { text-align:left; }
 .heatmap td { text-align:center; padding:5px 8px; border:1px solid $grid; }
 .heatmap td:first-child, .heatmap td:nth-child(2) { text-align:left; }
 td.tk { font-weight:600; }

 /* Compact tables in Tables tab */
 table.compact { font-size:12px; }
 table.compact th { padding:5px 8px; }
 table.compact td { padding:4px 8px; }

 .up { color:$up; } .down { color:$down; } .neutral { color:$warn; } .muted { color:$muted; }
 .tag { display:inline-block; padding:1px 6px; border-radius:3px; font-size:11px;
        background:rgba(255,255,255,0.06); margin-right:4px; white-space:nowrap; }
 .tag-warn { background:rgba(232,163,61,0.15); color:$warn; }
 .lbl { display:inline-block; padding:1px 7px; border-radius:3px; font-size:10px;
        font-weight:600; letter-spacing:0.4px; text-transform:uppercase; }
 .lbl-sustained { background:rgba(63,191,127,0.22); color:$up; }
 .lbl-bounce { background:rgba(232,163,61,0.22); color:$warn; }
 .lbl-fading { background:rgba(232,163,61,0.15); color:#c98a30; }
 .lbl-downtrend { background:rgba(224,82,82,0.22); color:$down; }
 .lbl-mixed { background:rgba(139,148,158,0.18); color:$muted; }

 .sector-header td {
   background: rgba(255,255,255,0.04);
   color: $text;
   font-weight: 700;
   font-size: 12px;
   letter-spacing: 0.8px;
   text-transform: uppercase;
   padding: 10px 12px;
   border-bottom: 2px solid $grid;
   border-top: 1px solid $grid;
 }
 .sector-header:hover td { background: rgba(255,255,255,0.04); }

 /* Controls + detail panel */
 .detail-controls { margin-bottom:14px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
 .detail-controls label { color:$muted; font-size:12px; text-transform:uppercase; letter-spacing:0.5px; }
 .detail-controls select {
   background:$card; color:$text; border:1px solid $grid; border-radius:6px;
   padding:9px 14px; font-size:14px; font-family:inherit; min-width:300px; cursor:pointer;
 }
 .detail-controls select:focus { outline:none; border-color:$info; }
 .detail-panel { min-height:220px; }
 .detail-placeholder { color:$muted; font-size:13px; padding:20px 0; }
 .detail-header { display:flex; justify-content:space-between; align-items:center;
                  padding-bottom:12px; border-bottom:1px solid $grid; margin-bottom:16px; }
 .detail-title { font-size:20px; font-weight:600; margin-right:12px; }
 .detail-members { color:$muted; font-size:12px; margin-right:12px; }
 .detail-score { font-size:36px; font-weight:700; font-variant-numeric:tabular-nums; line-height:1; }
 .detail-returns { display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; margin-bottom:20px; }
 .ret-cell { background:rgba(255,255,255,0.02); border:1px solid $grid; border-radius:8px;
             padding:14px 12px; text-align:center; }
 .ret-label { color:$muted; font-size:11px; text-transform:uppercase; letter-spacing:0.6px; margin-bottom:6px; }
 .ret-value { font-size:28px; font-weight:600; font-variant-numeric:tabular-nums; }
 .detail-stats { display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr));
                 gap:12px; margin-bottom:16px; }
 .detail-stats > div { display:flex; flex-direction:column; padding:8px 0; border-bottom:1px solid $grid; }
 .stat-label { color:$muted; font-size:10px; text-transform:uppercase; letter-spacing:0.6px; }
 .stat-val { font-size:15px; font-weight:500; font-variant-numeric:tabular-nums; margin-top:3px; }
 .detail-footer { padding-top:12px; border-top:1px solid $grid; font-size:13px; color:$text; }
 .detail-footer b { color:$muted; font-weight:500; font-size:11px;
                    text-transform:uppercase; letter-spacing:0.5px; margin-right:6px; }

 .footer { color:$muted; font-size:11px; margin-top:14px; line-height:1.7; }
 .footer b { color:$text; }
</style></head><body>

<div class="header">
  <h1>SUBSECTOR QUALITY SCREENER</h1>
  <p>3/6/12-day momentum + fundamentals + regime context · generated $date</p>
</div>

$macro_strip

<div class="tabs" role="tablist">
  <button class="tab-btn active" data-tab="pulse" role="tab" aria-selected="true">Market Pulse</button>
  <button class="tab-btn" data-tab="picks" role="tab" aria-selected="false">Quality Score</button>
  <button class="tab-btn" data-tab="ddetail" role="tab" aria-selected="false">Detail</button>
  <button class="tab-btn" data-tab="dtables" role="tab" aria-selected="false">Tables</button>
</div>

<div id="tab-pulse" class="tab-panel active" role="tabpanel">
  <div class="grid">
    <div class="card">
      <h3>Pulse by Sector — 3d vs 12d</h3>
      <div class="detail-controls">
        <label for="sector-select">Sector</label>
        <select id="sector-select">$sector_options</select>
      </div>
      $sector_panels
    </div>
    <div class="card">$donut$regime_legend</div>
  </div>
</div>

<div id="tab-picks" class="tab-panel" role="tabpanel">
  <div class="card">
    <h3>Top Quality Score — sustained (3d + 6d + 12d all positive)</h3>
    <div style="overflow-x:auto">$top_quality</div>
  </div>
</div>

<div id="tab-ddetail" class="tab-panel" role="tabpanel">
  <div class="card">
    <h3>Subsector Detail — select a subsector to inspect</h3>
    <div class="detail-controls">
      <label for="subsector-select">Subsector</label>
      <select id="subsector-select"></select>
    </div>
    <div id="detail-panel" class="detail-panel">
      <div class="detail-placeholder">Select a subsector above to see its detail.</div>
    </div>
  </div>
</div>

<div id="tab-dtables" class="tab-panel" role="tabpanel">
  <div class="card">
    <h3>Returns Matrix — filter by sector to compress</h3>
    <div class="detail-controls">
      <label for="table-sector-filter">Sector</label>
      <select id="table-sector-filter">$table_sector_options</select>
    </div>
  </div>
  <div class="card">
    <h3>Multi-Window Returns — 3d / 6d / 12d</h3>
    <div style="overflow-x:auto">$heatmap</div>
  </div>
</div>

<div class="footer">
  <b>Quality score (0–100)</b>: 40 pts 3/6/12 pulse (bidirectional, 10/14/16 weights) ·
  20 pts 12d trend confirmation (+20 if positive, −10 if negative) ·
  12 pts breadth · 8 pts not single-name-driven · 15 pts fundamentals (earn 9, rev 6) · 5 pts regime fit.<br>
  <b>Labels</b>:
  <span class="lbl lbl-sustained">sustained</span> 3d+6d+12d all positive
  · <span class="lbl lbl-bounce">bounce</span> 3d+6d up but 12d down
  · <span class="lbl lbl-fading">fading</span> 12d up but 6d down
  · <span class="lbl lbl-downtrend">downtrend</span> all three negative
  · <span class="lbl lbl-mixed">mixed</span> no clean pattern.<br>
  <b>Macro strip</b>: level indicators (10Y, CPI, VIX) show one value; change indicators show <b>12d</b> (large) and <b>3d</b> (small, below).<br>
  <b>Fit</b>: regimes active this run that this group tailwinds.
  <b>⚠ 1-name</b>: dropping any one member flips sign or removes &gt;35% of the move.
  <b>★ QUALITY</b>: label = sustained AND score ≥ 55.
</div>

<script>
(function () {
  var buttons = Array.prototype.slice.call(document.querySelectorAll('.tab-btn'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('.tab-panel'));

  // Plotly measures container width at draw time; a chart inside a hidden
  // (display:none) panel renders collapsed, so resize it on activation.
  // Skip plots that are themselves hidden (offsetParent === null) so a
  // hidden sector chart is never resized to zero width.
  function resizePlots(panel) {
    if (typeof Plotly === 'undefined' || !Plotly.Plots) return;
    var plots = panel.querySelectorAll('.js-plotly-plot');
    for (var i = 0; i < plots.length; i++) {
      if (plots[i].offsetParent === null) continue;
      try { Plotly.Plots.resize(plots[i]); } catch (err) { /* not yet initialised */ }
    }
  }

  function activate(name) {
    for (var i = 0; i < buttons.length; i++) {
      var isTarget = buttons[i].getAttribute('data-tab') === name;
      buttons[i].classList.toggle('active', isTarget);
      buttons[i].setAttribute('aria-selected', isTarget ? 'true' : 'false');
    }
    for (var j = 0; j < panels.length; j++) {
      var show = panels[j].id === 'tab-' + name;
      panels[j].classList.toggle('active', show);
      if (show) resizePlots(panels[j]);
    }
  }

  for (var k = 0; k < buttons.length; k++) {
    buttons[k].addEventListener('click', function () {
      activate(this.getAttribute('data-tab'));
    });
  }

  window.addEventListener('resize', function () {
    var activePanel = document.querySelector('.tab-panel.active');
    if (activePanel) resizePlots(activePanel);
  });
})();
</script>

<script>
(function () {
  var select = document.getElementById('sector-select');
  var panels = Array.prototype.slice.call(document.querySelectorAll('.sector-chart'));
  if (!select || !panels.length) return;

  function resizeVisible(container) {
    if (typeof Plotly === 'undefined' || !Plotly.Plots) return;
    var plots = container.querySelectorAll('.js-plotly-plot');
    for (var i = 0; i < plots.length; i++) {
      try { Plotly.Plots.resize(plots[i]); } catch (err) { /* not yet initialised */ }
    }
  }

  function show(name) {
    for (var i = 0; i < panels.length; i++) {
      var on = panels[i].getAttribute('data-sector') === name;
      panels[i].classList.toggle('active', on);
      if (on) resizeVisible(panels[i]);
    }
  }

  select.addEventListener('change', function () { show(this.value); });
  show(select.value);
})();
</script>

<script>
(function () {
  var filter = document.getElementById('table-sector-filter');
  var heatmap = document.getElementById('deep-heatmap');
  if (!filter || !heatmap) return;

  function applyFilter(sector) {
    var rows = heatmap.querySelectorAll('tbody tr');
    for (var i = 0; i < rows.length; i++) {
      var rowSector = rows[i].getAttribute('data-sector');
      rows[i].style.display = (sector === 'all' || rowSector === sector) ? '' : 'none';
    }
  }

  filter.addEventListener('change', function () { applyFilter(this.value); });
  applyFilter(filter.value);
})();
</script>

<script type="application/json" id="screener-data">$detail_json</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById('screener-data').textContent);
  const select = document.getElementById('subsector-select');
  const panel = document.getElementById('detail-panel');
  const C = { up: '$up', down: '$down', warn: '$warn', muted: '$muted' };

  if (!DATA.length) {
    panel.innerHTML = '<div class="detail-placeholder">No data.</div>';
    return;
  }

  const sectorOrder = [
    "Technology", "Healthcare", "Financials", "Industrials & Defense",
    "Energy & Materials", "Consumer", "Real Estate & Utilities", "Other"
  ];

  const sectors = {};
  DATA.forEach(function (s, i) {
    const sec = s.sector || "Other";
    if (!sectors[sec]) sectors[sec] = [];
    sectors[sec].push({ ...s, idx: i });
  });

  sectorOrder.forEach(function(sec) {
    if (!sectors[sec]) return;
    const group = document.createElement('optgroup');
    group.label = sec;
    sectors[sec].forEach(function(s) {
      const opt = document.createElement('option');
      opt.value = String(s.idx);
      opt.textContent = s.name + '  —  score ' + s.score.toFixed(0) + '  ·  ' + (s.label || 'unclassified');
      group.appendChild(opt);
    });
    select.appendChild(group);
  });

  function retColor(v) {
    if (v == null) return C.muted;
    return v >= 0 ? C.up : C.down;
  }

  function fmtRet(v) {
    if (v == null) return '—';
    return (v >= 0 ? '+' : '') + v.toFixed(1) + '%';
  }

  function fmtNum(v, suffix) {
    suffix = suffix || '';
    if (v == null) return '—';
    if (v > 500) return '>500' + suffix;
    if (v > 100) return v.toFixed(0) + suffix;
    return v.toFixed(1) + suffix;
  }

  function labelTag(lbl) {
    if (!lbl) return '';
    return '<span class="lbl lbl-' + lbl + '">' + lbl + '</span>';
  }

  function scoreClass(s) {
    if (s >= 70) return C.up;
    if (s >= 50) return C.warn;
    return C.muted;
  }

  function renderDetail(s) {
    const fitStr = (s.fit && s.fit.length) ? s.fit.join(', ') : '—';
    const flags = [];
    if (s.single) flags.push('<span class="tag tag-warn">⚠ 1-name</span>');
    if (s.aligned_up) flags.push('<span class="tag">↑ all 3 windows +</span>');
    if (s.aligned_down) flags.push('<span class="tag tag-warn">↓ all 3 windows −</span>');

    return ''
      + '<div class="detail-header">'
      +   '<div>'
      +     '<span class="detail-title">' + s.name + '</span>'
      +     '<span class="detail-members">' + s.n_members + ' members</span>'
      +     labelTag(s.label)
      +   '</div>'
      +   '<div class="detail-score" style="color:' + scoreClass(s.score) + '">'
      +     s.score.toFixed(0)
      +   '</div>'
      + '</div>'
      + '<div class="detail-returns">'
      +   '<div class="ret-cell"><div class="ret-label">3-day</div>'
      +     '<div class="ret-value" style="color:' + retColor(s.ret_3d) + '">' + fmtRet(s.ret_3d) + '</div></div>'
      +   '<div class="ret-cell"><div class="ret-label">6-day</div>'
      +     '<div class="ret-value" style="color:' + retColor(s.ret_6d) + '">' + fmtRet(s.ret_6d) + '</div></div>'
      +   '<div class="ret-cell"><div class="ret-label">12-day</div>'
      +     '<div class="ret-value" style="color:' + retColor(s.ret_12d) + '">' + fmtRet(s.ret_12d) + '</div></div>'
      + '</div>'
      + '<div class="detail-stats">'
      +   '<div><span class="stat-label">Breadth</span><span class="stat-val">' + (s.breadth * 100).toFixed(0) + '%</span></div>'
      +   '<div><span class="stat-label">Leader</span><span class="stat-val">' + s.leader + ' (' + (s.leader_ret >= 0 ? '+' : '') + s.leader_ret.toFixed(1) + '%)</span></div>'
      +   '<div><span class="stat-label">PE</span><span class="stat-val">' + fmtNum(s.pe) + '</span></div>'
      +   '<div><span class="stat-label">Earn growth</span><span class="stat-val">' + fmtNum(s.earn, '%') + '</span></div>'
      +   '<div><span class="stat-label">Rev growth</span><span class="stat-val">' + fmtNum(s.rev, '%') + '</span></div>'
      + '</div>'
      + '<div class="detail-footer">'
      +   '<b>Fit</b>' + fitStr
      +   (flags.length ? '  ' + flags.join(' ') : '')
      + '</div>';
  }

  select.addEventListener('change', function () {
    const idx = parseInt(select.value, 10);
    if (isNaN(idx) || !DATA[idx]) {
      panel.innerHTML = '<div class="detail-placeholder">Select a subsector above to see its detail.</div>';
      return;
    }
    panel.innerHTML = renderDetail(DATA[idx]);
  });

  select.selectedIndex = 0;
  panel.innerHTML = renderDetail(DATA[0]);
})();
</script>
</body></html>""")

# ============================================================================
# GENERATION
# ============================================================================
def generate_dashboard(df: pd.DataFrame, probs: RegimeProbabilities, macro_state: pd.Series) -> None:
    """Assemble and write the final tabbed HTML dashboard."""
    sector_options, sector_panels = render_sector_pulse(df)
    html = DASHBOARD_TEMPLATE.substitute(
        bg=THEME["bg"], card=THEME["card"], text=THEME["text"], muted=THEME["muted"],
        grid=THEME["grid"], up=THEME["up"], down=THEME["down"],
        warn=THEME["warn"], info=THEME["info"],
        date=datetime.today().strftime("%Y-%m-%d %H:%M"),
        macro_strip=render_macro_strip(macro_state),
        sector_options=sector_options,
        sector_panels=sector_panels,
        donut=plot_regime_donut(probs).to_html(full_html=False, include_plotlyjs=False),
        regime_legend=render_regime_legend(),
        heatmap=render_heatmap(df),
        top_quality=render_top_quality(df),
        table_sector_options=render_table_sector_options(df),
        detail_json=subsector_detail_json(df),
    )
    with open(DASHBOARD_PATH, "w", encoding="utf-8") as fh:
        fh.write(html)
    logger.info("Dashboard written: %s (%.0f KB)",
                DASHBOARD_PATH, os.path.getsize(DASHBOARD_PATH) / 1e3)

# ============================================================================
# MAIN
# ============================================================================
def run(output_dir: Optional[Path] = None) -> dict:
    """Run the screener and return snapshots plus generated file paths."""
    global CACHE_DIR, DASHBOARD_PATH, CSV_PATH

    output_dir = Path(output_dir) if output_dir else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)
    CACHE_DIR = output_dir / "cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DASHBOARD_PATH = output_dir / "subsector_screener.html"
    CSV_PATH = output_dir / "subsector_screener.csv"

    end = datetime.today().strftime("%Y-%m-%d")
    price_start = (datetime.today() - timedelta(days=PRICE_FETCH_DAYS)).strftime("%Y-%m-%d")

    logger.info("Calculating regime context...")
    probs, active, macro_state = regime_context()
    logger.info("Active Regimes: %s", active)

    logger.info("Fetching price data...")
    closes = fetch_closes(ALL_TICKERS, price_start, end)

    logger.info("Fetching fundamental data...")
    fundamentals = fetch_fundamentals(ALL_TICKERS)

    logger.info("Building subsector snapshots...")
    df = build_snapshots(closes, fundamentals, active)

    csv_path = None
    if not df.empty:
        csv_df = df.copy()
        csv_df["fit_regimes"] = csv_df["fit_regimes"].apply(
            lambda x: ", ".join(x) if isinstance(x, list) and x else ""
        )
        csv_df.to_csv(CSV_PATH, index=False)
        csv_path = CSV_PATH
        logger.info("CSV written: %s", CSV_PATH)

        by_label: dict[str, list[str]] = {}
        for _, r in df.iterrows():
            by_label.setdefault(r["quality_label"] or "unclassified", []).append(r["subsector"])

        logger.info("By label:")
        for lbl in ["sustained", "bounce", "fading", "downtrend", "mixed", "unclassified"]:
            if lbl in by_label:
                logger.info("  %-12s → %s", lbl, ", ".join(by_label[lbl]))

        picks = df[df["is_quality_momentum"]]["subsector"].tolist()
        logger.info("★ QUALITY picks: %s", ", ".join(picks) if picks else "None")

    generate_dashboard(df, probs, macro_state)

    top_quality = pd.DataFrame()
    if not df.empty and "is_quality_momentum" in df.columns:
        top_quality = (
            df[df["is_quality_momentum"]]
            .sort_values("quality_score", ascending=False)
            .head(5)
            .copy()
        )

    return {
        "dataframe": df,
        "csv_path": csv_path,
        "html_path": DASHBOARD_PATH,
        "active_regimes": active,
        "regime_probabilities": probs.model_dump(),
        "macro_state": macro_state,
        "regime_donut": plot_regime_donut(probs),
        "returns_heatmap": plot_returns_heatmap(df),
        "top_quality_df": top_quality,
        "macro_table": macro_state_table(macro_state),
    }


if __name__ == "__main__":
    run()