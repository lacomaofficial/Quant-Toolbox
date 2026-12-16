import pandas as pd
import yfinance as yf
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt
from functools import lru_cache
import asyncio
import concurrent.futures
import time
from typing import Dict, List, Optional, Any, Tuple
import logging
import tempfile

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('stock_analyzer')

plt.style.use("dark_background")


def safe_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def percent_to_decimal(value: Optional[float]) -> Optional[float]:
    return value / 100 if value is not None else None


# Cache Yahoo Finance data to avoid rate limits
@lru_cache(maxsize=100)
def get_financial_data(ticker: str) -> Optional[Dict[str, Any]]:
    """
    Fetch financial data for a given stock ticker using Yahoo Finance.
    
    Args:
        ticker: Stock symbol to fetch data for
        
    Returns:
        Dictionary of financial metrics or None if fetch failed
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        current_price = (
            safe_float(info.get('currentPrice'))
            or safe_float(info.get('regularMarketPrice'))
            or safe_float(info.get('previousClose'))
        )
        dividend_yield = safe_float(info.get('trailingAnnualDividendYield'))
        if dividend_yield is None:
            dividend_rate = (
                safe_float(info.get('dividendRate'))
                or safe_float(info.get('trailingAnnualDividendRate'))
            )
            if dividend_rate is not None and current_price:
                dividend_yield = dividend_rate / current_price
        if dividend_yield is None:
            dividend_yield = safe_float(info.get('dividendYield'))
            if dividend_yield is not None and dividend_yield > 1:
                dividend_yield /= 100

        if dividend_yield is None:
            try:
                divs = stock.dividends
                if divs is not None and len(divs):
                    cutoff = divs.index.max() - pd.Timedelta(days=366)
                    annual_div = float(divs[divs.index >= cutoff].sum())
                    dividend_yield = annual_div / current_price if current_price else None
                else:
                    dividend_yield = 0.0
            except Exception:
                dividend_yield = None

        def _div(a, b):
            a, b = safe_float(a), safe_float(b)
            return a / b if a is not None and b not in (None, 0) else None

        equity = info.get('stockholdersEquity') or info.get('totalStockholderEquity')
        total_debt = info.get('totalDebt')
        total_assets = info.get('totalAssets')
        total_revenue = info.get('totalRevenue')
        net_income = info.get('netIncomeToCommon') or info.get('netIncome')
        market_cap = safe_float(info.get('marketCap'))

        metrics = {
            'Ticker': ticker,
            'PE_Ratio': safe_float(info.get('forwardPE')) or safe_float(info.get('trailingPE')),
            'Debt_to_Equity': percent_to_decimal(safe_float(info.get('debtToEquity'))) or _div(total_debt, equity),
            'Revenue_Growth': safe_float(info.get('revenueGrowth')),
            'ROE': safe_float(info.get('returnOnEquity')) or _div(net_income, equity),
            'ROA': safe_float(info.get('returnOnAssets')) or _div(net_income, total_assets),
            'Gross_Margin': safe_float(info.get('grossMargins')),
            'EBITDA': safe_float(info.get('ebitda')),
            'Market_Cap': market_cap,
            'Dividend_Yield': dividend_yield,
            'Profit_Margin': safe_float(info.get('profitMargins')) or _div(net_income, total_revenue),
            'EPS_Growth': safe_float(info.get('earningsGrowth')) or safe_float(info.get('earningsQuarterlyGrowth')),
            'Price_to_Book': safe_float(info.get('priceToBook')) or _div(market_cap, equity),
            'Current_Price': current_price
        }
        if all(value is None for key, value in metrics.items() if key != 'Ticker'):
            return None
        return metrics
    except Exception as e:
        logger.error(f"Error fetching data for {ticker}: {e}")
        return None

# Fetch data concurrently for multiple tickers
async def fetch_data_concurrently(tickers: List[str]) -> List[Dict[str, Any]]:
    """
    Fetch financial data for multiple tickers concurrently.
    
    Args:
        tickers: List of stock symbols
        
    Returns:
        List of financial data dictionaries for each ticker
    """
    loop = asyncio.get_running_loop()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        tasks = [
            loop.run_in_executor(
                executor,
                get_financial_data,
                ticker
            )
            for ticker in tickers
        ]
        results = await asyncio.gather(*tasks)
    return [r for r in results if r is not None]

def sanitize_financial_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sanitize raw financial metrics based on domain knowledge.
    Replace implausible values with NaN so scoring can ignore them.
    """
    df = df.copy()

    # Margins and returns: should be between -2 and 2 (-200% to 200%)
    for col in ['ROE', 'ROA', 'Profit_Margin', 'Gross_Margin']:
        if col in df.columns:
            df[col] = df[col].where((df[col] >= -2) & (df[col] <= 2), np.nan)

    # Growth rates: allow -100% to +500%
    for col in ['Revenue_Growth', 'EPS_Growth']:
        if col in df.columns:
            df[col] = df[col].where((df[col] >= -1) & (df[col] <= 5), np.nan)

    # Ratios that must be non-negative
    for col in ['Debt_to_Equity', 'Dividend_Yield']:
        if col in df.columns:
            df[col] = df[col].where(df[col] >= 0, np.nan)

    # Valuation ratios: must be positive and reasonable (< 1000)
    for col in ['PE_Ratio', 'Price_to_Book']:
        if col in df.columns:
            df[col] = df[col].where((df[col] > 0) & (df[col] < 1000), np.nan)

    # Market cap and EBITDA: must be positive
    for col in ['Market_Cap', 'EBITDA']:
        if col in df.columns:
            df[col] = df[col].where(df[col] > 0, np.nan)

    # Current price must be positive
    if 'Current_Price' in df.columns:
        df['Current_Price'] = df['Current_Price'].where(df['Current_Price'] > 0, np.nan)

    return df

# Robust normalization using winsorization (cap outliers at specified percentiles)
def normalize(series: pd.Series, reverse: bool = False, 
              lower_percentile: float = 0.10, upper_percentile: float = 0.90) -> pd.Series:
    """
    Normalize a series to a 0-10 scale using winsorization.
    """
    # Handle all-NaN or constant series
    valid_series = series.dropna()
    if len(valid_series) == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)
    if len(valid_series.unique()) <= 1:
        return pd.Series(5.0, index=series.index, dtype=float)

    # Use only valid data for quantiles
    q_low = valid_series.quantile(lower_percentile)
    q_high = valid_series.quantile(upper_percentile)

    if q_high <= q_low:
        return pd.Series(5.0, index=series.index, dtype=float)

    # Clip and normalize
    clipped = series.clip(q_low, q_high)
    normalized = (clipped - q_low) / (q_high - q_low)
    normalized = normalized.clip(0, 1)  # Extra safety

    result = 10 * (1 - normalized) if reverse else 10 * normalized
    return result

# Calculate scores with customizable weights
def calculate_scores(df: pd.DataFrame, growth_weight: float, 
                     value_weight: float, risk_weight: float) -> pd.DataFrame:
    """
    Calculate stock scores based on various financial metrics.
    """
    # Make a copy to avoid modifying the original
    scored_df = df.copy()
    
    # Growth Metrics (higher is better)
    scored_df['Revenue_Growth_Score'] = normalize(df['Revenue_Growth'])
    scored_df['ROE_Score'] = normalize(df['ROE'])
    scored_df['ROA_Score'] = normalize(df['ROA'])
    
    # Calculate Growth Score with nan handling
    growth_cols = ['Revenue_Growth_Score', 'ROE_Score', 'ROA_Score']
    scored_df['Growth_Score'] = scored_df[growth_cols].mean(axis=1).where(scored_df[growth_cols].notna().sum(axis=1) >= 2)

    # Value Metrics (lower is better)
    scored_df['PE_Ratio_Score'] = normalize(df['PE_Ratio'], reverse=True)
    scored_df['Price_to_Book_Score'] = normalize(df['Price_to_Book'], reverse=True)
    scored_df['Dividend_Yield_Score'] = normalize(df['Dividend_Yield'])  # Higher yield is better
    
    # Calculate Value Score
    value_cols = ['PE_Ratio_Score', 'Price_to_Book_Score', 'Dividend_Yield_Score']
    scored_df['Value_Score'] = scored_df[value_cols].mean(axis=1).where(scored_df[value_cols].notna().sum(axis=1) >= 2)

    # Risk Metrics (higher values indicate lower risk)
    scored_df['Debt_to_Equity_No_Risk_Score'] = normalize(df['Debt_to_Equity'], reverse=True)
    scored_df['Profit_Margin_No_Risk_Score'] = normalize(df['Profit_Margin'])
    scored_df['Market_Cap_No_Risk_Score'] = normalize(df['Market_Cap'])
    
    # Calculate No_Risk_Score
    no_risk_cols = ['Debt_to_Equity_No_Risk_Score', 'Profit_Margin_No_Risk_Score', 'Market_Cap_No_Risk_Score']
    scored_df['No_Risk_Score'] = scored_df[no_risk_cols].mean(axis=1).where(scored_df[no_risk_cols].notna().sum(axis=1) >= 2)

    # Normalize weights to ensure they sum to 1.0
    total = growth_weight + value_weight + risk_weight
    if total == 0:
        growth_weight = value_weight = risk_weight = 1/3
    else:
        growth_weight /= total
        value_weight /= total
        risk_weight /= total

    # Total Score: weights renormalized over the components that are actually available
    comp_weights = pd.Series({
        'Growth_Score': growth_weight,
        'Value_Score': value_weight,
        'No_Risk_Score': risk_weight,
    })
    comp = scored_df[list(comp_weights.index)]
    avail_weight = comp.notna().mul(comp_weights, axis=1).sum(axis=1)
    scored_df['Total_Score'] = (
        comp.fillna(0).mul(comp_weights, axis=1).sum(axis=1) / avail_weight.replace(0, np.nan)
    )

    return scored_df

# Generate bar chart for scores with custom styling
def plot_bar_chart(df: pd.DataFrame) -> plt.Figure:
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, 3)).tolist()
    
    score_labels = df.set_index('Ticker')[['Growth_Score', 'Value_Score', 'No_Risk_Score']].rename(columns={
        'Growth_Score': 'Growth',
        'Value_Score': 'Value',
        'No_Risk_Score': 'Stability'
    })
    score_labels.plot(
        kind='bar', 
        stacked=False,
        color=colors,
        width=0.7,
        alpha=0.9,
        ax=ax
    )
    
    total_scores = df.set_index('Ticker')['Total_Score']
    ax2 = ax.twinx()
    ax2.plot(range(len(total_scores)), total_scores, color='#111827', marker='o', linestyle='-', linewidth=2.5, markersize=6, label='Total Score')
    ax2.set_ylim(0, 10.5)
    ax2.set_ylabel('Total Score', fontsize=12, color='#111827')
    
    ax.set_ylabel("Component Scores (0-10)", fontsize=12)
    ax.set_xlabel("", fontsize=12)
    ax.tick_params(axis='x', rotation=45)
    ax.set_ylim(0, 10.5)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc='upper center', bbox_to_anchor=(0.5, -0.15), 
              ncol=4, frameon=True, fontsize=10)
    
    plt.tight_layout()
    return fig

# Generate radar plot for scores with improved styling
def plot_radar_chart(df: pd.DataFrame, tickers: List[str]) -> plt.Figure:
    plot_df = df[df['Ticker'].isin(tickers)]
    
    if plot_df.empty:
        plot_df = df.head(min(3, len(df)))
        tickers = plot_df['Ticker'].tolist()
    
    categories = ['Growth', 'Value', 'Stability', 'Total']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, polar=True)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(tickers))).tolist()
    
    for i, ticker in enumerate(tickers):
        ticker_data = plot_df[plot_df['Ticker'] == ticker]
        if ticker_data.empty:
            continue
            
        values = ticker_data[['Growth_Score', 'Value_Score', 'No_Risk_Score', 'Total_Score']].values.flatten().tolist()
        values = np.nan_to_num(values, nan=0.0).tolist()
        values += values[:1]
        
        ax.plot(angles, values, linewidth=2, linestyle='solid', color=colors[i % len(colors)], label=ticker)
        ax.fill(angles, values, color=colors[i % len(colors)], alpha=0.12)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=12)
    ax.set_yticks(np.arange(2, 12, 2))
    ax.set_yticklabels(np.arange(2, 12, 2), size=10)
    ax.set_ylim(0, 10)
    
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), frameon=True)
    
    return fig

# Generate a detailed metrics table
def create_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    metrics_df = df[['Ticker', 'Current_Price', 'PE_Ratio', 'Price_to_Book', 
                     'Debt_to_Equity', 'ROE', 'ROA', 'Revenue_Growth', 
                     'EPS_Growth', 'Profit_Margin', 'Dividend_Yield']].copy()
    
    for col in ['ROE', 'ROA', 'Revenue_Growth', 'EPS_Growth', 'Profit_Margin', 'Dividend_Yield']:
        metrics_df[col] = metrics_df[col].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
    
    for col in ['PE_Ratio', 'Price_to_Book', 'Debt_to_Equity']:
        metrics_df[col] = metrics_df[col].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")
        
    metrics_df['Current_Price'] = metrics_df['Current_Price'].apply(lambda x: f"${x:.2f}" if pd.notnull(x) else "N/A")
    
    return metrics_df

# Main analysis function for Gradio app
async def analyze_tickers(
    tickers: str, 
    growth_weight: float, 
    value_weight: float, 
    risk_weight: float,
    top_n: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame, plt.Figure, plt.Figure]:
    start_time = time.time()
    
    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    
    if not ticker_list:
        return pd.DataFrame(), pd.DataFrame(), plt.figure(), plt.figure()
    
    data = await fetch_data_concurrently(ticker_list)
    
    if not data:
        logger.warning("No valid data retrieved for any tickers")
        return pd.DataFrame(), pd.DataFrame(), plt.figure(), plt.figure()
    
    # Create and sanitize DataFrame
    df = pd.DataFrame(data)
    df = sanitize_financial_data(df)

    # Drop any ticker with missing values in the metrics used for scoring
    score_cols = [
        'Revenue_Growth', 'ROE', 'ROA',
        'PE_Ratio', 'Price_to_Book', 'Dividend_Yield',
        'Debt_to_Equity', 'Profit_Margin', 'Market_Cap'
    ]
    present_cols = [c for c in score_cols if c in df.columns]
    complete = df[present_cols].notna().all(axis=1)
    dropped = df.loc[~complete, 'Ticker'].tolist()
    if dropped:
        logger.info(f"Dropping {len(dropped)} tickers with missing data: {', '.join(dropped)}")
        df = df.loc[complete].reset_index(drop=True)

    if df.empty:
        logger.warning("No tickers left after filtering invalid data")
        return pd.DataFrame(), pd.DataFrame(), plt.figure(), plt.figure()

    # Calculate scores
    df = calculate_scores(df, growth_weight, value_weight, risk_weight)
    unscored = df.loc[df['Total_Score'].isna(), 'Ticker'].tolist()
    if unscored:
        logger.info(f"Dropping {len(unscored)} tickers with no computable score: {', '.join(unscored)}")
        df = df.dropna(subset=['Total_Score'])
    if df.empty:
        logger.warning("No tickers left after scoring")
        return pd.DataFrame(), pd.DataFrame(), plt.figure(), plt.figure()
    df = df.sort_values(by='Total_Score', ascending=False).reset_index(drop=True)
    
    # Prepare outputs
    metrics_table = create_metrics_table(df)
    bar_chart = plot_bar_chart(df)
    top_tickers = df.head(min(top_n, len(df)))['Ticker'].tolist()
    radar_chart = plot_radar_chart(df, top_tickers)
    scores_table = df[['Ticker', 'Total_Score', 'Growth_Score', 'Value_Score', 'No_Risk_Score']].rename(columns={
        'Total_Score': 'Total Score',
        'Growth_Score': 'Growth',
        'Value_Score': 'Value',
        'No_Risk_Score': 'Stability'
    }).round(2)
    
    logger.info(f"Analysis completed in {time.time() - start_time:.2f} seconds")
    return scores_table, metrics_table, bar_chart, radar_chart

# Helper: Convert DataFrame to Markdown
def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    df = df.fillna("N/A")
    header = "| " + " | ".join(str(col) for col in df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = ["| " + " | ".join(str(val) for val in row) + " |" for _, row in df.iterrows()]
    return "\n".join([header, separator] + rows)

# NEW: Generate downloadable .txt file with both tables
def download_tables(scores_df: pd.DataFrame, metrics_df: pd.DataFrame, tickers: str = "") -> str:
    content = "# Fundamental Analysis Report\n\n"
    if tickers:
        content += "## Tickers Analyzed\n\n"
        content += f"`{tickers}`\n\n"
    content += "## Scores\n\n"
    content += dataframe_to_markdown(scores_df) + "\n\n"
    content += "## Financial Metrics\n\n"
    content += dataframe_to_markdown(metrics_df) + "\n"
    
    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.md', prefix='fundamental_analysis_',
        delete=False, encoding='utf-8'
    ) as f:
        f.write(content)
        return f.name

TICKER_LIST_MARKDOWN = """
**MINERS**
- Royalty: FNV, WPM, RGLD
- Producers: NEM, GOLD, AEM, AGI, EQX

**WAR**
- Refiners: VLO, MPC, PSX
- Oil: FANG, CVX, DVN

**DEFENSE**
- Defense: CACI, PLTR, LHX, KTOS, RTX, LMT
- Cybersecurity: CRWD, ZS, OKTA, S, PANW

**TECH**
- Data center: VRT, SMCI, HPE, ETN, GEV
- Semiconductors: NVDA, AMD, AVGO, MRVL
- Neocloud: CRWV, NBIS
- Edge: NET
- Equipment: ASML, AMAT, LRCX, TER, ENTG
- Optical: LITE, COHR, CIEN, FN, AAOI
- China: BABA, BIDU, GDS
- Cloud: MSFT, GOOGL, META
- SaaS: TEAM, SHOP

**ENERGY**
- Nuclear: CCJ, LEU, SMR, OKLO
"""

REFERENCE_TICKERS = "FNV, WPM, RGLD, NEM, GOLD, AEM, AGI, EQX, VLO, MPC, PSX, FANG, CVX, DVN, CACI, PLTR, LHX, KTOS, RTX, LMT, CRWD, ZS, OKTA, S, PANW, VRT, SMCI, HPE, ETN, GEV, NVDA, AMD, AVGO, MRVL, CRWV, NBIS, NET, ASML, AMAT, LRCX, TER, ENTG, LITE, COHR, CIEN, FN, AAOI, BABA, BIDU, GDS, MSFT, GOOGL, META, TEAM, SHOP, CCJ, LEU, SMR, OKLO"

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

ALL_SUBSECTORS = list(SUBSECTORS.keys())
SECTOR_OPTIONS = ["All Sectors"] + list(SECTOR_MAPPING.keys()) + ["Manual Only"]
ALL_TICKERS = sorted({t.upper() for tickers in SUBSECTORS.values() for t in tickers})


def update_subsector_dropdown(sector: str):
    if sector == "Manual Only":
        return gr.update(choices=[], value=None, interactive=False)
    if sector == "All Sectors":
        choices = ["All"] + ALL_SUBSECTORS
    else:
        choices = ["All"] + SECTOR_MAPPING.get(sector, [])
    return gr.update(choices=choices, value="All", interactive=True)


def resolve_tickers(sector: str, subsector: Optional[str], manual_tickers: str) -> str:
    if sector == "Manual Only":
        return manual_tickers or ""
    if subsector and subsector != "All":
        return ", ".join(SUBSECTORS.get(subsector, []))
    if sector == "All Sectors":
        return ", ".join(ALL_TICKERS)
    tickers = [
        t for sub in SECTOR_MAPPING.get(sector, [])
        for t in SUBSECTORS.get(sub, [])
    ]
    return ", ".join(tickers)

# Custom CSS for better appearance
custom_css = """
:root { color-scheme: light; }
body.dark, .dark { color-scheme: dark; }
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.container {
    max-width: 1200px;
    margin: auto;
}
.theme-toggle {
    position: fixed !important;
    bottom: 14px;
    right: 16px;
    z-index: 9999;
    min-width: 0 !important;
    width: auto !important;
    padding: 4px 12px !important;
    border-radius: 999px !important;
    font-size: 12px !important;
    opacity: 0.7;
}
.theme-toggle:hover { opacity: 1; }
#download-btn button, .download-btn button {
    padding: 4px 14px !important;
    font-size: 12px !important;
    min-height: 0 !important;
}
.download-file { margin-top: 4px; }
.download-file .file-download { padding: 2px 0 !important; }
"""

THEME_TOGGLE_JS = """
() => {
  const url = new URL(window.location.href);
  const cur = url.searchParams.get('__theme');
  const dark = document.documentElement.classList.contains('dark')
    || document.body.classList.contains('dark') || cur === 'dark';
  url.searchParams.set('__theme', dark ? 'light' : 'dark');
  window.location.href = url.toString();
}
"""

# Gradio interface

def create_gradio_interface():
    with gr.Blocks(title="Fundamental Financial Analysis", theme=gr.themes.Monochrome(), css=custom_css) as iface:
        with gr.Row():
            analyze_btn = gr.Button("Analyze Stocks", variant="primary", size="md")

        with gr.Row():
            sector_input = gr.Dropdown(
                label="Sector",
                choices=SECTOR_OPTIONS,
                value="All Sectors",
            )
            subsector_input = gr.Dropdown(
                label="Subsector",
                choices=["All"] + ALL_SUBSECTORS,
                value="All",
            )
            theme_btn = gr.Button("Light / Dark", elem_classes="theme-toggle", variant="secondary", size="sm")

        with gr.Tabs():
            with gr.TabItem("Results"):
                with gr.Row():
                    with gr.Column():
                        scores_output = gr.Dataframe(label="Stock Scores")
                    with gr.Column():
                        metrics_output = gr.Dataframe(label="Financial Metrics")
                
            with gr.TabItem("Charts"):
                with gr.Row():
                    with gr.Column():
                        bar_chart_output = gr.Plot(label="Component Scores")
                    with gr.Column():
                        radar_chart_output = gr.Plot(label="Top Stocks Comparison")
            
            with gr.TabItem("Help"):
                gr.Markdown("""
                ## How to Use This Tool
                
                1. Pick a **Sector** and **Subsector** — tickers are resolved automatically.
                   Choose **Manual Only** and open **Advanced options** (bottom) to enter tickers by hand.
                2. Adjust weights in **Advanced options** based on your investment strategy:
                   - **Growth Weight**: Emphasizes revenue growth, ROE, and ROA
                   - **Value Weight**: Focuses on PE ratio, price-to-book, and dividend yield
                   - **Risk Weight**: Considers debt-to-equity ratio, profit margins, and market cap
                3. Click "Analyze Stocks" to see results in the Results and Charts tabs
                
                ## About the Scores
                
                All metrics are normalized on a scale of 0-10, with higher being better:
                - **Growth**: Higher values indicate stronger growth potential
                - **Value**: Higher values indicate the stock may be undervalued
                - **Stability**: Higher values suggest lower relative risk
                - **Total Score**: Weighted average of the three component scores
                
                ## Data Source
                
                Financial data is provided by Yahoo Finance via the yfinance package.
                """)
        
        with gr.Accordion("Advanced options", open=False):
            selected_tickers_output = gr.Textbox(
                label="Tickers to analyze",
                value=", ".join(ALL_TICKERS),
                interactive=False,
                lines=1,
                max_lines=1,
            )
            with gr.Row():
                tickers_input = gr.Textbox(
                    label="Stock Tickers (comma-separated)",
                    placeholder="AAPL, MSFT, GOOG, AMZN, TSLA",
                    lines=1
                )
            with gr.Row():
                with gr.Column():
                    growth_weight = gr.Slider(minimum=0, maximum=1, step=0.05, label="Growth Weight", value=0.4)
                with gr.Column():
                    value_weight = gr.Slider(minimum=0, maximum=1, step=0.05, label="Value Weight", value=0.4)
                with gr.Column():
                    risk_weight = gr.Slider(minimum=0, maximum=1, step=0.05, label="Risk Weight", value=0.2)

            with gr.Column(elem_classes="download-btn"):
                download_btn = gr.Button("Download Report (.md)", variant="secondary", size="sm")
            with gr.Column(visible=False, elem_classes="download-file") as download_file_group:
                download_output = gr.File(label="", visible=True)

        analysis_state = gr.State()
        
        async def analyze_wrapper(sector, subsector, manual_tickers, growth_w, value_w, risk_w):
            tickers_str = resolve_tickers(sector, subsector, manual_tickers)
            scores_df, metrics_df, bar_fig, radar_fig = await analyze_tickers(
                tickers_str, growth_w, value_w, risk_w
            )
            return (
                scores_df,
                metrics_df,
                bar_fig,
                radar_fig,
                {"scores": scores_df, "metrics": metrics_df, "tickers": tickers_str}
            )

        def update_selection(sector, subsector, manual_tickers):
            effective_sub = None if sector == "Manual Only" else "All"
            return (
                update_subsector_dropdown(sector),
                resolve_tickers(sector, effective_sub, manual_tickers),
            )

        def update_preview(sector, subsector, manual_tickers):
            return resolve_tickers(sector, subsector, manual_tickers)
        
        def download_wrapper(state):
            if not state or state.get("scores") is None or state["scores"].empty:
                return None, gr.update(visible=False)
            return (
                download_tables(state["scores"], state["metrics"], state.get("tickers", "")),
                gr.update(visible=True),
            )
        
        sector_input.change(
            update_selection,
            inputs=[sector_input, subsector_input, tickers_input],
            outputs=[subsector_input, selected_tickers_output]
        )
        subsector_input.change(
            update_preview,
            inputs=[sector_input, subsector_input, tickers_input],
            outputs=selected_tickers_output
        )
        tickers_input.change(
            update_preview,
            inputs=[sector_input, subsector_input, tickers_input],
            outputs=selected_tickers_output
        )

        analyze_btn.click(
            analyze_wrapper,
            inputs=[sector_input, subsector_input, tickers_input, growth_weight, value_weight, risk_weight],
            outputs=[scores_output, metrics_output, bar_chart_output, radar_chart_output, analysis_state]
        )
        
        download_btn.click(
            download_wrapper,
            inputs=[analysis_state],
            outputs=[download_output, download_file_group]
        )
        
        theme_btn.click(lambda: None, js=THEME_TOGGLE_JS)
    
    return iface

# Entry point
if __name__ == "__main__":
    logger.info("Starting Stock Analyzer app")
    iface = create_gradio_interface()
    iface.launch()