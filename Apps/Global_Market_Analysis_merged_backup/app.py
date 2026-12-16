import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import json
import csv
import io
import time
import urllib.request
import subprocess
from typing import Dict, Optional
import os
import logging
import tempfile
import concurrent.futures
from pathlib import Path

import sector_screener

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MarketDataDownloader:
    """
    Downloads only Yahoo Finance data required for the 27-feature pipeline:
    - 13 chaos ratios
    - 9 raw regime detectors
    - Technical indicators added later from target asset
    """

    MARKET_TICKERS = {
        # Equity Benchmarks
        'SP500': '^GSPC',
        'Russell': '^RUT',

        # Volatility & Sentiment
        'VIX': '^VIX',

        # Safe Havens & Currency
        'Gold': 'GLD',
        'DXY': 'UUP',              # Best available USD proxy on Yahoo
        'USD_ShortRate': '^IRX',   # 13-week T-bill yield

        # Inflation Expectations (Critical for real yield regime)
        'TIPS': 'TIP',             # ADDED: Required for tips_vs_bonds and raw regime

        # Commodities
        'Oil': 'USO',
        'Copper': 'CPER',
        'BalticDry': 'BDRY',

        # Geopolitical & Strategic Resources
        'Defense': 'ITA',
        'Rare_Earth': 'REMX',

        # Sectors
        'Tech': 'XLK',
        'ConsumerCyc': 'XLY',
        'ConsumerDef': 'XLP',
        'Industrials': 'XLI',
        'Energy': 'XLE',

        # Fixed Income
        'LongBond': 'TLT',
        'HighYield': 'HYG',
        'InvestGrade': 'LQD',

        # International
        'Developed': 'EFA',
        'Emerging': 'EEM',

        # Innovation & Transition
        'Semiconductors': 'SMH',
        'CleanEnergy': 'ICLN',
        'Uranium': 'URA',

        # China Tech (for decoupling signal)
        'China_Tech': 'KWEB'
    }

    def __init__(self):
        pass

    def download(self, start_date: str, end_date: str = None) -> pd.DataFrame:
        end_date = end_date or datetime.today().strftime('%Y-%m-%d')
        return self._download_market_data(start_date, end_date)

    def _download_market_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        tickers = list(self.MARKET_TICKERS.values())
        names = list(self.MARKET_TICKERS.keys())
        try:
            data = yf.download(tickers, start=start_date, end=end_date,
                             progress=False, auto_adjust=True, threads=False)
            if data.empty:
                raise ValueError("Bulk download returned empty")
            if isinstance(data.columns, pd.MultiIndex):
                close_data = data['Close']
            else:
                close_data = data[['Close']] if 'Close' in data.columns else pd.DataFrame()
            close_data.columns = names
            return close_data
        except Exception as e:
            logger.warning(f"Bulk download failed: {e}. Trying individual downloads.")
            return self._download_individual(start_date, end_date)

    def _download_individual(self, start_date: str, end_date: str) -> pd.DataFrame:
        data_dict = {}
        for name, ticker in self.MARKET_TICKERS.items():
            try:
                df = yf.download(ticker, start=start_date, end=end_date,
                               progress=False, auto_adjust=True, timeout=10)
                if not df.empty and 'Close' in df.columns:
                    series = df['Close']
                    if isinstance(series, pd.DataFrame):
                        series = series.iloc[:, 0]
                    if series.dropna().size >= 10:
                        data_dict[name] = series
            except Exception as e:
                logger.debug(f"Skipped {name}: {e}")
        return pd.DataFrame(data_dict)


# ============================================================================
# FEATURE ENGINEERING RATIOS
# ============================================================================

class FirstPrinciplesFeatureEngine:
    """Builds the 13 non-redundant, theory-grounded chaos ratios."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.features = pd.DataFrame(index=df.index)

    def build_features(self) -> pd.DataFrame:
        self._add_debt_liquidity()
        self._add_sector_cycle()
        self._add_geopolitical_power()
        self._add_innovation_structural()
        self._add_commodity_cycle()
        return self.features.ffill().bfill().fillna(0.0)

    def _safe_get(self, col: str, default: float = 0.0) -> pd.Series:
        return self.df[col].copy() if col in self.df.columns else pd.Series(default, index=self.df.index)

    def _safe_ratio(self, numerator: str, denominator: str) -> pd.Series:
        if numerator not in self.df.columns or denominator not in self.df.columns:
            return pd.Series(1.0, index=self.df.index)

        num = self._safe_get(numerator)
        den = self._safe_get(denominator)
        den = den.where(den > 0)
        ratio = num / (den + 1e-10)
        ratio = ratio.replace([np.inf, -np.inf], np.nan)
        return ratio.clip(lower=0.01, upper=100).ffill().bfill().fillna(1.0)

    def _add_debt_liquidity(self):
        self.features['bonds_vs_equity'] = self._safe_ratio('LongBond', 'SP500')
        self.features['high_yield_spread'] = self._safe_ratio('HighYield', 'InvestGrade')
        self.features['tips_vs_bonds'] = self._safe_ratio('TIPS', 'LongBond')

    def _add_sector_cycle(self):
        self.features['cyclical_vs_def'] = self._safe_ratio('ConsumerCyc', 'ConsumerDef')
        self.features['shipping_vs_ind'] = self._safe_ratio('BalticDry', 'Industrials')

    def _add_geopolitical_power(self):
        self.features['china_tech_vs_us'] = self._safe_ratio('China_Tech', 'Tech')
        self.features['em_vs_dm'] = self._safe_ratio('Emerging', 'Developed')
        self.features['uranium_vs_energy'] = self._safe_ratio('Uranium', 'Energy')

    def _add_innovation_structural(self):
        self.features['semis_vs_tech'] = self._safe_ratio('Semiconductors', 'Tech')
        self.features['clean_vs_energy'] = self._safe_ratio('CleanEnergy', 'Energy')
        self.features['russell_vs_spx'] = self._safe_ratio('Russell', 'SP500')

    def _add_commodity_cycle(self):
        self.features['copper_vs_gold'] = self._safe_ratio('Copper', 'Gold')
        self.features['copper_vs_oil'] = self._safe_ratio('Copper', 'Oil')


class EnhancedMacroAnalyzer:
    def __init__(self):
        # Cache control
        self.last_download = None
        self.cache_duration = timedelta(hours=1)
        
        # Initialize market downloader
        self.market_downloader = MarketDataDownloader()
        self.market_data = None
        self.chaos_ratios = None
        
        # Live tickers for sectors, commodities, and key assets
        self.live_tickers = {
            "Sectors": {
                "Technology": "XLK",
                "Industrials": "XLI", 
                "Energy": "XLE",
                "Consumer Discretionary": "XLY",
                "Consumer Staples": "XLP",
                "Financials": "XLF",
                "Healthcare": "XLV",
                "Utilities": "XLU",
                "Real Estate": "XLRE",
                "Materials": "XLB",
                "Communication Services": "XLC"
            },
            "Commodities": {
                "Gold": "GC=F",
                "Silver": "SI=F", 
                "Oil (WTI)": "CL=F",
                "Oil (Brent)": "BZ=F",
                "Copper": "HG=F",
                "Natural Gas": "NG=F"
            },
            "Currencies": {
                "EUR/USD": "EURUSD=X",
                "GBP/USD": "GBPUSD=X",
                "USD/JPY": "JPY=X",
                "USD/CNY": "CNY=X"
            }
        }

        # Core market tickers for US charts only
        self.tickers = {
            "United States": {
                "Rates": {
                    "10Y Yield": "^TNX",
                    "2Y Yield": "^FVX"
                },
                "Equities": {
                    "S&P 500": "^GSPC",
                    "Nasdaq": "^IXIC",
                    "Dow Jones": "^DJI",
                    "Russell 2000": "^RUT"
                },
                "Volatility": {
                    "VIX": "^VIX"
                }
            }
        }

        # FRED API URLs for US data
        self.bond_apis = {
            "US 10Y": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10",
            "US 2Y": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2"
        }

        self.data = {}
        self._macro_data = None

    @property
    def macro_data(self) -> pd.DataFrame:
        if self._macro_data is None:
            self._macro_data = self._load_macro_data()
        return self._macro_data

    def _load_macro_data(self) -> pd.DataFrame:
        """Load global macro indicators online, falling back to the local CSV."""
        countries = {
            'France': 'FRA',
            'Spain': 'ESP',
            'United States': 'USA',
            'China': 'CHN',
            'South Korea': 'KOR',
            'Canada': 'CAN',
            'Brazil': 'BRA'
        }
        indicators = {
            'GDP Growth (%)': 'NY.GDP.MKTP.KD.ZG',
            'Inflation (%)': 'FP.CPI.TOTL.ZG',
            'Unemployment (%)': 'SL.UEM.TOTL.ZS'
        }
        latest_values = {column: {} for column in indicators}
        valid_isos = set(countries.values())
        def fetch_payload(indicator: str):
            url = (
                f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
                "?format=json&per_page=600&date=2024:2025"
            )
            for attempt in range(3):
                try:
                    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urllib.request.urlopen(request, timeout=20) as response:
                        return json.loads(response.read().decode('utf-8'))
                except Exception as e:
                    if attempt == 2:
                        print(f"World Bank request failed for {indicator}: {e}")
                    else:
                        time.sleep(2 * (attempt + 1))
            return None

        payloads = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            future_map = {
                executor.submit(fetch_payload, indicator): column
                for column, indicator in indicators.items()
            }
            for future in concurrent.futures.as_completed(future_map):
                payloads[future_map[future]] = future.result()

        for column, payload in payloads.items():
            records = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
            for record in records:
                iso = record.get('countryiso3code') or record.get('country', {}).get('id')
                value = record.get('value')
                year = int(record.get('date') or 0)
                if iso not in valid_isos or value is None:
                    continue
                current = latest_values[column].get(iso)
                if current is None or year > current[0]:
                    latest_values[column][iso] = (year, float(value))

        rows = []
        for name, iso in countries.items():
            row = {'Country': name}
            for column in indicators:
                row[column] = latest_values[column].get(iso, (None, None))[1]
            rows.append(row)

        macro_df = pd.DataFrame(rows)
        has_macro_values = macro_df[list(indicators)].notna().sum().sum() > 0
        if not has_macro_values:
            cached = self._load_macro_cache()
            if cached is not None:
                macro_df = cached
        macro_df = macro_df[macro_df['Country'].isin(countries.keys())].reset_index(drop=True)
        has_macro_values = macro_df[list(indicators)].notna().sum().sum() > 0
        if not has_macro_values:
            return pd.DataFrame(columns=['Country', 'GDP Growth (%)', 'Inflation (%)', 'Unemployment (%)', '10Y Yield (%)'])
        self._save_macro_cache(macro_df)

        yield_series = {
            'France': 'IRLTLT01FRM156N',
            'Spain': 'IRLTLT01ESM156N',
            'United States': 'IRLTLT01USM156N',
            'China': 'IRLTLT01CHM156N',
            'South Korea': 'IRLTLT01KRM156N',
            'Canada': 'IRLTLT01CAM156N',
            'Brazil': 'INTGSTBRM193N',
        }
        if '10Y Yield (%)' not in macro_df.columns:
            macro_df['10Y Yield (%)'] = np.nan
        for country, series_id in yield_series.items():
            value = self._fetch_fred_latest(series_id)
            if value is not None:
                macro_df.loc[macro_df['Country'] == country, '10Y Yield (%)'] = value

        try:
            us_yield = yf.download('^TNX', period='5d', progress=False, auto_adjust=True)['Close']
            if isinstance(us_yield, pd.DataFrame):
                us_yield = us_yield.iloc[:, 0]
            us_10y = float(pd.to_numeric(us_yield, errors='coerce').dropna().iloc[-1])
            macro_df.loc[macro_df['Country'] == 'United States', '10Y Yield (%)'] = us_10y
        except Exception as e:
            print(f"Could not refresh US 10Y yield for macro table: {e}")

        return macro_df[['Country', 'GDP Growth (%)', 'Inflation (%)', 'Unemployment (%)', '10Y Yield (%)']]

    def _fetch_fred_latest(self, series_id: str) -> Optional[float]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        try:
            text = subprocess.check_output(
                ['curl', '-sS', '--fail', '--max-time', '10', url],
                text=True,
                stderr=subprocess.DEVNULL
            )
            rows = list(csv.reader(io.StringIO(text)))
            for row in reversed(rows[1:]):
                if len(row) >= 2 and row[1] not in ('', '.', 'NA'):
                    return float(row[1])
        except Exception as e:
            print(f"FRED request failed for {series_id}: {e}")
        return None

    def _macro_cache_path(self) -> str:
        return os.path.join(tempfile.gettempdir(), 'global_macro_cache.json')

    def _load_macro_cache(self) -> Optional[pd.DataFrame]:
        path = self._macro_cache_path()
        try:
            if not os.path.exists(path):
                return None
            with open(path, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            if time.time() - float(payload.get('fetched_at', 0)) > 7 * 24 * 3600:
                return None
            df = pd.DataFrame(payload.get('records', []))
            required = ['Country', 'GDP Growth (%)', 'Inflation (%)', 'Unemployment (%)']
            if df.empty or not all(col in df.columns for col in required):
                return None
            return df[required]
        except Exception as e:
            print(f"Could not load macro cache: {e}")
            return None

    def _save_macro_cache(self, macro_df: pd.DataFrame) -> None:
        try:
            payload = {
                'fetched_at': time.time(),
                'records': macro_df[['Country', 'GDP Growth (%)', 'Inflation (%)', 'Unemployment (%)']].to_dict('records')
            }
            with open(self._macro_cache_path(), 'w', encoding='utf-8') as f:
                json.dump(payload, f)
        except Exception as e:
            print(f"Could not save macro cache: {e}")

    def download_with_retry(self, ticker: str, asset_name: str) -> Optional[pd.Series]:
        for attempt in range(3):
            try:
                df = yf.download(ticker, period="1y", progress=False)
                if not df.empty and len(df) > 50:
                    return df['Close']
            except Exception as e:
                time.sleep(1)
        return None

    def download_bond_data(self, bond_key: str) -> Optional[pd.Series]:
        url = self.bond_apis.get(bond_key)
        if not url:
            return None
        try:
            df = pd.read_csv(url, parse_dates=['DATE'])
            df = df.rename(columns={df.columns[1]: 'value'}).set_index('DATE')
            df = df[df['value'] != '.']
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            return df['value']
        except Exception as e:
            print(f"Bond data error for {bond_key}: {e}")
            return None

    def download_market_data(self) -> bool:
        """Download market data for chaos ratios"""
        try:
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
            market_data = self.market_downloader.download(start_date, end_date)
            
            if market_data is not None and not market_data.empty:
                self.market_data = market_data
                feature_engine = FirstPrinciplesFeatureEngine(self.market_data)
                self.chaos_ratios = feature_engine.build_features()
                print("Downloaded market data and calculated chaos ratios")
                return True
        except Exception as e:
            print(f"Error downloading market data: {e}")
        return False

    # ============================================================================
    # Timeframes
    # ============================================================================
    def get_live_data(self) -> Dict:
        """Get live data with improved timeframes: Weekly, Quarterly, YTD"""
        live_data = {}
        
        trading_days = {
            'weekly': 5,        # 1 week
            'quarterly': 63,    # ~3 months (21 trading days/month * 3)
        }
        
        for category, tickers in self.live_tickers.items():
            live_data[category] = {}
            for name, ticker in tickers.items():
                try:
                    stock = yf.Ticker(ticker)
                    # Get enough history for quarterly view
                    hist = stock.history(period="6mo")
                    
                    if not hist.empty and len(hist) > trading_days['quarterly']:
                        current_price = hist['Close'].iloc[-1]
                        
                        # Helper function to safely get price at offset
                        def get_price_at_offset(offset):
                            idx = min(offset, len(hist) - 1)
                            return hist['Close'].iloc[-idx-1] if len(hist) > idx else hist['Close'].iloc[0]
                        
                        # Weekly change (5 trading days) - cleaner signal
                        week_ago_price = get_price_at_offset(trading_days['weekly'])
                        weekly_change = ((current_price - week_ago_price) / week_ago_price) * 100
                        
                        # Quarterly change (63 trading days) - shows true trend
                        quarter_ago_price = get_price_at_offset(trading_days['quarterly'])
                        quarterly_change = ((current_price - quarter_ago_price) / quarter_ago_price) * 100
                        
                        # YTD performance
                        ytd_hist = stock.history(period="ytd")
                        if not ytd_hist.empty:
                            ytd_start = ytd_hist['Close'].iloc[0]
                            ytd_return = ((current_price - ytd_start) / ytd_start) * 100
                        else:
                            ytd_return = 0
                        
                        live_data[category][name] = {
                            'price': current_price,
                            'weekly_change': weekly_change,
                            'quarterly_change': quarterly_change,
                            'ytd_return': ytd_return
                        }
                except Exception as e:
                    print(f"Error downloading {ticker}: {e}")
                    continue
        
        return live_data

    def download_all_data(self):
        if self.last_download and (datetime.now() - self.last_download) < self.cache_duration:
            return
        
        downloaded = False
        for region in list(self.tickers.keys()):
            region_data = self.download_region_data(region)
            downloaded = downloaded or not region_data.empty
        
        # Download market data for chaos ratios
        downloaded = self.download_market_data() or downloaded
        
        if downloaded:
            self.last_download = datetime.now()

    def download_region_data(self, region: str) -> pd.DataFrame:
        if region not in self.tickers:
            return pd.DataFrame()
        
        region_data = pd.DataFrame()
        assets = self.tickers[region]
        
        for category, items in assets.items():
            for name, ticker in items.items():
                series = self.download_with_retry(ticker, name)
                if series is not None:
                    region_data[f"{category}_{name}"] = series
        
        # Add US-specific data
        if region == "United States":
            for key, col_name in [("US 10Y", "Rates_10Y Yield"), ("US 2Y", "Rates_2Y Yield")]:
                if col_name not in region_data:
                    s = self.download_bond_data(key)
                    if s is not None:
                        region_data[col_name] = s
        
        if region_data.empty:
            return pd.DataFrame()
        
        region_data = region_data.ffill().bfill()
        
        # Calculate derived metrics for US
        if region == "United States":
            if "Rates_10Y Yield" in region_data and "Rates_2Y Yield" in region_data:
                region_data["Yield_Spread"] = region_data["Rates_10Y Yield"] - region_data["Rates_2Y Yield"]
        
        self.data[region] = region_data
        return region_data

    def create_yield_curve_plot(self, region: str) -> go.Figure:
        if region not in self.data:
            fig = go.Figure()
            fig.add_annotation(text="No data available", x=0.5, y=0.5, showarrow=False)
            return fig
        
        df = self.data[region]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        has_yield_data = False
        
        if region == "United States":
            # Plot individual yields
            for col, name, color in [("Rates_10Y Yield", "10Y", "#4c9be8"), ("Rates_2Y Yield", "2Y", "#e8a33d")]:
                if col in df:
                    fig.add_trace(
                        go.Scatter(x=df.index, y=df[col], name=name, mode='lines', line=dict(color=color, width=1.8)),
                        secondary_y=False
                    )
                    has_yield_data = True
            
            # Plot spread
            if "Yield_Spread" in df:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df["Yield_Spread"], name="10Y-2Y Spread", 
                             line=dict(dash="dot", color="#e05252", width=1.5)),
                    secondary_y=True
                )
                fig.add_hline(y=0, line_dash="dash", line_color="#e05252", secondary_y=True)
        
        if not has_yield_data:
            fig.add_annotation(text="Yield data unavailable", x=0.5, y=0.5, showarrow=False)
        
        fig.update_layout(
            title=f"{region} Yield Curve Dynamics",
            yaxis_title="Yield (%)",
            hovermode="x unified",
            template="plotly_dark",
            height=420,
            paper_bgcolor="#161b22",
            plot_bgcolor="#161b22",
            font=dict(color="#e6edf3", family="Inter, Segoe UI, Arial, sans-serif", size=12),
            margin=dict(l=55, r=25, t=60, b=45),
        )
        fig.update_yaxes(gridcolor="#21262d", zeroline=False)
        fig.update_xaxes(gridcolor="#21262d", zeroline=False)
        
        if "Yield_Spread" in df:
            fig.update_yaxes(title_text="Spread (%)", secondary_y=True)
        
        return fig

    def create_market_plot(self, region: str) -> go.Figure:
        """Raw-price small-multiple chart for US equities and VIX."""
        empty = go.Figure(layout=dict(template="plotly_dark", height=360, paper_bgcolor="#161b22", plot_bgcolor="#161b22"))
        empty.add_annotation(text="No market data", x=0.5, y=0.5, showarrow=False)
        if region not in self.data:
            return empty

        df = self.data[region]
        if region != "United States":
            return empty

        panels = [
            ("S&P 500", "Equities_S&P 500", "#4c9be8", True),
            ("Nasdaq", "Equities_Nasdaq", "#e8a33d", True),
            ("Dow Jones", "Equities_Dow Jones", "#8b949e", True),
            ("Russell 2000", "Equities_Russell 2000", "#a78bfa", True),
            ("VIX", "Volatility_VIX", "#e05252", False),
        ]
        fig = make_subplots(
            rows=len(panels), cols=1, shared_xaxes=True,
            vertical_spacing=0.09, row_heights=[1, 1, 1, 1, 0.85],
            subplot_titles=[p[0] for p in panels],
        )
        for i, (title, col, color, add_ma) in enumerate(panels, start=1):
            if col not in df.columns:
                fig.add_annotation(text="No data", xref=f"x{i}", yref=f"y{i}", x=0.5, y=0.5, showarrow=False, font=dict(color="#8b949e"))
                continue
            s = df[col].dropna()
            if s.empty:
                fig.add_annotation(text="No data", xref=f"x{i}", yref=f"y{i}", x=0.5, y=0.5, showarrow=False, font=dict(color="#8b949e"))
                continue
            fig.add_trace(go.Scatter(x=s.index, y=s, name=title, mode="lines", line=dict(color=color, width=1.8), hovertemplate=f"{title}: %{{y:,.2f}}<extra></extra>"), row=i, col=1)
            if add_ma:
                fig.add_trace(go.Scatter(x=s.index, y=s.rolling(20).mean(), name="20D MA", mode="lines", line=dict(color="#8b949e", width=1.0, dash="dot"), hovertemplate="20D MA: %{y:,.2f}<extra></extra>"), row=i, col=1)
            if title == "VIX":
                fig.add_hline(y=20, line_dash="dot", line_color="#e8a33d", opacity=0.6, row=i, col=1)
                fig.add_hline(y=30, line_dash="dot", line_color="#e05252", opacity=0.6, row=i, col=1)

        fig.update_layout(
            template="plotly_dark", height=940, hovermode="x unified",
            paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            font=dict(color="#e6edf3", family="Inter, Segoe UI, Arial, sans-serif", size=12),
            margin=dict(l=55, r=25, t=70, b=45),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        )
        fig.update_annotations(font=dict(color="#e6edf3", size=13))
        fig.update_yaxes(gridcolor="#21262d", zeroline=False, showgrid=True)
        fig.update_xaxes(gridcolor="#21262d", zeroline=False)
        return fig

    # ============================================================================
    # Tables with Weekly, Quarterly, YTD
    # ============================================================================
    def create_live_performance_table(self, live_data: Dict) -> pd.DataFrame:
        """Create one combined performance table for sectors, commodities, and currencies."""
        rows = []
        for category, data in live_data.items():
            for name, metrics in data.items():
                rows.append({
                    'Category': category,
                    'Asset': name,
                    'Price/Rate': round(float(metrics['price']), 4 if category == 'Currencies' else 2),
                    'Weekly %': round(float(metrics['weekly_change']), 2),
                    'Quarterly %': round(float(metrics['quarterly_change']), 2),
                    'YTD %': round(float(metrics['ytd_return']), 2),
                })

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df.sort_values('YTD %', ascending=False).reset_index(drop=True)

    # ============================================================================
    # Macro ratios with Weekly, Quarterly, YTD
    # ============================================================================
    def create_chaos_ratios_table(self) -> pd.DataFrame:
        """Create chaos ratios table with weekly, quarterly, and YTD changes"""
        if self.chaos_ratios is None or self.chaos_ratios.empty:
            return pd.DataFrame({"Status": ["Chaos ratios not available"]})
        
        # Get latest values
        latest = self.chaos_ratios.iloc[-1]
        
        # Calculate historical indices
        total_days = len(self.chaos_ratios)
        idx_map = {
            'Prev_Week': min(5, total_days - 1),
            'Prev_Quarter': min(63, total_days - 1)  # 3 months of trading days
        }
        
        historical = {}
        for name, offset in idx_map.items():
            if offset > 0:
                historical[name] = self.chaos_ratios.iloc[-offset-1]
            else:
                historical[name] = latest
        
        # YTD start
        ytd_mask = self.chaos_ratios.index >= datetime(datetime.now().year, 1, 1)
        if ytd_mask.any():
            ytd_start = self.chaos_ratios[ytd_mask].iloc[0]
        else:
            ytd_start = self.chaos_ratios.iloc[0]
        
        # Calculate changes (FIXED: removed .abs())
        def pct_change(current, base):
            return (current - base) / base.replace(0, np.nan) * 100

        changes = pd.DataFrame({
            'Current': latest,
            'Weekly Δ%': pct_change(latest, historical['Prev_Week']),
            'Quarterly Δ%': pct_change(latest, historical['Prev_Quarter']),
            'YTD Δ%': pct_change(latest, ytd_start)
        }).replace([np.inf, -np.inf], np.nan).round(2)
        
        def format_pct(value, decimals=2):
            if pd.isna(value) or not np.isfinite(value):
                return "N/A"
            return f"{value:+.{decimals}f}%"
        
        # Format the output
        result = []
        descriptions = {
            'bonds_vs_equity': 'Bonds vs Equity (Safe haven demand)',
            'high_yield_spread': 'High Yield Spread (Credit risk)',
            'tips_vs_bonds': 'TIPS vs Bonds (Inflation expectations)',
            'cyclical_vs_def': 'Cyclical vs Defensive (Economic cycle)',
            'shipping_vs_ind': 'Shipping vs Industrials (Trade activity)',
            'china_tech_vs_us': 'China Tech vs US Tech (Decoupling)',
            'em_vs_dm': 'Emerging vs Developed Markets (Risk appetite)',
            'uranium_vs_energy': 'Uranium vs Energy (Nuclear sentiment)',
            'semis_vs_tech': 'Semis vs Tech (Innovation cycle)',
            'clean_vs_energy': 'Clean vs Traditional Energy (Transition)',
            'russell_vs_spx': 'Russell vs S&P 500 (Small cap risk)',
            'copper_vs_gold': 'Copper vs Gold (Growth vs Safety)',
            'copper_vs_oil': 'Copper vs Oil (Industrial vs Energy)'
        }
        
        for idx in latest.index:
            current_value = latest[idx]
            result.append({
                'Ratio': idx,
                'Description': descriptions.get(idx, ''),
                'Current': f"{current_value:.4f}" if pd.notna(current_value) else "N/A",
                'Weekly Δ%': format_pct(changes.loc[idx, 'Weekly Δ%']),
                'Quarterly Δ%': format_pct(changes.loc[idx, 'Quarterly Δ%']),
                'YTD Δ%': format_pct(changes.loc[idx, 'YTD Δ%'], decimals=1),
                'Signal': self._interpret_ratio(idx, current_value) if pd.notna(current_value) else "N/A"
            })
        
        return pd.DataFrame(result)
    
    def _interpret_ratio(self, ratio_name: str, current_value: float) -> str:
        """Add interpretation for chaos ratios based on current value and historical context"""
        
        interpretations = {
            'bonds_vs_equity': 'Risk-off' if current_value > 0.5 else 'Risk-on',
            'high_yield_spread': 'Credit stress' if current_value > 1.1 else 'Normal credit',
            'tips_vs_bonds': 'Inflation expectations rising' if current_value > 1.05 else 'Inflation stable',
            'cyclical_vs_def': 'Cyclical leadership' if current_value > 1 else 'Defensive leadership',
            'shipping_vs_ind': 'Strong trade' if current_value > 1 else 'Weak trade',
            'china_tech_vs_us': 'Decoupling' if current_value < 0.8 else 'Integrated',
            'em_vs_dm': 'Risk-on EM' if current_value > 1 else 'Risk-off EM',
            'uranium_vs_energy': 'Nuclear focus' if current_value > 1 else 'Traditional energy',
            'semis_vs_tech': 'Innovation cycle' if current_value > 1 else 'Tech maturation',
            'clean_vs_energy': 'Energy transition' if current_value > 1 else 'Traditional energy preference',
            'russell_vs_spx': 'Small cap strength' if current_value > 1 else 'Large cap safety',
            'copper_vs_gold': 'Growth preference' if current_value > 1 else 'Safety preference',
            'copper_vs_oil': 'Industrial demand' if current_value > 1 else 'Energy demand'
        }
        
        return interpretations.get(ratio_name, 'Neutral')

    def create_market_summary(self, live_data: Dict) -> pd.DataFrame:
        """Create a market summary table with key metrics"""
        summary_data = []
        
        # Extract key market indicators
        if 'Sectors' in live_data:
            sectors_df = pd.DataFrame(live_data['Sectors']).T
            if not sectors_df.empty:
                best_sector = sectors_df.loc[sectors_df['ytd_return'].idxmax()]
                worst_sector = sectors_df.loc[sectors_df['ytd_return'].idxmin()]
                
                summary_data.append({
                    'Metric': 'Best Sector YTD',
                    'Value': f"{best_sector.name} ({best_sector['ytd_return']:+.1f}%)"
                })
                summary_data.append({
                    'Metric': 'Worst Sector YTD',
                    'Value': f"{worst_sector.name} ({worst_sector['ytd_return']:+.1f}%)"
                })
        
        if 'Commodities' in live_data:
            comm_df = pd.DataFrame(live_data['Commodities']).T
            if not comm_df.empty:
                best_comm = comm_df.loc[comm_df['ytd_return'].idxmax()]
                worst_comm = comm_df.loc[comm_df['ytd_return'].idxmin()]
                
                summary_data.append({
                    'Metric': 'Best Commodity YTD',
                    'Value': f"{best_comm.name} ({best_comm['ytd_return']:+.1f}%)"
                })
                summary_data.append({
                    'Metric': 'Worst Commodity YTD',
                    'Value': f"{worst_comm.name} ({worst_comm['ytd_return']:+.1f}%)"
                })
        
        # Add VIX if available
        if "United States" in self.data and "Volatility_VIX" in self.data["United States"].columns:
            vix = self.data["United States"]["Volatility_VIX"].iloc[-1]
            vix_status = "Normal" if vix < 20 else "Elevated" if vix < 30 else "High Fear"
            summary_data.append({
                'Metric': 'VIX',
                'Value': f"{vix:.2f} ({vix_status})"
            })
        
        # Add yield spread if available
        if "United States" in self.data and "Yield_Spread" in self.data["United States"].columns:
            spread = self.data["United States"]["Yield_Spread"].iloc[-1]
            spread_status = "Inverted (Recession Signal)" if spread < 0 else "Normal"
            summary_data.append({
                'Metric': '10Y-2Y Spread',
                'Value': f"{spread:.2f}% ({spread_status})"
            })
        
        return pd.DataFrame(summary_data)

    def create_macro_dashboard(self) -> go.Figure:
        """Create macro economic dashboard from loaded CSV"""
        macro_df = self.macro_data
        if macro_df.empty:
            fig = go.Figure()
            fig.add_annotation(text="Macro data not available", 
                             x=0.5, y=0.5, showarrow=False, font=dict(size=16))
            return fig
        
        country_codes = macro_df['Country'].map({
            'United States': 'USA',
            'France': 'FR',
            'Spain': 'SPN',
            'China': 'CHN',
            'South Korea': 'KOR',
            'Canada': 'CAN',
            'Brazil': 'BRA'
        }).fillna(macro_df['Country'])
        
        # Create subplots WITHOUT titles at top
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('', '', '', ''),  
            vertical_spacing=0.1
        )
        
        try:
            # GDP Growth - extract numeric value from strings like "3.3 (Q2 ann.)"
            if 'Country' in macro_df.columns and 'GDP Growth (%)' in macro_df.columns:
                gdp_clean = macro_df['GDP Growth (%)'].astype(str).str.extract(r'([-+]?\d*\.?\d+)')[0].astype(float)
                fig.add_trace(
                    go.Bar(x=country_codes, y=gdp_clean, 
                           name='GDP Growth', marker_color='#4c9be8'),
                    row=1, col=1
                )
                # Set y-axis title for this subplot
                fig.update_yaxes(title_text='GDP Growth (%)', row=1, col=1)
    
            # Inflation
            if 'Country' in macro_df.columns and 'Inflation (%)' in macro_df.columns:
                fig.add_trace(
                    go.Bar(x=country_codes, y=macro_df['Inflation (%)'].astype(float), 
                           name='Inflation', marker_color='#e8a33d'),
                    row=1, col=2
                )
                fig.update_yaxes(title_text='Inflation (%)', row=1, col=2)
    
            # 10Y Yields
            if 'Country' in macro_df.columns and '10Y Yield (%)' in macro_df.columns:
                fig.add_trace(
                    go.Bar(x=country_codes, y=macro_df['10Y Yield (%)'].astype(float), 
                           name='10Y Yield', marker_color='#3fbf7f'),
                    row=2, col=1
                )
                fig.update_yaxes(title_text='10Y Yields (%)', row=2, col=1)
    
            # Unemployment
            if 'Country' in macro_df.columns and 'Unemployment (%)' in macro_df.columns:
                fig.add_trace(
                    go.Bar(x=country_codes, y=macro_df['Unemployment (%)'].astype(float), 
                           name='Unemployment', marker_color='#e05252'),
                    row=2, col=2
                )
                fig.update_yaxes(title_text='Unemployment (%)', row=2, col=2)
    
        except Exception as e:
            print(f"Error creating macro dashboard: {e}")
        
        fig.update_layout(
            title="<b>Global Macro Economic Indicators</b>",
            template="plotly_dark",
            height=500,
            showlegend=False,  # Optional: enable legend (each bar has a name)
            paper_bgcolor="#161b22",
            plot_bgcolor="#161b22",
            font=dict(color="#e6edf3", family="Inter, Segoe UI, Arial, sans-serif", size=12),
            margin=dict(l=55, r=25, t=60, b=45),
        )
        fig.update_yaxes(gridcolor="#21262d", zeroline=False)
        fig.update_xaxes(gridcolor="#21262d", zeroline=False)
    
        # Optional: adjust font size of y-axis titles if needed
        fig.update_yaxes(title_font=dict(size=10))
    
        return fig

    # ============================================================================
    # Markdown report with Weekly, Quarterly, YTD
    # ============================================================================
    def generate_markdown_report(self, live_data: Dict, macro_data: pd.DataFrame) -> str:
        """Generate a comprehensive markdown report from all data for LLM consumption"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        markdown = f"# Global Macro Dashboard Report\n"
        markdown += f"**Generated:** {timestamp}\n\n"
        markdown += "*Using Weekly (5-day) and Quarterly (63-day) timeframes for clearer signals*\n\n"
        
        # Add market summary section
        markdown += "## Market Summary\n\n"
        
        # Add yield curve data from US data
        if "United States" in self.data:
            us_data = self.data["United States"]
            if "Rates_10Y Yield" in us_data.columns and "Rates_2Y Yield" in us_data.columns:
                latest_10y = us_data["Rates_10Y Yield"].iloc[-1]
                latest_2y = us_data["Rates_2Y Yield"].iloc[-1]
                spread = latest_10y - latest_2y
                
                markdown += "### US Treasury Yields\n"
                markdown += f"- **10-Year Yield:** {latest_10y:.2f}%\n"
                markdown += f"- **2-Year Yield:** {latest_2y:.2f}%\n"
                markdown += f"- **10Y-2Y Spread:** {spread:.2f}%"
                if spread < 0:
                    markdown += " (Inverted Curve - Recession Signal)\n\n"
                else:
                    markdown += "\n\n"
            
            # Add equity data
            if "Equities_S&P 500" in us_data.columns:
                sp500_current = us_data["Equities_S&P 500"].iloc[-1]
                sp500_ma20 = us_data["Equities_S&P 500"].rolling(20).mean().iloc[-1]
                markdown += "### US Equities\n"
                markdown += f"- **S&P 500:** {sp500_current:.2f}\n"
                markdown += f"- **S&P 500 20-Day MA:** {sp500_ma20:.2f}\n"
                
                # VIX data
                if "Volatility_VIX" in us_data.columns:
                    vix_current = us_data["Volatility_VIX"].iloc[-1]
                    vix_status = "Normal" if vix_current < 20 else "Elevated" if vix_current < 30 else "High Fear"
                    markdown += f"- **VIX:** {vix_current:.2f} ({vix_status})\n\n"
        
        # Chaos Ratios section with improved timeframes
        if self.chaos_ratios is not None and not self.chaos_ratios.empty:
            markdown += "## Chaos Ratios (First Principles Features)\n\n"
            markdown += "| Ratio | Description | Current | Weekly Δ% | Quarterly Δ% | YTD Δ% | Signal |\n"
            markdown += "|-------|-------------|---------|-----------|--------------|--------|--------|\n"
            
            # Get the enhanced ratios table
            ratios_df = self.create_chaos_ratios_table()
            
            for _, row in ratios_df.iterrows():
                markdown += f"| {row['Ratio']} | {row['Description']} | {row['Current']} | {row['Weekly Δ%']} | {row['Quarterly Δ%']} | {row['YTD Δ%']} | {row['Signal']} |\n"
            
            markdown += "\n"
        
        # Live performance tables with improved timeframes
        for category, data in live_data.items():
            if data:
                markdown += f"## {category} Performance\n\n"
                
                # Create header
                if category == 'Currencies':
                    markdown += "| Asset | Rate | Weekly Δ% | Quarterly Δ% | YTD % |\n"
                    markdown += "|-------|------|-----------|--------------|-------|\n"
                else:
                    markdown += "| Asset | Price | Weekly Δ% | Quarterly Δ% | YTD % |\n"
                    markdown += "|-------|-------|-----------|--------------|-------|\n"
                
                # Add rows
                for name, metrics in data.items():
                    if category == 'Currencies':
                        markdown += f"| {name} | {metrics['price']:.4f} | {metrics['weekly_change']:+.2f}% | {metrics['quarterly_change']:+.2f}% | {metrics['ytd_return']:+.1f}% |\n"
                    else:
                        markdown += f"| {name} | ${metrics['price']:.2f} | {metrics['weekly_change']:+.2f}% | {metrics['quarterly_change']:+.2f}% | {metrics['ytd_return']:+.1f}% |\n"
                
                markdown += "\n"
        
        # Macro data table
        if not macro_data.empty:
            markdown += "## Global Macro Indicators\n\n"
            
            headers = list(macro_data.columns)
            markdown += "| " + " | ".join(headers) + " |\n"
            markdown += "|" + "|".join(["---" for _ in headers]) + "|\n"
            
            for idx, row in macro_data.head(10).iterrows():
                row_values = []
                for col in headers:
                    val = row[col]
                    if isinstance(val, (int, float)):
                        if isinstance(val, float):
                            row_values.append(f"{val:.2f}")
                        else:
                            row_values.append(str(val))
                    else:
                        row_values.append(str(val)[:30])
                markdown += "| " + " | ".join(row_values) + " |\n"
            
            if len(macro_data) > 10:
                markdown += f"\n*... and {len(macro_data) - 10} more rows*\n\n"
            else:
                markdown += "\n"
        
        # Key insights with trend analysis
        markdown += "## Key Insights & Trends\n\n"
        
        # Add chaos ratio trend insights
        if self.chaos_ratios is not None and not self.chaos_ratios.empty:
            markdown += "### Chaos Ratio Trends\n"
            ratios_df = self.create_chaos_ratios_table()
            
            # Find strongest trends
            weekly_movers = ratios_df.copy()
            weekly_movers['Weekly_Num'] = pd.to_numeric(
                weekly_movers['Weekly Δ%'].str.replace('%', '').str.replace('+', ''),
                errors='coerce'
            ).replace([np.inf, -np.inf], np.nan)
            weekly_movers = weekly_movers.dropna(subset=['Weekly_Num'])
            
            if not weekly_movers.empty:
                top_mover = weekly_movers.loc[weekly_movers['Weekly_Num'].idxmax()]
                bottom_mover = weekly_movers.loc[weekly_movers['Weekly_Num'].idxmin()]
                markdown += f"- **Strongest Weekly Move:** {top_mover['Ratio']} ({top_mover['Weekly Δ%']}) - {top_mover['Signal']}\n"
                markdown += f"- **Weakest Weekly Move:** {bottom_mover['Ratio']} ({bottom_mover['Weekly Δ%']}) - {bottom_mover['Signal']}\n\n"
        
        # Sector trends
        if 'Sectors' in live_data and live_data['Sectors']:
            sectors_dict = live_data['Sectors']
            if sectors_dict:
                sectors_list = [(name, data['ytd_return']) for name, data in sectors_dict.items()]
                sectors_list.sort(key=lambda x: x[1], reverse=True)
                
                # Find quarterly leaders (medium-term trend)
                quarterly_sectors = [(name, data['quarterly_change']) for name, data in sectors_dict.items()]
                quarterly_sectors.sort(key=lambda x: x[1], reverse=True)
                
                # Find weekly leaders (short-term momentum)
                weekly_sectors = [(name, data['weekly_change']) for name, data in sectors_dict.items()]
                weekly_sectors.sort(key=lambda x: x[1], reverse=True)
                
                markdown += f"### Sector Performance\n"
                markdown += f"- **Best YTD:** {sectors_list[0][0]} ({sectors_list[0][1]:+.1f}%)\n"
                markdown += f"- **Best Quarterly Trend:** {quarterly_sectors[0][0]} ({quarterly_sectors[0][1]:+.2f}%)\n"
                markdown += f"- **Weekly Momentum:** {weekly_sectors[0][0]} ({weekly_sectors[0][1]:+.2f}%)\n\n"
        
        # Commodity trends
        if 'Commodities' in live_data and live_data['Commodities']:
            comm_dict = live_data['Commodities']
            if comm_dict:
                comm_list = [(name, data['ytd_return']) for name, data in comm_dict.items()]
                comm_list.sort(key=lambda x: x[1], reverse=True)
                
                quarterly_comm = [(name, data['quarterly_change']) for name, data in comm_dict.items()]
                quarterly_comm.sort(key=lambda x: x[1], reverse=True)
                
                markdown += f"### Commodity Performance\n"
                markdown += f"- **Best YTD:** {comm_list[0][0]} ({comm_list[0][1]:+.1f}%)\n"
                markdown += f"- **Best Quarterly Trend:** {quarterly_comm[0][0]} ({quarterly_comm[0][1]:+.2f}%)\n\n"
        
        # Add timestamp
        markdown += f"\n---\n*Report generated by Global Macro Dashboard at {timestamp}*\n"
        
        return markdown


# ============================================================================
# GRADIO UI - FIXED WITH WORKING DOWNLOAD
# ============================================================================

# Initialize analyzer
analyzer = EnhancedMacroAnalyzer()

def analyze_all():
    try:
        # Download market data
        analyzer.download_all_data()
        
        # Get live data
        live_data = analyzer.get_live_data()
        
        # Create combined live performance table
        live_performance = analyzer.create_live_performance_table(live_data)
        
        # Create chaos ratios table
        chaos_ratios_table = analyzer.create_chaos_ratios_table()
        
        # Create market summary
        market_summary = analyzer.create_market_summary(live_data)
        
        # Create plots
        us_yield_plot = analyzer.create_yield_curve_plot("United States")
        us_market_plot = analyzer.create_market_plot("United States")
        macro_dashboard = analyzer.create_macro_dashboard()
        macro_table = analyzer.macro_data
        
        # Generate markdown report
        markdown_report = analyzer.generate_markdown_report(live_data, macro_table)
        
        return [
            us_yield_plot,
            us_market_plot,
            macro_dashboard,
            macro_table,
            live_performance,
            chaos_ratios_table,
            market_summary,
            markdown_report
        ]
        
    except Exception as e:
        print(f"Error in analysis: {str(e)}")
        empty_fig = go.Figure()
        empty_fig.add_annotation(text=f"Error: {str(e)[:100]}", x=0.5, y=0.5, showarrow=False)
        empty_df = pd.DataFrame({"Error": [str(e)]})
        empty_markdown = f"# Error Report\n\nAn error occurred during analysis:\n```\n{str(e)}\n```"
        
        return [empty_fig, empty_fig, empty_fig, empty_df, empty_df, empty_df, empty_df, empty_markdown]


def download_markdown(markdown_content):
    """Create a downloadable markdown file"""
    if not markdown_content or markdown_content.startswith("# Error"):
        markdown_content = "# No Data Available\n\nPlease update the data first."
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"macro_dashboard_report_{timestamp}.md"
    
    # Create a temporary file
    temp_dir = tempfile.gettempdir()
    file_path = os.path.join(temp_dir, filename)
    
    # Write content to file
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    # Return the file path - Gradio will serve it
    return file_path


def _regime_display_name(key: str) -> str:
    inverse = {v: k for k, v in sector_screener.REGIME_KEY_MAP.items()}
    return inverse.get(key, key)


def build_regime_summary(result: dict) -> str:
    probs = result.get("regime_probabilities") or {}
    active = result.get("active_regimes") or []
    lines = [f"**Active regimes:** {', '.join(active) or 'none'}", ""]
    for key, value in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"- {_regime_display_name(key)}: {float(value) * 100:.1f}%")
    return "\n".join(lines)


def _default_sector(df: pd.DataFrame) -> str:
    if df.empty or "sector" not in df.columns:
        return sector_screener.SECTOR_ORDER[0]
    present_set = set(df["sector"].unique())
    present = [s for s in sector_screener.SECTOR_ORDER if s in present_set]
    if "Other" in present_set and "Other" not in present:
        present.append("Other")
    return present[0] if present else sector_screener.SECTOR_ORDER[0]


def update_sector_pulse(sector: str, df):
    try:
        if df is None or getattr(df, "empty", True):
            return go.Figure()
        return sector_screener.plot_sector_pulse(df, sector)
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error: {str(e)[:120]}", x=0.5, y=0.5, showarrow=False)
        return fig


def run_subsector_screener():
    """Run the subsector screener and return Gradio-safe outputs."""
    try:
        output_dir = Path(tempfile.gettempdir()) / "subsector_screener"
        result = sector_screener.run(output_dir=output_dir)
        df = result.get("dataframe", pd.DataFrame())
        display_df = df.copy()
        if "fit_regimes" in display_df.columns:
            display_df["fit_regimes"] = display_df["fit_regimes"].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else (x or "")
            )

        regimes = ", ".join(result.get("active_regimes", [])) or "none"
        status = f"Screener completed. Active regimes: **{regimes}**."
        if df.empty:
            status += " No subsector rows were produced."

        csv_path = result.get("csv_path")
        html_path = result.get("html_path")
        regime_donut = result.get("regime_donut") or go.Figure()
        macro_table = result.get("macro_table", pd.DataFrame())
        regime_summary = build_regime_summary(result)
        pulse_fig = sector_screener.plot_sector_pulse(display_df, _default_sector(display_df)) if not display_df.empty else go.Figure()
        heatmap_fig = result.get("returns_heatmap") or go.Figure()
        top_quality = result.get("top_quality_df", pd.DataFrame()).copy()
        if "fit_regimes" in top_quality.columns:
            top_quality["fit_regimes"] = top_quality["fit_regimes"].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else (x or "")
            )

        return (
            display_df,
            status,
            str(csv_path) if csv_path else None,
            str(html_path) if html_path else None,
            regime_donut,
            macro_table,
            regime_summary,
            pulse_fig,
            heatmap_fig,
            top_quality,
        )
    except Exception as e:
        logger.exception("Subsector screener failed")
        empty_fig = go.Figure()
        empty_fig.add_annotation(text=f"Error: {str(e)[:120]}", x=0.5, y=0.5, showarrow=False)
        return (
            pd.DataFrame({"Error": [str(e)]}),
            f"**Screener error:** {e}",
            None,
            None,
            empty_fig,
            pd.DataFrame(),
            f"**Regime error:** {e}",
            empty_fig,
            empty_fig,
            pd.DataFrame(),
        )

# Gradio UI
custom_css = """
:root { color-scheme: dark; }
body, .gradio-container {
    background: #0d1117 !important;
    color: #e6edf3;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}
.gradio-container { padding: 20px 24px 40px; }
.gr-markdown h1 { font-size: 1.55rem; font-weight: 650; margin: 0 0 4px; color: #e6edf3; letter-spacing: -0.02em; }
.gr-markdown h2 { font-size: 1.1rem; font-weight: 600; margin: 14px 0 6px; color: #e6edf3; }
.gr-markdown h3 { font-size: 0.95rem; font-weight: 600; margin: 10px 0 4px; color: #e6edf3; }
.gr-markdown p, .gr-markdown li { color: #8b949e; font-size: 0.9rem; line-height: 1.5; }
.gr-markdown code { background: #21262d; padding: 2px 6px; border-radius: 6px; color: #e6edf3; }
.gr-markdown hr, hr { border-color: #21262d; }
.tab-nav, .gr-tabs { background: #161b22; border: 1px solid #21262d; border-radius: 12px; padding: 6px; }
.tab-nav button, .tab-nav .tabitem, .tabitem { color: #8b949e; border-radius: 8px; padding: 8px 14px; font-weight: 500; }
.tab-nav button.selected, .tab-nav .selected, .tabitem.selected { background: #21262d; color: #e6edf3; }
.block, .form, .gr-dataframe, .gr-plot, .gr-file, .gr-accordion, .gr-dropdown, .gr-slider, .gr-textbox { background: #161b22 !important; border: 1px solid #21262d !important; border-radius: 12px !important; }
.label, .gr-form label, label { color: #8b949e !important; font-size: 0.78rem !important; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
.gr-button { background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; font-weight: 500; }
.gr-button.primary, .gr-button[variant="primary"] { background: #4c9be8; color: #0d1117; border-color: #4c9be8; }
.gr-button.secondary, .gr-button[variant="secondary"] { background: #161b22; color: #e6edf3; }
.gr-button:hover { filter: brightness(1.12); }
.gr-dataframe table { background: #161b22; color: #e6edf3; }
.gr-dataframe th { background: #21262d; color: #8b949e; border-color: #21262d; }
.gr-dataframe td { border-color: #21262d; color: #e6edf3; }
.gr-dataframe .cell { color: #e6edf3; }
.gr-plot { background: #161b22; }
.gr-file { background: #161b22; }
.gr-file input, .gr-file button { color: #e6edf3; }
.gr-accordion { background: #161b22; }
.gr-dropdown input, .gr-dropdown select, input, select, textarea { background: #0d1117; color: #e6edf3; border-color: #30363d; }
.gr-status, .gr-markdown { color: #e6edf3; }
"""

with gr.Blocks(title="Global Macro Dashboard", theme=gr.themes.Monochrome(), css=custom_css) as demo:
    gr.Markdown("# Global Macro Dashboard\n### Weekly & Quarterly Trends for Clearer Signals")
    
    with gr.Row():
        update_btn = gr.Button("Update All Data", variant="primary", size="lg")
    
    with gr.Tabs():
        with gr.Tab("Market Regime"):
            gr.Markdown("### Macro Regime & Screener Context")
            gr.Markdown("Use **Update All Data** to estimate the current macro regime, refresh regime probabilities, and update subsector analytics.")
            regime_summary = gr.Markdown()
            with gr.Row():
                regime_donut = gr.Plot(label="Regime Probabilities")
                regime_macro = gr.DataFrame(label="Macro Regime Inputs")

        with gr.Tab("US Market Overview"):
            gr.Markdown("### US Equity Markets & Volatility")
            gr.Markdown("Raw daily closes for major US indices with a 20-day moving average; VIX is shown on its own scale.")
            market_plot = gr.Plot()
        
        with gr.Tab("US Yield Curve"):
            gr.Markdown("### US Treasury Yield Curve Analysis")
            yield_plot = gr.Plot()
        
        with gr.Tab("Macro Dashboard"):
            gr.Markdown("### Global Economic Indicators")
            macro_dashboard = gr.Plot()
            gr.Markdown("### Macro Data Table")
            macro_table = gr.DataFrame(label="Global Macro Data")
        
        with gr.Tab("Subsector Screener"):
            gr.Markdown("### Subsector Momentum & Quality Screener")
            gr.Markdown("3/6/12-day momentum, fundamentals, breadth, and regime-fit scoring across the configured subsector universe. Use **Update All Data** to refresh.")
            sector_selector = gr.Dropdown(
                choices=list(sector_screener.SECTOR_ORDER) + ["Other"],
                value=sector_screener.SECTOR_ORDER[0],
                label="Sector",
            )
            screener_status = gr.Markdown()
            screener_pulse = gr.Plot(label="Sector Pulse")
            screener_heatmap = gr.Plot(label="Returns Heatmap")
            screener_df = gr.DataFrame(label="Subsector Snapshots", wrap=True)
            screener_top_quality = gr.DataFrame(label="Top Quality Momentum")
            with gr.Row():
                screener_csv = gr.File(label="Download subsector_screener.csv")
                screener_html = gr.File(label="Download subsector_screener.html")

        with gr.Tab("Live Performance"):
            gr.Markdown("### Market Summary (Weekly & Quarterly Trends)")
            market_summary = gr.DataFrame(label="Key Market Indicators")

            with gr.Accordion("Chaos Ratios", open=False):
                chaos_ratios = gr.DataFrame(label="Chaos Ratios - Weekly, Quarterly, YTD")

            with gr.Accordion("Live Performance", open=True):
                gr.Markdown("Combined sector, commodity, and currency performance.")
                live_performance = gr.DataFrame(label="Sectors, Commodities & Currencies")

            gr.Markdown("---")
            gr.Markdown("### Download Data for LLM")
            gr.Markdown("Download comprehensive markdown report optimized for LLM analysis")
            
            with gr.Row():
                download_btn = gr.Button("Download Markdown Report", variant="secondary", size="lg")
                download_output = gr.File(label="Download Report", visible=False)
            
            # Hidden state to store markdown content
            markdown_state = gr.State()

    # Event handlers
    def update_and_store():
        return analyze_all()

    def update_everything():
        return list(analyze_all()) + list(run_subsector_screener())
    
    def handle_download(markdown_content):
        """Handle download and return file"""
        if not markdown_content:
            markdown_content = "# No Data Available\n\nPlease update the data first."
        
        # Create the downloadable file
        file_path = download_markdown(markdown_content)
        
        # Return the file and make the output visible
        return gr.File(value=file_path, visible=True)
    
    screener_outputs = [
        screener_df, screener_status, screener_csv, screener_html,
        regime_donut, regime_macro, regime_summary,
        screener_pulse, screener_heatmap, screener_top_quality,
    ]
    all_outputs = [
        yield_plot, market_plot, macro_dashboard,
        macro_table, live_performance, chaos_ratios,
        market_summary, markdown_state,
    ] + screener_outputs

    update_btn.click(update_everything, outputs=all_outputs)

    download_btn.click(
        handle_download,
        inputs=[markdown_state],
        outputs=[download_output]
    )

    sector_selector.change(
        update_sector_pulse,
        inputs=[sector_selector, screener_df],
        outputs=[screener_pulse],
    )

    # Load initial data
    demo.load(
        update_and_store,
        outputs=[
            yield_plot, market_plot, macro_dashboard,
            macro_table, live_performance, chaos_ratios,
            market_summary, markdown_state
        ]
    )

if __name__ == "__main__":
    demo.launch()