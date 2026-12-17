# yft_max/yft_screener.py

"""
Yahoo Finance Market Data Scraper - Lightweight Edition
No CLI dependencies. Configure settings directly in the main block.
"""

import os
import sys
import time
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional



import logging
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)







class YahooFinanceAPI:
    """Fetch market data using Yahoo Finance's internal screener API."""

    API_URL = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"

    SCREENERS = {
        "Most Active": {"primary": "MOST_ACTIVES", "fallback": "most_actives"},
        "Top Gainers": {"primary": "DAY_GAINERS", "fallback": "day_gainers"},
        "Top Losers": {"primary": "DAY_LOSERS", "fallback": "day_losers"},
        "52 Week Gainers": {
            "primary": "FIFTY_TWO_WK_GAINERS",
            "fallback": "fifty_two_wk_gainers",
        },
        "52 Week Losers": {
            "primary": "FIFTY_TWO_WK_LOSERS",
            "fallback": "fifty_two_wk_losers",
        },
    }

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Origin": "https://finance.yahoo.com",
                "Referer": "https://finance.yahoo.com/",
            }
        )

    def fetch_screener(
        self, screener_config: dict, count: int = 100
    ) -> Optional[pd.DataFrame]:
        """Fetch data for a specific screener category with fallback support."""
        for screener_id in [
            screener_config["primary"],
            screener_config.get("fallback"),
        ]:
            if not screener_id:
                continue
            try:
                params = {
                    "scrIds": screener_id,
                    "count": count,
                    "fmt": "json",
                    "lang": "en-US",
                    "region": "US",
                }
                response = self.session.get(self.API_URL, params=params, timeout=15)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                data = response.json()

                if (
                    "finance" not in data
                    or "result" not in data["finance"]
                    or not data["finance"]["result"]
                ):
                    continue

                quotes = data["finance"]["result"][0].get("quotes", [])
                if not quotes:
                    continue

                df = pd.DataFrame(quotes)
                return self._process_dataframe(df)
            except Exception:
                continue
        return None

    def _process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select, rename, and format columns for display."""
        column_map = {
            "symbol": "Symbol",
            "shortName": "Name",
            "regularMarketPrice": "Price",
            "regularMarketChange": "Change",
            "regularMarketChangePercent": "Change %",
            "regularMarketVolume": "Volume",
            "marketCap": "Market Cap",
            "fiftyTwoWeekHigh": "52W High",
            "fiftyTwoWeekLow": "52W Low",
        }
        available_cols = {k: v for k, v in column_map.items() if k in df.columns}
        if not available_cols:
            return pd.DataFrame()

        df = df.rename(columns=available_cols)[list(available_cols.values())]
        self._format_columns(df)
        return df

    @staticmethod
    def _format_columns(df: pd.DataFrame) -> None:
        """Format numeric columns for human-readable display (in-place)."""
        if "Change %" in df.columns:
            df["Change %"] = df["Change %"].apply(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A"
            )
        for col in ["Price", "52W High", "52W Low"]:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: f"${x:.2f}"
                    if pd.notna(x) and isinstance(x, (int, float))
                    else "N/A"
                )
        for col in ["Volume", "Market Cap"]:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: f"{int(x):,}"
                    if pd.notna(x) and isinstance(x, (int, float))
                    else "N/A"
                )

    def scrape_all(self, count: int = 100, quiet: bool = False) -> Dict[str, pd.DataFrame]:
        """Fetch data for all configured screener categories."""
        results = {}
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if not quiet:
            print(f"\n{'='*70}")
            print(f"📊 Yahoo Finance Market Analysis - {timestamp}")
            print(f"{'='*70}\n")

        for category, config in self.SCREENERS.items():
            if not quiet:
                print(f"📈 Fetching {category}...")
            
            df = self.fetch_screener(config, count=count)

            if df is not None and not df.empty:
                results[category] = df
                if not quiet:
                    print(f"   ✓ Retrieved {len(df)} stocks")
            
            time.sleep(0.5)

        return results


def display_results(results: Dict[str, pd.DataFrame], max_rows: int = 5) -> None:
    """Display results in formatted console output."""
    if not results:
        print("⚠️  No data to display.")
        return

    print(f"\n{'='*70}")
    print("📊 MARKET SUMMARY")
    print(f"{'='*70}\n")

    key_cols = ["Symbol", "Name", "Price", "Change", "Change %", "Volume"]

    for category, df in results.items():
        print(f"📈 {category}")
        print("-" * 70)
        available_cols = [c for c in key_cols if c in df.columns]
        display_df = df[available_cols] if available_cols else df
        print(display_df.head(max_rows).to_string(index=False))
        if len(df) > max_rows:
            print(f"\n   ... and {len(df) - max_rows} more rows")
        print()


def save_results(
    results: Dict[str, pd.DataFrame],
    output_dir: str,
    save_csv: bool,
    save_md: bool,
    timestamp: str,
    quiet: bool = False,
) -> List[str]:
    """Save results to specified formats and directory."""
    date_str = datetime.now().strftime("%Y%m%d")
    saved_files = []
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not results:
        return saved_files

    if not quiet:
        print(f"\n{'='*70}")
        print("💾 Saving data...")
        print("-" * 70)

    md_content = f"# Yahoo Finance Market Analysis\n\n**Generated:** {timestamp}\n\n---\n\n"

    for category, df in results.items():
        safe_name = category.replace(" ", "_").lower()

        if save_csv:
            csv_path = os.path.join(output_dir, f"{safe_name}_{date_str}.csv")
            df_raw = df.copy()
            for col in df_raw.columns:
                if df_raw[col].dtype == "object":
                    df_raw[col] = df_raw[col].astype(str).str.replace(r"[$%,]", "", regex=True)
            df_raw.to_csv(csv_path, index=False)
            saved_files.append(csv_path)
            if not quiet:
                print(f"  ✅ Saved CSV: {csv_path}")

        if save_md:
            md_content += f"## {category}\n\n{df.to_markdown(index=False)}\n\n---\n\n"

    if save_md:
        md_path = os.path.join(output_dir, f"yahoo_markets_{date_str}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        saved_files.append(md_path)
        if not quiet:
            print(f"  ✅ Saved Markdown: {md_path}")

    return saved_files


def run_extraction(
    count: int = 100,
    output_dir: str = "./market_data",
    output_format: str = "both",
    quiet: bool = False
):
    """
    Core execution logic.
    
    Parameters:
    - count: Number of tickers per category.
    - output_dir: Folder to save files.
    - output_format: 'both', 'csv', or 'md'.
    - quiet: Suppress detailed logs.
    """
    if output_format not in ["both", "csv", "md"]:
        raise ValueError("output_format must be 'both', 'csv', or 'md'")

    save_csv = output_format in ["both", "csv"]
    save_md = output_format in ["both", "md"]

    api = YahooFinanceAPI()
    results = api.scrape_all(count=count, quiet=quiet)

    if not quiet:
        display_results(results, max_rows=5)

    if results:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        saved = save_results(
            results, output_dir=output_dir, save_csv=save_csv, 
            save_md=save_md, timestamp=timestamp, quiet=quiet
        )
        
        msg = f"✅ Complete. {len(saved)} files saved to '{output_dir}'"
        print(msg if quiet else f"\n{'='*70}\n{msg}\n{'='*70}")
    else:
        if not quiet:
            print("\n❌ No data retrieved.")
        sys.exit(1)


'''
# Usage example
from yft_max import run_extraction
run_extraction(
    count=100,              # Change this to fetch more/fewer stocks (e.g., 50, 200)
    output_dir="./docs", # Change this to save files elsewhere
    output_format="md",   # Options: "both", "csv", or "md"
    quiet=False             # Set to True to hide detailed logs
)
'''





# Ticker Screener

class TickerScreener:
    
    API_URL = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        })
    
    def fetch(self, screener_id, count=200):
        """Fetch screener data"""
        try:
            params = {"scrIds": screener_id, "count": count, "fmt": "json"}
            resp = self.session.get(self.API_URL, params=params, timeout=15)
            data = resp.json()
            quotes = data["finance"]["result"][0].get("quotes", [])
            return pd.DataFrame(quotes)
        except Exception as e:
            print(f"Error: {e}")
            return pd.DataFrame()
    
    def format_table(self, df):
        """Format exactly like Yahoo Finance website"""
        if df.empty:
            return df
        
        # Select and rename columns
        cols = {
            "symbol": "Symbol",
            "shortName": "Name",
            "regularMarketPrice": "Price",
            "regularMarketChange": "Change",
            "regularMarketChangePercent": "Change %",
            "regularMarketVolume": "Volume",
            "averageDailyVolume3Month": "Avg Vol (3M)",
            "marketCap": "Market Cap",
            "fiftyTwoWeekHigh": "52W High",
            "fiftyTwoWeekLow": "52W Low",
        }
        
        df = df.rename(columns={k: v for k, v in cols.items() if k in df.columns})
        
        # Calculate 52W change %
        if "52W Low" in df.columns and "Price" in df.columns:
            df["52W Change %"] = ((df["Price"] - df["52W Low"]) / df["52W Low"]) * 100
        
        # Sort by 52W change % (like you do manually)
        df = df.sort_values("52W Change %", ascending=False)
        
        return df
    
    def run(self):
        
        print("\n" + "="*90)
        print("SCREENER - YAHOO FINANCE")
        print("="*90)
        
        # Fetch both sources
        print("\n📈 Fetching Top Gainers...")
        gainers = self.fetch("DAY_GAINERS", 250)
        
        print("📈 Fetching Most Active...")
        active = self.fetch("MOST_ACTIVES", 250)
        
        # Combine and deduplicate
        combined = pd.concat([gainers, active]).drop_duplicates("symbol")
        
        # Format
        combined = self.format_table(combined)
        
        # YOUR FILTER: 20% to 120% 52W gain
        filtered = combined[
            (combined["52W Change %"] >= 30) &
            (combined["52W Change %"] <= 250)
        ].copy()
        
        # Sort by 52W change % (ascending so you see 20% first)
        filtered = filtered.sort_values("52W Change %", ascending=True)
        
        # Display exactly like your copy-paste
        print("\n" + "="*90)
        print(f"✅ FOUND {len(filtered)} STOCKS WITH 20-120% 52W GAIN")
        print("="*90)
        print("\n" + "="*90)
        
        # Format numbers for display
        for col in ["Price", "52W High", "52W Low"]:
            if col in filtered.columns:
                filtered[col] = filtered[col].apply(lambda x: f"${x:.2f}" if pd.notna(x) else "N/A")
        
        if "52W Change %" in filtered.columns:
            filtered["52W Change %"] = filtered["52W Change %"].apply(lambda x: f"{x:.2f}%")
        
        if "Change %" in filtered.columns:
            filtered["Change %"] = filtered["Change %"].apply(lambda x: f"{x:+.2f}%" if pd.notna(x) else "N/A")
        
        # Select display columns
        display_cols = ["Symbol", "Name", "Price", "Change", "Change %", "Volume", 
                       "Avg Vol (3M)", "Market Cap", "52W Change %", "52W High", "52W Low"]
        available = [c for c in display_cols if c in filtered.columns]
        
        print(filtered[available].to_string(index=False))
        
        # Save to CSV (so you can analyze later)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = f"screener_output_{timestamp}.csv"
        
        # Save raw numbers (not formatted)
        save_df = filtered.copy()
        for col in ["Price", "52W High", "52W Low"]:
            if col in save_df.columns and save_df[col].dtype == 'object':
                save_df[col] = save_df[col].astype(str).str.replace('$', '').astype(float)
        if "52W Change %" in save_df.columns:
            save_df["52W Change %"] = save_df["52W Change %"].str.replace('%', '').astype(float)
        
        # save_df.to_csv(csv_path, index=False)
        # print(f"\n💾 Saved to: {csv_path}")
        
        return filtered

'''
"Usage Example"
screener = TickerScreener()
results = screener.run()
'''


# Technical Analysis

def smooth_moving_average(series: pd.Series, window: int) -> pd.Series:
    if len(series) < window or window <= 0:
        return pd.Series(series.mean(), index=series.index)
    result = pd.Series(index=series.index, dtype=float)
    result.iloc[:window] = series.iloc[:window].mean()
    for i in range(window, len(series)):
        result.iloc[i] = (result.iloc[i-1] * (window - 1) + series.iloc[i]) / window
    return result.ffill().bfill().fillna(series.mean())

def calculate_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    if len(close) <= window:
        return pd.Series(50.0, index=close.index)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = smooth_moving_average(gain, window)
    avg_loss = smooth_moving_average(loss, window)
    rs = np.where(avg_loss != 0, avg_gain / avg_loss, np.inf)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return pd.Series(rsi, index=close.index).replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(50.0)

def calculate_stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_window=14, d_window=3):
    if len(close) < k_window:
        return pd.Series(50.0, index=close.index), pd.Series(50.0, index=close.index)
    lowest = low.rolling(k_window, min_periods=1).min()
    highest = high.rolling(k_window, min_periods=1).max()
    k_pct = ((close - lowest) / (highest - lowest + 1e-10)) * 100
    k_pct = k_pct.clip(0, 100)
    d_pct = k_pct.rolling(d_window, min_periods=1).mean()
    return k_pct.ffill().bfill().fillna(50.0), d_pct.ffill().bfill().fillna(50.0)

def calculate_cci(high: pd.Series, low: pd.Series, close: pd.Series, window=20):
    if len(close) < window:
        return pd.Series(0.0, index=close.index)
    typical_price = (high + low + close) / 3.0
    sma = typical_price.rolling(window, min_periods=1).mean()
    mean_deviation = (typical_price - sma).abs().rolling(window, min_periods=1).mean()
    cci = (typical_price - sma) / (0.015 * mean_deviation + 1e-10)
    return cci.ffill().bfill().fillna(0.0)

def calculate_sma_robust(series: pd.Series, window: int) -> pd.Series:
    if len(series) < window or window <= 0:
        return pd.Series(series.mean(), index=series.index)
    return series.rolling(window=window, min_periods=window).mean().ffill().bfill().fillna(series.mean())

def calculate_ema_robust(series: pd.Series, span: int) -> pd.Series:
    if len(series) < span or span <= 0:
        return pd.Series(series.mean(), index=series.index)
    return series.ewm(span=span, adjust=False, min_periods=span).mean().ffill().bfill().fillna(series.mean())

def calculate_bollinger_bands_robust(close: pd.Series, window=20, num_std=3.0):
    if len(close) < window:
        mid = pd.Series(close.mean(), index=close.index)
        return mid, mid, mid
    sma = calculate_sma_robust(close, window)
    std = close.rolling(window=window, min_periods=window).std().fillna(1e-10)
    upper = sma + num_std * std
    lower = sma - num_std * std
    return sma.ffill().bfill(), upper.ffill().bfill(), lower.ffill().bfill()

def calculate_momentum(close: pd.Series) -> dict:
    """Calculate momentum for the past 7 calendar days"""
    if len(close) < 7:
        return {'weekly_return': 0}
    
    end_date = close.index[-1]
    start_date = end_date - timedelta(days=7)
    
    mask = close.index <= start_date
    if mask.any():
        idx_7_days_ago = close.index[mask][-1]
        price_7_days_ago = close.loc[idx_7_days_ago]
    else:
        price_7_days_ago = close.iloc[0]
    
    weekly_return = ((close.iloc[-1] - price_7_days_ago) / price_7_days_ago) * 100
    
    return {
        'weekly_return': round(weekly_return, 2)
    }





def get_todays_signals_with_momentum(df: pd.DataFrame) -> dict:
    """Get signals for today and check weekly momentum"""
    df = df.copy()
    close = df['Close']
    has_hl = all(col in df.columns for col in ['High', 'Low'])

    high = df['High'] if has_hl else close
    low = df['Low'] if has_hl else close

    # Calculate indicators
    rsi = calculate_rsi(close, window=14)
    stoch_k, stoch_d = calculate_stochastic(high, low, close, k_window=14, d_window=3)
    cci = calculate_cci(high, low, close, window=20)
    _, bb_upper, bb_lower = calculate_bollinger_bands_robust(close, window=20, num_std=3.0)

    # Get weekly momentum
    momentum = calculate_momentum(close)
    
    signals = {}
    
    # RSI Signal (20/80)
    if len(rsi) > 0:
        if rsi.iloc[-1] < 20:
            signals['RSI'] = 'BUY'
        elif rsi.iloc[-1] > 90:
            signals['RSI'] = 'SELL'
    
    # Bollinger Bands Signal (3.0σ)
    if len(close) > 0:
        if close.iloc[-1] <= bb_lower.iloc[-1]:
            signals['BB'] = 'BUY'
        elif close.iloc[-1] >= bb_upper.iloc[-1]:
            signals['BB'] = 'SELL'
    
    # Stochastic Signal (5/99)
    if len(stoch_k) > 0:
        if stoch_k.iloc[-1] < 5 and stoch_d.iloc[-1] < 5:
            signals['Stochastic'] = 'BUY'
        elif stoch_k.iloc[-1] > 99 and stoch_d.iloc[-1] > 99:
            signals['Stochastic'] = 'SELL'
    
    # CCI Signal (±200)
    if len(cci) > 0:
        if cci.iloc[-1] < -220:
            signals['CCI'] = 'BUY'
        elif cci.iloc[-1] > 220:
            signals['CCI'] = 'SELL'
    
    return {
        'signals': signals,
        'momentum': momentum,
        'current_price': close.iloc[-1]
    }

def multi_technical_analysis(tickers: list, verbose: bool = True, show_progress: bool = True) -> tuple:
    """
    Screen stocks for signals TODAY only using this week's momentum
    
    Parameters:
    - tickers: List of stock tickers
    - verbose: If True, print detailed output. If False, return only DataFrames.
    - show_progress: If True, show tqdm progress bar during scanning.
    
    Returns:
    - Tuple of (buys_df, sells_df)
    """
    buy_results = []
    sell_results = []
    
    # Counters for summary
    processed = 0
    skipped = 0
    errors = 0
    signals_found = 0
    
    if verbose:
        print("=" * 80)
        print("QUANTITATIVE SIGNAL SCREENING")
        print(f"SCAN DATE: {datetime.now().strftime('%Y-%m-%d')}")
        print(f"UNIVERSE SIZE: {len(tickers)}")
        print("=" * 80)
        print("THRESHOLD CONFIGURATION:")
        print("  RSI: 20/90")
        print("  STOCHASTIC: 5/99 (K & D)")
        print("  CCI: +/-220")
        print("  BOLLINGER BANDS: 3.0 SIGMA")
        print("=" * 80)
        print("\nSCANNING...\n")
    
    # Setup progress bar
    if show_progress:
        pbar = tqdm(tickers, desc="Analyzing", unit="ticker", 
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
    else:
        pbar = tickers
    
    for ticker in pbar:
        # Update progress bar description with current ticker
        if show_progress:
            pbar.set_postfix_str(f"Current: {ticker}")
        
        try:
            stock_data = yf.download(ticker, period='2mo', progress=False)
            
            if len(stock_data) < 30:
                skipped += 1
                continue
            
            if isinstance(stock_data.columns, pd.MultiIndex):
                stock_data.columns = stock_data.columns.droplevel(level=1)
            
            stock_data.columns = ['Close', 'High', 'Low', 'Open', 'Volume']
            
            analysis = get_todays_signals_with_momentum(stock_data)
            signals = analysis['signals']
            momentum = analysis['momentum']
            current_price = analysis['current_price']
            
            processed += 1
            
            if signals:
                signals_found += 1
                buy_signals = sum(1 for s in signals.values() if s == 'BUY')
                sell_signals = sum(1 for s in signals.values() if s == 'SELL')
                
                result = {
                    'Ticker': ticker,
                    'Price': round(current_price, 2),
                    'Signal_Count': max(buy_signals, sell_signals),
                    '7D_Return_%': momentum['weekly_return'],
                    'Indicators': ', '.join([f"{k}({v})" for k, v in signals.items()])
                }
                
                if buy_signals > sell_signals:
                    buy_results.append(result)
                else:
                    sell_results.append(result)
            
        except Exception as e:
            errors += 1
            if show_progress:
                # Only write error to stderr or log, don't break the bar
                pass
    
    # Close progress bar
    if show_progress:
        pbar.close()
    
    buys_df = pd.DataFrame(buy_results) if buy_results else pd.DataFrame()
    sells_df = pd.DataFrame(sell_results) if sell_results else pd.DataFrame()
    
    if not buys_df.empty:
        buys_df = buys_df.sort_values('Signal_Count', ascending=False)
    if not sells_df.empty:
        sells_df = sells_df.sort_values('Signal_Count', ascending=False)
    
    if verbose:
        # Summary statistics
        print("\n" + "=" * 80)
        print("SCAN SUMMARY")
        print("=" * 80)
        print(f"  Total tickers in universe: {len(tickers)}")
        print(f"  Successfully processed: {processed}")
        print(f"  Skipped (<30 days data): {skipped}")
        print(f"  Download errors: {errors}")
        print(f"  Tickers with signals: {signals_found} ({signals_found/processed*100:.1f}% of processed)")
        print(f"    └─ BUY signals: {len(buy_results)}")
        print(f"    └─ SELL signals: {len(sell_results)}")
        
        # BUY SIGNALS TABLE
        if not buys_df.empty:
            print("\n" + "=" * 80)
            print("LONG SIGNALS (BUY)")
            print("=" * 80)
            print(buys_df.to_string(index=False))
        else:
            print("\n" + "=" * 80)
            print("LONG SIGNALS (BUY): NONE")
            print("=" * 80)
        
        # SELL SIGNALS TABLE
        if not sells_df.empty:
            print("\n" + "=" * 80)
            print("SHORT SIGNALS (SELL)")
            print("=" * 80)
            print(sells_df.to_string(index=False))
        else:
            print("\n" + "=" * 80)
            print("SHORT SIGNALS (SELL): NONE")
            print("=" * 80)
        
        print("\n" + "=" * 80)
    
    return buys_df, sells_df

'''
# Example usage:
from tickers_list import all_tickers 
buys_df, sells_df = multi_technical_analysis(all_tickers, verbose=True, show_progress=True)
    
'''


