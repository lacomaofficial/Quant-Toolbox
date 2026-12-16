import numpy as np
import gradio as gr
import yfinance as yf
import pandas as pd

import plotly.graph_objects as go


try:
    import torch
    import timesfm

    # Load Model Globally (Runs once when Space starts)
    try:
        tfm_model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        tfm_model.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=256))
    except Exception as e:
        print(f"Model load error: {e}")
        tfm_model = None
except Exception as e:
    print(f"TimesFM unavailable: {e}")
    timesfm = None
    tfm_model = None

class StockDataFetcher:
    """Handles fetching and preprocessing stock data"""
    
    @staticmethod
    def fetch_stock_data(ticker, start_date, end_date):
        """Fetch and preprocess stock data"""
        ticker = str(ticker or '').strip().upper()
        if not ticker:
            raise ValueError("Ticker is required.")
        
        try:
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dates must be valid YYYY-MM-DD values.") from exc
        
        if pd.isna(start) or pd.isna(end):
            raise ValueError("Dates must be valid YYYY-MM-DD values.")
        if start >= end:
            raise ValueError("Start date must be before end date.")
        
        stock_data = yf.download(
            ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=True
        )
        if stock_data is None or stock_data.empty:
            raise ValueError(f"No data returned for {ticker}.")
        
        # Handle MultiIndex columns if present
        if isinstance(stock_data.columns, pd.MultiIndex):
            stock_data.columns = stock_data.columns.droplevel(level=1)
        
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in stock_data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
        
        stock_data = stock_data[required_columns].dropna(subset=['Close']).copy()
        if stock_data.empty:
            raise ValueError(f"No usable price data returned for {ticker}.")
        
        return stock_data

# Function for TimesFM forecasting

def timesfm_forecast(ticker, start_date, end_date):
    if tfm_model is None:
        raise gr.Error("TimesFM is unavailable or failed to load.")
    
    display_ticker = str(ticker or '').strip().upper()
    try:
        stock_data = StockDataFetcher.fetch_stock_data(ticker, start_date, end_date)
        stock_data = stock_data.reset_index()
        date_column = stock_data.columns[0]
        df = stock_data[[date_column, 'Close']].rename(columns={date_column: 'ds', 'Close': 'y'})
        df['ds'] = pd.to_datetime(df['ds'])
        df = df.dropna(subset=['ds', 'y'])
        
        if len(df) < 2:
            raise ValueError("At least two price observations are required.")
        
        input_values = df['y'].values.astype(np.float32)[-1024:]
        point_forecast, _ = tfm_model.forecast(horizon=30, inputs=[input_values])
        
        # 3. Prepare Data for Plotting (Matches your original variable names)
        last_date = df['ds'].max()
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq='D')
        forecast_df = pd.DataFrame({'ds': forecast_dates, 'forecast': point_forecast[0]})

        # 4. Plotting 
        fig = go.Figure()

        fig.add_trace(go.Scatter(x=df["ds"], y=df["y"], 
                                mode="lines", name="Actual Prices", 
                                line=dict(color="#2563EB", width=2)))

        fig.add_trace(go.Scatter(x=forecast_df["ds"], y=forecast_df["forecast"], 
                                mode="lines", name="Forecasted Prices", 
                                line=dict(color="#F59E0B", width=2, dash="dash")))

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Price",
            template="plotly_dark",
            hovermode="x unified",
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1,
                bgcolor="rgba(0,0,0,0.8)",
                bordercolor="white",
                borderwidth=1
            ),
            plot_bgcolor="#111111",
            paper_bgcolor="#111111",
            font=dict(color="white", size=12),
            margin=dict(l=40, r=40, t=60, b=40),
        )

        fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")

        return fig
    
    except Exception as e:
        raise gr.Error(f"TimesFM forecast failed: {e}") from e

# Functions for technical analysis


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

# --- New Robust Helper Functions ---
def calculate_sma_robust(series: pd.Series, window: int) -> pd.Series:
    if len(series) < window or window <= 0:
        return pd.Series(series.mean(), index=series.index)
    return series.rolling(window=window, min_periods=window).mean().ffill().bfill().fillna(series.mean())

def calculate_bollinger_bands_robust(close: pd.Series, window=20, num_std=2.0):
    if len(close) < window:
        mid = pd.Series(close.mean(), index=close.index)
        return mid, mid, mid
    sma = calculate_sma_robust(close, window)
    std = close.rolling(window=window, min_periods=window).std().fillna(1e-10)
    upper = sma + num_std * std
    lower = sma - num_std * std
    return sma.ffill().bfill(), upper.ffill().bfill(), lower.ffill().bfill()

SIGNAL_PRESETS = {
    'Easy': {
        'rsi_buy': 30, 'rsi_sell': 70,
        'bb_std': 2.0,
        'stoch_buy': 20, 'stoch_sell': 80,
        'cci_buy': -100, 'cci_sell': 100
    },
    'Standard': {
        'rsi_buy': 25, 'rsi_sell': 75,
        'bb_std': 2.5,
        'stoch_buy': 15, 'stoch_sell': 85,
        'cci_buy': -150, 'cci_sell': 150
    },
    'Hard': {
        'rsi_buy': 20, 'rsi_sell': 85,
        'bb_std': 3.0,
        'stoch_buy': 7, 'stoch_sell': 95,
        'cci_buy': -215, 'cci_sell': 215
    }
}

# --- The Core Integration: generate_trading_signals ---
def generate_trading_signals(df: pd.DataFrame, preset: str = 'Standard') -> pd.DataFrame:
    """
    Generates trading signals using strict thresholds to minimize false positives.
    Output columns match the expected names for the plotting functions.
    """
    cfg = SIGNAL_PRESETS.get(preset, SIGNAL_PRESETS['Standard'])
    df = df.copy()
    close = df['Close']
    has_hl = all(col in df.columns for col in ['High', 'Low'])

    high = df['High'] if has_hl else close
    low = df['Low'] if has_hl else close

    # Calculate indicators using robust methods
    rsi = calculate_rsi(close, window=14)
    stoch_k, stoch_d = calculate_stochastic(high, low, close, k_window=14, d_window=3)
    cci = calculate_cci(high, low, close, window=20)
    _, bb_upper, bb_lower = calculate_bollinger_bands_robust(close, window=20, num_std=cfg['bb_std'])

    # --- STRICT SIGNAL LOGIC (Output matches old function's schema) ---

    # Initialize all signal columns to 0
    for col in ['RSI_Signal', 'BB_Signal', 'Stochastic_Signal', 'CCI_Signal']:
        df[col] = 0

    # RSI Signal
    df.loc[rsi < cfg['rsi_buy'], 'RSI_Signal'] = 1
    df.loc[rsi > cfg['rsi_sell'], 'RSI_Signal'] = -1

    # Bollinger Bands Signal
    df.loc[close <= bb_lower, 'BB_Signal'] = 1
    df.loc[close >= bb_upper, 'BB_Signal'] = -1

    # Stochastic Signal
    stoch_buy = (stoch_k < cfg['stoch_buy']) & (stoch_d < cfg['stoch_buy'])
    stoch_sell = (stoch_k > cfg['stoch_sell']) & (stoch_d > cfg['stoch_sell'])
    df.loc[stoch_buy, 'Stochastic_Signal'] = 1
    df.loc[stoch_sell, 'Stochastic_Signal'] = -1


    # CCI Signal
    df.loc[cci < cfg['cci_buy'], 'CCI_Signal'] = 1
    df.loc[cci > cfg['cci_sell'], 'CCI_Signal'] = -1

    # Create the Combined_Signal by summing the individual signals
    df['Combined_Signal'] = df[['RSI_Signal', 'BB_Signal',
                                'Stochastic_Signal', 'CCI_Signal']].sum(axis=1)

    return df


def plot_combined_signals(df, ticker):
    """
    Creates a focused plot of JUST the combined signal strength.
    Bars are colored green for positive (buy) signals and red for negative (sell) signals.
    """
    # Create a new figure
    fig = go.Figure()

    # Define colors based on the signal value (positive/negative/neutral)
    colors = [
        '#2ECC71' if val > 0 else '#E74C3C' if val < 0 else '#7F8C8D'
        for val in df['Combined_Signal']
    ]
    
    # Add the bar chart for the combined signal
    fig.add_trace(go.Bar(
        x=df.index,
        y=df['Combined_Signal'],
        name='Signal Strength',
        marker_color=colors,
        # Add hover text for clarity
        hovertemplate='<b>Date</b>: %{x}<br><b>Signal</b>: %{y}<extra></extra>'
    ))

    # Update the layout for a clean, focused look
    fig.update_layout(
        template='plotly_dark',
        xaxis_title='Date',
        yaxis_title='Signal Strength Score',
        yaxis=dict(zeroline=True, zerolinewidth=2, zerolinecolor='gray'),
        showlegend=False # Not needed for a single trace        
    )

    return fig

def plot_individual_signals(df, ticker, x_range=None):
    fig = go.Figure()
    
    # Closing price
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Close'], 
        mode='lines', 
        name='Closing Price', 
        line=dict(color='#2563EB', width=2)  
    ))

    signal_colors = {
        'RSI_Signal': {'buy': '#16A34A', 'sell': '#DC2626'},
        'BB_Signal': {'buy': '#16A34A', 'sell': '#DC2626'},
        'Stochastic_Signal': {'buy': '#16A34A', 'sell': '#DC2626'},
        'CCI_Signal': {'buy': '#16A34A', 'sell': '#DC2626'}
    }

    signal_names = ['RSI_Signal', 'BB_Signal', 
                    'Stochastic_Signal', 'CCI_Signal'] 
    
    for signal in signal_names:
        buy_signals = df[df[signal] == 1]
        sell_signals = df[df[signal] == -1]
        
        fig.add_trace(go.Scatter(
            x=buy_signals.index, y=buy_signals['Close'], 
            mode='markers', 
            marker=dict(symbol='triangle-up', size=12, color=signal_colors[signal]['buy']), 
            name=f'{signal} Buy'
        ))
        fig.add_trace(go.Scatter(
            x=sell_signals.index, y=sell_signals['Close'], 
            mode='markers', 
            marker=dict(symbol='triangle-down', size=12, color=signal_colors[signal]['sell']), 
            name=f'{signal} Sell'
        ))

    fig.update_layout(
        xaxis=dict(
            title='Date',
            showgrid=True,
            gridcolor="rgba(255,255,255,0.1)",
            range=x_range  # Shared x-axis range
        ),
        yaxis=dict(
            title='Price',
            side='left',
            showgrid=True,
            gridcolor="rgba(255,255,255,0.1)"
        ),
        plot_bgcolor='#111111',
        paper_bgcolor='#111111',
        font=dict(color='white', size=12),
        legend=dict(
            orientation='h',          # Horizontal legend
            yanchor='bottom',
            y=1.02,                   # Just above the plot
            xanchor='right',
            x=1,
            bgcolor="rgba(0,0,0,0.8)",
            bordercolor="white",
            borderwidth=1
        ),
        margin=dict(l=40, r=40, t=80, b=40)  # Extra top margin for legend
    )

    return fig

def technical_analysis(ticker, start_date, end_date, signal_preset):
    display_ticker = str(ticker or '').strip().upper()
    try:
        # Download stock data using the StockDataFetcher class
        df = StockDataFetcher.fetch_stock_data(ticker, start_date, end_date)

        # Generate signals
        df = generate_trading_signals(df, preset=signal_preset)
        
        # Last 120 days for plotting
        df_last_120 = df.tail(120)

        # Plot combined signals
        fig_signals = plot_combined_signals(df_last_120, display_ticker)

        # Plot individual signals
        fig_individual_signals = plot_individual_signals(df_last_120, display_ticker)

        return fig_signals, fig_individual_signals
    
    except Exception as e:
        raise gr.Error(f"Technical analysis failed: {e}") from e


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

# Create Gradio interface
with gr.Blocks(title="Technical & Forecast Analysis", theme=gr.themes.Monochrome(), css=custom_css) as demo:
    with gr.Row():
        analyze_all_btn = gr.Button("Run Analysis", variant="primary", size="md")

    with gr.Row():
        ticker_input = gr.Textbox(label="Enter Stock Ticker", value="NVDA")
        start_date_input = gr.Textbox(label="Enter Start Date (YYYY-MM-DD)", value="2025-01-01")
        end_date_input = gr.Textbox(label="Enter End Date (YYYY-MM-DD)", value="2027-01-01")
        theme_btn = gr.Button("Light / Dark", elem_classes="theme-toggle", variant="secondary", size="sm")
    
    # Create tabs for different analysis types
    with gr.Tabs() as tabs:


        with gr.TabItem("TimesFM Forecast"):
            timesfm_plot = gr.Plot(label="Forecast")
            
        with gr.TabItem("Technical Analysis"):
        
            individual_signals = gr.Plot(label="Individual Signals")
            combined_signals = gr.Plot(label="Combined Signals")

            with gr.Accordion("Signal Sensitivity", open=False):
                gr.Markdown("Choose how strict the indicator thresholds should be. Easy produces more signals; Hard requires stronger confirmation.")
                signal_preset = gr.Radio(
                    choices=["Easy", "Standard", "Hard"],
                    value="Standard",
                    label="Signal Sensitivity"
                )
            


        with gr.TabItem("Help"):
            gr.Markdown("""
            ## Technical & Forecast Analysis

            **Inputs** (top of the page): stock ticker, start date, and end date.

            **TimesFM Forecast tab** — generates a probabilistic stock price forecast using Google's TimesFM time-series model. Shows predicted price bands over the requested period.

            **Technical Analysis tab** — computes trading signals from technical indicators (moving averages, RSI, MACD, Bollinger Bands, etc.) and plots individual + combined buy/sell signals. The **Signal Sensitivity** accordion at the bottom controls how strict the thresholds are:
            - **Easy** — more signals, weaker confirmation
            - **Standard** — balanced (default)
            - **Hard** — fewer signals, stronger confirmation
            """)

    def run_all(ticker, start_date, end_date, preset):
        fig_forecast = timesfm_forecast(ticker, start_date, end_date)
        fig_combined, fig_individual = technical_analysis(ticker, start_date, end_date, preset)
        return fig_forecast, fig_combined, fig_individual

    analyze_all_btn.click(
        run_all,
        inputs=[ticker_input, start_date_input, end_date_input, signal_preset],
        outputs=[timesfm_plot, combined_signals, individual_signals]
    )

    theme_btn.click(lambda: None, js=THEME_TOGGLE_JS)



# Launch the app
if __name__ == "__main__":
    demo.launch()