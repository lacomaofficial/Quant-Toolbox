# yft_max/yft_macro.py

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict

# ── Tickers ────────────────────────────────────────────────────────────────

MARKET_TICKERS = {
    'SP500': '^GSPC', 'Russell': '^RUT', 'VIX': '^VIX',
    'Gold': 'GLD', 'DXY': 'UUP', 'USD_ShortRate': '^IRX',
    'TIPS': 'TIP', 'Oil': 'USO', 'Copper': 'CPER', 'BalticDry': 'BDRY',
    'Defense': 'ITA', 'Rare_Earth': 'REMX', 'Tech': 'XLK',
    'ConsumerCyc': 'XLY', 'ConsumerDef': 'XLP', 'Industrials': 'XLI',
    'Energy': 'XLE', 'LongBond': 'TLT', 'HighYield': 'HYG',
    'InvestGrade': 'LQD', 'Developed': 'EFA', 'Emerging': 'EEM',
    'Semiconductors': 'SMH', 'CleanEnergy': 'ICLN', 'Uranium': 'URA',
    'China_Tech': 'KWEB',
}

LIVE_TICKERS = {
    'sectors': {
        'Technology': 'XLK', 'Industrials': 'XLI', 'Energy': 'XLE',
        'Consumer_Discretionary': 'XLY', 'Consumer_Staples': 'XLP',
        'Financials': 'XLF', 'Healthcare': 'XLV', 'Utilities': 'XLU',
        'Real_Estate': 'XLRE', 'Materials': 'XLB', 'Communication_Services': 'XLC',
    },
    'commodities': {
        'Gold': 'GC=F', 'Silver': 'SI=F', 'Oil_WTI': 'CL=F',
        'Oil_Brent': 'BZ=F', 'Copper': 'HG=F', 'Natural_Gas': 'NG=F',
    },
    'currencies': {
        'EUR_USD': 'EURUSD=X', 'GBP_USD': 'GBPUSD=X',
        'USD_JPY': 'JPY=X', 'USD_CNY': 'CNY=X',
    },
}

CHAOS_PAIRS = {
    'bonds_vs_equity':    ('LongBond',    'SP500',       'People buying bonds over stocks'),
    'high_yield_spread':  ('HighYield',   'InvestGrade', 'People chasing risky debt'),
    'tips_vs_bonds':      ('TIPS',        'LongBond',    'People betting on inflation'),
    'cyclical_vs_def':    ('ConsumerCyc', 'ConsumerDef', 'People betting on growth'),
    'shipping_vs_ind':    ('BalticDry',   'Industrials', 'Ships vs factories (trade)'),
    'china_tech_vs_us':   ('China_Tech',  'Tech',        'China tech vs US tech'),
    'em_vs_dm':           ('Emerging',    'Developed',   'People betting on risky countries'),
    'uranium_vs_energy':  ('Uranium',     'Energy',      'People excited about nuclear'),
    'semis_vs_tech':      ('Semiconductors', 'Tech',     'Chip stocks vs big tech'),
    'clean_vs_energy':    ('CleanEnergy', 'Energy',      'Clean energy vs oil'),
    'russell_vs_spx':     ('Russell',     'SP500',       'Small companies vs big companies'),
    'copper_vs_gold':     ('Copper',      'Gold',        'Copper vs gold (growth vs fear)'),
    'copper_vs_oil':      ('Copper',      'Oil',         'Copper vs oil (industry vs energy)'),
}

TIMEFRAMES = {'daily': 1, 'weekly': 5, 'monthly': 21, 'quarterly': 63, 'yearly': 252}
TF_DISPLAY = ['weekly', 'monthly', 'quarterly', 'yearly']


# ── Download ───────────────────────────────────────────────────────────────

def download_market_data(start: str, end: str) -> pd.DataFrame:
    frames = {}
    for name, ticker in MARKET_TICKERS.items():
        try:
            df = yf.download(ticker, start=start, end=end,
                             progress=False, auto_adjust=True, timeout=10)
            if not df.empty and 'Close' in df.columns:
                s = df['Close']
                if isinstance(s, pd.DataFrame):
                    s = s.iloc[:, 0]
                
                # FIX 1: Forward-fill and backward-fill missing data points
                # This handles holidays or minor API gaps gracefully
                s = s.ffill().bfill()
                
                if s.dropna().size >= 10:
                    frames[name] = s
        except Exception:
            pass
    
    result = pd.DataFrame(frames)
    
    # FIX 2: Ensure the final DataFrame is also aligned and filled
    if not result.empty:
        result = result.ffill().bfill()
        
    print(f"✓ Market data: {len(result)} rows × {len(result.columns)} tickers")
    return result


def download_live_data() -> Dict:
    live = {}
    for category, tickers in LIVE_TICKERS.items():
        live[category] = {}
        for name, ticker in tickers.items():
            try:
                hist = yf.Ticker(ticker).history(period='2y')
                if len(hist) < 63:
                    continue
                price = float(hist['Close'].iloc[-1])
                entry = {'price': round(price, 2)}
                for tf, days in TIMEFRAMES.items():
                    if len(hist) > days:
                        prev = float(hist['Close'].iloc[-days - 1])
                        entry[f'{tf}_change'] = round((price - prev) / prev * 100, 2)
                live[category][name] = entry
            except Exception:
                pass
    return live


# ── Chaos Ratios ───────────────────────────────────────────────────────────

def build_chaos_ratios(df: pd.DataFrame) -> pd.DataFrame:
    ratios = {}
    for key, (num, den, _) in CHAOS_PAIRS.items():
        n = df[num] if num in df.columns else pd.Series(0.0, index=df.index)
        d = df[den] if den in df.columns else pd.Series(0.0, index=df.index)
        r = (n / (d + 1e-10)).replace([np.inf, -np.inf], np.nan)
        ratios[key] = r.ffill().bfill().fillna(1.0)
    result = pd.DataFrame(ratios)
    print(f"✓ Chaos ratios: {len(result.columns)} built")
    return result


# ── Calculations ───────────────────────────────────────────────────────────

def calc_returns(df: pd.DataFrame) -> Dict:
    out = {}
    for tf, days in TIMEFRAMES.items():
        if len(df) > days:
            # Use .dropna() to ensure we don't calculate returns on missing data
            clean_df = df.dropna(axis=1, how='any')
            if not clean_df.empty:
                out[tf] = {k: round(float(v), 2)
                           for k, v in ((clean_df.iloc[-1] / clean_df.iloc[-days - 1] - 1) * 100).items()}
    return out


def calc_chaos_changes(chaos: pd.DataFrame) -> list:
    rows = []
    for key, (_, _, desc) in CHAOS_PAIRS.items():
        if key not in chaos.columns:
            continue
        latest = float(chaos[key].iloc[-1])
        entry = {'ratio': key, 'description': desc, 'current': round(latest, 4)}
        for tf, days in TIMEFRAMES.items():
            if len(chaos) > days:
                prev = float(chaos[key].iloc[-days - 1])
                entry[f'{tf}_change'] = round((latest - prev) / prev * 100, 2) if prev else 0.0
        rows.append(entry)
    return rows


def calc_regime(df: pd.DataFrame) -> Dict:
    r = {}
    
    # VIX Calculation with NaN protection
    if 'VIX' in df.columns and len(df) > 5:
        vix_current = df['VIX'].iloc[-1]
        vix_prev = df['VIX'].iloc[-6]
        if pd.notna(vix_current) and pd.notna(vix_prev):
            r['vix'] = {'current': round(float(vix_current), 1),
                        'weekly_change': round(float((vix_current / vix_prev - 1) * 100), 1)}
    
    # SP500 Calculation with NaN protection
    if 'SP500' in df.columns and len(df) > 20:
        sp = df['SP500'].iloc[-1]
        ma = df['SP500'].rolling(20).mean().iloc[-1]
        
        if pd.notna(sp) and pd.notna(ma) and ma != 0:
            r['sp500'] = {'current': round(float(sp)), 
                          'ma_20d': round(float(ma)),
                          'vs_ma_pct': round((float(sp) - float(ma)) / float(ma) * 100, 1)}
    
    # Other indicators with NaN protection
    for key, col in [('short_rate', 'USD_ShortRate'), ('long_bond', 'LongBond'), ('dxy', 'DXY')]:
        if col in df.columns:
            val = df[col].iloc[-1]
            if pd.notna(val):
                r[key] = round(float(val), 2)
    return r


# ── Formatting ─────────────────────────────────────────────────────────────

def _fmt(val):
    return f'{val:+.2f}%' if isinstance(val, (int, float)) else 'N/A'


def format_report(data: Dict) -> str:
    m = data['metadata']
    tf_headers = [t.capitalize() for t in TF_DISPLAY]
    sep = lambda n: '|'.join(['--------'] * n)
    lines = [
        '# MARKET DATA',
        f"**Generated:** {m['generated']} | **Range:** {m['data_range']} | "
        f"**Tickers:** {m['tickers_processed']} | **Chaos Ratios:** {m['chaos_ratios']}",
        '',
        '## REGIME INDICATORS',
        '| Metric | Value |',
        '|--------|-------|',
    ]

    r = data['regime']
    if 'vix' in r:
        lines.append(f"| VIX | {r['vix']['current']:.1f} (weekly: {r['vix']['weekly_change']:+.1f}%) |")
    if 'sp500' in r:
        sp = r['sp500']
        lines.append(f"| S&P 500 | {sp['current']:.0f} (20D MA: {sp['ma_20d']:.0f}, {sp['vs_ma_pct']:+.1f}%) |")
    for label, key, fmt in [
        ('13W T-Bill (^IRX)', 'short_rate', '{:.2f}%'),
        ('Long Bond (TLT)',    'long_bond',  '${:.2f}'),
        ('DXY Proxy (UUP)',    'dxy',        '{:.2f}'),
    ]:
        if key in r:
            lines.append(f'| {label} | {fmt.format(r[key])} |')

    def section(title, rows, cols, row_fn):
        block = ['', f'## {title}',
                 '| ' + ' | '.join(cols) + ' |',
                 '|' + sep(len(cols)) + '|']
        for name, d in rows.items():
            block.append(row_fn(name, d))
        return block

    lines += section(
        'SECTORS', data['sectors'],
        ['Sector'] + tf_headers,
        lambda n, d: f"| {n.replace('_', ' ')} | " + ' | '.join(_fmt(d.get(f'{t}_change')) for t in TF_DISPLAY) + ' |'
    )

    lines += section(
        'COMMODITIES', data['commodities'],
        ['Commodity', 'Price'] + tf_headers,
        lambda n, d: f"| {n.replace('_', ' ')} | ${d['price']:.2f} | " + ' | '.join(_fmt(d.get(f'{t}_change')) for t in TF_DISPLAY) + ' |'
    )

    lines += section(
        'CURRENCIES', data['currencies'],
        ['Pair', 'Price'] + tf_headers,
        lambda n, d: f"| {n.replace('_', '/')} | {d['price']:.4f} | " + ' | '.join(_fmt(d.get(f'{t}_change')) for t in TF_DISPLAY) + ' |'
    )

    lines += ['', '## CHAOS RATIOS',
              'Each name describes what people are doing with their money. '
              'Up/Down columns show which way it is moving.',
              'Up means that behavior is rising — e.g. "People buying bonds '
              'over stocks" up = fear rising, "People chasing risky debt" '
              'up = risk appetite rising.',
              '| Ratio | Current | ' + ' | '.join(tf_headers) + ' |',
              '|-------|---------|' + sep(len(tf_headers)) + '|']
    for row in data['chaos_ratios']:
        vals = ' | '.join(_fmt(row.get(f'{t}_change')) for t in TF_DISPLAY)
        lines.append(f"| {row['description'][:50]} | {row['current']:.4f} | {vals} |")

    lines += ['', '## RETURNS — TOP ABSOLUTE MOVERS']
    for tf, tf_data in data['returns'].items():
        if not tf_data:
            continue
        top = sorted(tf_data.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        lines += [f'\n### {tf.upper()}', '| Ticker | Return |', '|--------|--------|']
        lines += [f'| {t} | {v:+.2f}% |' for t, v in top]

    lines.append(f"\n*Data: Yahoo Finance (2Y) | Generated: {m['generated']}*")
    return '\n'.join(lines)


# ── Main ───────────────────────────────────────────────────────────────────

def generate_horizon_report(save_to_file: bool = False, filename: str = None,
                             print_report: bool = True) -> str:
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'📊 Fetching market data... [{timestamp}]')

    end = datetime.now().strftime('%Y-%m-%d')
    start = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')

    market_df = download_market_data(start, end)
    live_data = download_live_data()
    chaos_df = build_chaos_ratios(market_df)

    data = {
        'metadata': {
            'generated': timestamp, 'data_range': '2 years',
            'tickers_processed': len(market_df.columns),
            'chaos_ratios': len(CHAOS_PAIRS),
        },
        'regime':      calc_regime(market_df),
        'returns':     calc_returns(market_df),
        'chaos_ratios': calc_chaos_changes(chaos_df),
        **{k: live_data.get(k, {}) for k in ('sectors', 'commodities', 'currencies')},
    }

    report = format_report(data)

    if save_to_file:
        fn = filename or f"horizon_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        with open(fn, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f'✅ Saved to {fn}')

    if print_report:
        print('\n' + '=' * 100 + '\n' + report + '\n' + '=' * 100)

    return report
                                 
'''
# Generate report
report = generate_horizon_report()
'''
