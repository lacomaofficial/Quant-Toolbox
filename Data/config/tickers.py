"""
yf_tickers.py
Exposes every subsector as a top-level variable for direct import & concatenation.
Order is strictly preserved. No sorting.
"""

# ──────────────────────────────────────────────
# SUBSECTOR LISTS (importable by name)
# ──────────────────────────────────────────────
semiconductors       = ["NVDA", "AMD", "AVGO", "MRVL", "TSM", "KLAC", "TXN", "QCOM"]
semi_equipment       = ["ASML", "AMAT", "LRCX", "TER", "ENTG", "KLIC"]
hyperscalers         = ["MSFT", "GOOGL", "AMZN", "META"]
ai_infrastructure    = ["ANET", "HPE", "SMCI", "VRT", "POWL", "ETN", "GEV"]
software_apps        = ["CRM", "NOW", "ADBE", "WDAY", "TEAM", "MANH", "TYL", "FICO"]
software_infra       = ["ORCL", "SNOW", "DDOG", "MDB", "NET", "PLTR"]
cybersecurity        = ["CRWD", "ZS", "OKTA", "S", "PANW"]
tech_hardware        = ["AAPL", "DELL", "HPQ", "NTAP", "STX", "WDC"]
defense_primes       = ["LMT", "RTX", "NOC", "GD", "LHX"]
defense_autonomy     = ["KTOS", "AVAV", "AXON", "TXT"]
oil_e_and_p          = ["FANG", "CVX", "DVN", "XOM", "OXY", "COP"]
refiners             = ["VLO", "MPC", "PSX", "DINO"]
oilfield_services    = ["SLB", "HAL", "BKR", "FTI"]
tankers              = ["DHT", "STNG", "TNK", "FRO", "INSW"]
gold_miners          = ["FNV", "WPM", "RGLD", "NEM", "GOLD", "AEM"]
base_metals          = ["FCX", "SCCO", "TECK", "MP"]
chemicals            = ["LIN", "APD", "SHW", "DD", "DOW"]
healthcare_mega      = ["LLY", "JNJ", "ABBV", "MRK", "PFE", "ABT"]
biopharma            = ["AMGN", "REGN", "ARGX", "GILD", "VRTX", "BIIB"]
medtech              = ["MDT", "ZBH", "PODD", "GEHC", "ISRG", "BSX"]
managed_care         = ["UNH", "ELV", "CI", "HUM", "MOH", "CNC"]
hospitals            = ["HCA", "THC", "UHS", "EHC"]
pharma_distribution  = ["MCK", "COR", "CAH", "HSIC"]
consumer_staples     = ["WMT", "COST", "PG", "KO", "PEP", "CL"]
consumer_disc        = ["HD", "LOW", "MCD", "NKE", "TJX", "TGT"]
autos_ev             = ["TSLA", "GM", "F", "RIVN"]
banks                = ["JPM", "BAC", "C", "WFC", "GS", "MS"]
payments_fintech     = ["V", "MA", "AXP", "PYPL"]
insurance_diversified= ["BRK-B", "PGR", "ALL", "CB"]
utilities            = ["NEE", "DUK", "SO", "D", "AEP", "XEL"]
reits_diversified    = ["PLD", "O", "SPG", "VICI", "PSA"]
homebuilders         = ["DHI", "LEN", "PHM", "NVR", "TOL"]
industrials          = ["CAT", "DE", "HON", "EMR", "PH", "GWW"]
transports_rail      = ["UNP", "CSX", "NSC", "CP", "CNI"]
airlines             = ["DAL", "UAL", "LUV", "AAL", "ALK"]
it_services_gov      = ["BAH", "CACI", "LDOS", "SAIC", "KBR"]

# ──────────────────────────────────────────────
# SECTOR GROUPINGS (subsector -> broad sector)
# ──────────────────────────────────────────────
SECTOR_MAPPING = {
    "Technology": [
        "semiconductors", "semi_equipment", "hyperscalers", "ai_infrastructure",
        "software_apps", "software_infra", "cybersecurity", "tech_hardware",
    ],
    "Healthcare": [
        "healthcare_mega", "biopharma", "medtech", "managed_care",
        "hospitals", "pharma_distribution",
    ],
    "Financials": [
        "banks", "payments_fintech", "insurance_diversified",
    ],
    "Industrials & Defense": [
        "defense_primes", "defense_autonomy", "industrials",
        "transports_rail", "airlines", "it_services_gov",
    ],
    "Energy & Materials": [
        "oil_e_and_p", "refiners", "oilfield_services", "tankers",
        "gold_miners", "base_metals", "chemicals",
    ],
    "Consumer": [
        "consumer_staples", "consumer_disc", "autos_ev",
    ],
    "Real Estate & Utilities": [
        "utilities", "reits_diversified", "homebuilders",
    ],
}
