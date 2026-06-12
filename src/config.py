"""
config.py
=========
Central configuration for the NIFTY-50 Investment Intelligence Platform.

Holds every "magic constant" used across the pipeline in one place so the
behaviour of the whole platform can be reasoned about and reproduced from a
single file: filesystem layout, the global random seed, financial constants
(trading days / year, risk-free rate), the canonical NIFTY-50 universe and the
sector taxonomy used by the EDA, portfolio and risk modules.

Nothing in this module has side effects beyond creating the output directory
tree on import, which is safe and idempotent.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
# A single seed used everywhere (numpy, random, tensorflow, xgboost, ...).
SEED: int = 42

# --------------------------------------------------------------------------- #
# Filesystem layout
# --------------------------------------------------------------------------- #
# PROJECT_ROOT resolves to the repository root regardless of where the code is
# invoked from, so `python main.py` and `python -m src.eda` behave identically.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
EDA_DIR: Path = OUTPUTS_DIR / "eda"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
PORTFOLIOS_DIR: Path = OUTPUTS_DIR / "portfolios"
RISK_DIR: Path = OUTPUTS_DIR / "risk"
EXPLAIN_DIR: Path = OUTPUTS_DIR / "explainability"
ANOMALY_DIR: Path = OUTPUTS_DIR / "anomalies"
FORECAST_DIR: Path = OUTPUTS_DIR / "forecasting"
STRATEGIES_DIR: Path = OUTPUTS_DIR / "strategies"

for _d in (
    RAW_DIR, PROCESSED_DIR, EDA_DIR, MODELS_DIR, PORTFOLIOS_DIR,
    RISK_DIR, EXPLAIN_DIR, ANOMALY_DIR, FORECAST_DIR, STRATEGIES_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Financial constants
# --------------------------------------------------------------------------- #
TRADING_DAYS: int = 252          # trading days per year (annualisation factor)
RISK_FREE_RATE: float = 0.06     # 6% annualised — India 10Y G-Sec proxy
BENCHMARK_NAME: str = "NIFTY 50"

# --------------------------------------------------------------------------- #
# The canonical NIFTY-50 universe.
# Keys are the *processed-file* symbol (matches the per-stock CSV stem in the
# primary dataset). `M&M` ships as MM.csv on disk, handled by data_loader.
# Values are the analysis sector (see SECTOR_OVERRIDES below for the rationale).
# --------------------------------------------------------------------------- #
# Banks are split out of the broad "Financial Services" industry tag because
# their risk/return profile (rate-sensitive, high beta) differs materially from
# NBFCs / insurers, and the brief explicitly lists "Banking" as a sector.
BANK_SYMBOLS = {
    "HDFCBANK", "ICICIBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK", "SBIN",
}

# Map the metadata "Industry" string -> analysis sector label.
INDUSTRY_TO_SECTOR = {
    "FINANCIAL SERVICES": "Financial Services",
    "IT": "IT",
    "ENERGY": "Energy",
    "PHARMA": "Pharma",
    "METALS": "Metals",
    "AUTOMOBILE": "Auto",
    "CONSUMER GOODS": "FMCG",
    "TELECOM": "Telecom",
    "CEMENT & CEMENT PRODUCTS": "Cement",
    "CONSTRUCTION": "Construction",
    "FERTILISERS & PESTICIDES": "Chemicals",
    "SERVICES": "Services",
    "MEDIA & ENTERTAINMENT": "Media",
}

# Sectors treated as "defensive / low-beta" for the Conservative portfolio.
DEFENSIVE_SECTORS = {"FMCG", "Pharma", "Cement"}
# Utility-like names (regulated cash-flows) also count as defensive.
UTILITY_SYMBOLS = {"NTPC", "POWERGRID", "COALINDIA", "GAIL"}

# Sectors treated as "high-growth" for the Aggressive portfolio.
GROWTH_SECTORS = {"IT", "Banking", "Auto", "Financial Services"}

# --------------------------------------------------------------------------- #
# Modelling defaults (overridable from main.py / CLI)
# --------------------------------------------------------------------------- #
LSTM_LOOKBACK: int = 60          # trading days of history fed to the LSTM
TRAIN_FRAC: float = 0.70
VAL_FRAC: float = 0.15           # test fraction is the remaining 0.15

# A representative 10-stock subset (~2 per major sector) used when the full
# 50-stock training run is too expensive. See README "Performance note".
REPRESENTATIVE_SUBSET = [
    "RELIANCE", "ONGC",          # Energy
    "TCS", "INFY",               # IT
    "HDFCBANK", "ICICIBANK",     # Banking
    "SUNPHARMA", "CIPLA",        # Pharma
    "HINDUNILVR", "ITC",         # FMCG
    "MARUTI", "TATAMOTORS",      # Auto
    "TATASTEEL", "HINDALCO",     # Metals
]

# One representative ticker per major sector for the side-by-side
# actual-vs-predicted prediction plots.
PLOT_REPRESENTATIVES = ["RELIANCE", "TCS", "HDFCBANK", "SUNPHARMA", "MARUTI"]


def env_summary() -> str:
    """Return a short human-readable summary of the active configuration."""
    return (
        f"PROJECT_ROOT = {PROJECT_ROOT}\n"
        f"RAW_DIR      = {RAW_DIR}\n"
        f"SEED         = {SEED}  TRADING_DAYS = {TRADING_DAYS}  "
        f"RISK_FREE = {RISK_FREE_RATE:.2%}"
    )
