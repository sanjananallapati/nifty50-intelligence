# NIFTY-50 Investment Intelligence Platform

An end-to-end, AI-powered investment intelligence platform built on two decades
of NIFTY-50 market data. It turns raw OHLCV history into **decision-support
artefacts**: exploratory analytics, a stock-price predictor (LSTM vs XGBoost),
three optimised investor portfolios, a full risk dossier, SHAP explanations,
personalised SIP strategies, market-anomaly detection, and volatility/return
forecasting.

The focus is decision support, not just prediction — every chart is annotated
with its business implication, every recommendation is backed by quantitative
evidence, and every model is explainable.

---

## 1. What it does (task map)

| Task | Module | Output folder |
|------|--------|---------------|
| **Mandatory 1** — Exploratory Data Analysis | `src/eda.py` | `outputs/eda/` |
| **Mandatory 2** — Stock Predictor (LSTM + XGBoost) | `src/predictor.py` | `outputs/models/`, `outputs/model_comparison.csv` |
| **Mandatory 3** — Portfolio Construction (3 profiles) | `src/portfolio.py` | `outputs/portfolios/` |
| **Mandatory 4** — Risk Assessment | `src/risk.py` | `outputs/risk/` |
| **Optional A** — Explainable AI (SHAP) | `src/explainability.py` | `outputs/explainability/` |
| **Optional B** — Personalised Strategies | `src/strategies.py` | `outputs/strategies/` |
| **Optional C** — Market Anomaly Detection | `src/anomaly_detection.py` | `outputs/anomalies/` |
| **Optional D** — Forecasting (GARCH / Prophet / Monte-Carlo) | `src/forecasting.py` | `outputs/forecasting/` |

Two supporting modules underpin everything:

* **`src/config.py`** — all paths, the global seed (`42`), trading-day count
  (252), risk-free rate (6%), sector maps, model hyper-parameters, and the
  representative-subset definition. Creates the output folders on import.
* **`src/utils.py`** — the single source of truth for every financial
  primitive (log/simple returns, annualised return & vol, Sharpe, Sortino,
  drawdown, VaR, CVaR, beta, CAGR) plus seeding and plotting helpers. Every
  other module reuses these, so the maths is defined once.

---

## 2. Datasets & placement

Only the two organiser-provided datasets are used (no live data / APIs / news).

1. **Primary** — [`rohanrao/nifty50-stock-market-data`](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data)
   (Jan 2000 – Apr 2021): per-stock `<SYMBOL>.csv`, `NIFTY50_all.csv`,
   `stock_metadata.csv`.
2. **Secondary** — [`stoicstatic/india-stock-data-nse-1990-2020`](https://www.kaggle.com/datasets/stoicstatic/india-stock-data-nse-1990-2020)
   (1990 – 2020): `Datasets/SCRIP/<SYMBOL>.csv` (deeper history) and
   `Datasets/INDEX/NIFTY 50.csv` (benchmark back to 1990).

Download and unzip **both** so the raw tree looks like this (the loader
auto-discovers files recursively, so exact sub-folder names are flexible):

```
data/raw/
├── primary/                 # rohanrao dataset
│   ├── RELIANCE.csv ... (50 stocks)
│   ├── NIFTY50_all.csv
│   └── stock_metadata.csv
└── secondary/               # stoicstatic dataset
    └── Datasets/
        ├── SCRIP/  RELIANCE.csv ...
        └── INDEX/  NIFTY 50.csv
```

> **Symbol note:** `M&M` ships as `MM.csv` in both datasets; this is handled
> automatically by `data_loader.symbol_to_stem()`.

---

## 3. Environment setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
```

`requirements.txt` pins every core dependency. Two heavy extras are **optional**
and the pipeline degrades gracefully without them (see §6):

```bash
pip install tensorflow==2.16.1   # enables the LSTM price model
pip install prophet==1.1.5       # enables Prophet sector forecasting
```

---

## 4. Running the pipeline

A single entry point orchestrates all stages in dependency order:

```bash
python main.py                          # full pipeline, all 50 stocks
python main.py --quick                  # representative subset (fast, ~minutes)
python main.py --skip-lstm              # XGBoost-only (no TensorFlow needed)
python main.py --quick --skip-lstm      # typical CPU-laptop run
python main.py --tasks eda,portfolio,risk     # run a chosen subset of tasks
python main.py --raw-dir /path/to/data/raw    # custom raw location
```

`--tasks` accepts any comma-separated combination of:
`data, eda, predictor, portfolio, risk, explainability, strategies, anomalies, forecasting`
(or `all`).

Each module is also runnable on its own for debugging, e.g.
`python -m src.risk` or `python -m src.forecasting`.

**Reproducibility:** `set_seeds(42)` (numpy / random / TensorFlow when present)
is the first call in `main.py`, and all train/val/test splits are strictly
time-ordered, so a clean checkout reproduces the same numbers.

---

## 5. Methodology highlights

### Data merging (`data_loader.py`)
For each stock we concatenate primary + secondary, **deduplicate by date
preferring the primary dataset**, sort chronologically, and forward-fill only
*minor* gaps (≤ 3 trading days) via a business-day reindex + `ffill(limit=3)` on
price columns (filled rows carry zero volume and an `is_filled` flag). Gaps
longer than 3 days are left as genuine breaks. Every decision per stock is
logged to **`data/processed/merge_report.csv`**. In practice the secondary set
extends history substantially — e.g. RELIANCE runs from **1996** (≈25.5 years,
6,652 rows) instead of 2000.

### Feature engineering (`feature_engineering.py`)
23 technical indicators across trend (SMA 20/50/200, EMA 12/26), momentum
(MACD + signal + histogram, RSI-14, 5/10-day momentum), volatility (Bollinger
upper/lower/width/%B, ATR-14, 30-day rolling vol) and volume (OBV, volume SMA-20,
volume ratio), plus daily/weekly/monthly returns. Built with the `ta` library
(numpy fallbacks included). NaN warm-up rows are dropped.

### Predictor (`predictor.py`)
* **LSTM** (primary): 60-day lookback → LSTM(128, seq) → Dropout → LSTM(64) →
  Dropout → Dense(32, relu) → Dense(1), per-stock MinMax scaling fit on train
  only, Adam(1e-3), MSE, EarlyStopping(patience=10). Weights saved to
  `outputs/models/lstm_<SYM>.keras`.
* **XGBoost** (baseline): same features flattened; `n_estimators=500,
  max_depth=6, learning_rate=0.01, subsample=0.8`.
* **Split:** strict 70 / 15 / 15 train/val/test — no leakage.
* **Metrics:** MAE, RMSE, R², Directional Accuracy → `outputs/model_comparison.csv`,
  with actual-vs-predicted plots for 5 representative stocks.

### Portfolios (`portfolio.py`, PyPortfolioOpt)
Mean-variance optimisation on the last 5 years (Ledoit-Wolf shrinkage cov,
252-day annualisation): **Conservative** = min-volatility, ≤5% per name,
defensive tilt; **Balanced** = max-Sharpe (rf = 6%), ≤10%; **Aggressive** =
efficient-return at the top-quartile target, ≤15%, growth tilt. Each profile
emits weights CSV (with sector + rationale), pie/bar charts, and a combined
backtest vs the NIFTY-50.

### Risk (`risk.py`)
Per-stock and per-portfolio: annualised vol, Sharpe, Sortino, max drawdown,
risk-adjusted return, beta vs NIFTY, VaR-95% and CVaR-95% (historical method).
Visuals: risk-return bubble scatter, portfolio drawdown curves, a sector
risk heatmap and a VaR bar chart of the 10 riskiest / safest names.

---

## 6. Graceful degradation (optional dependencies)

The platform always produces a complete set of results. Optional heavy
dependencies are feature-flagged:

| Missing library | Affected feature | Fallback behaviour |
|-----------------|------------------|--------------------|
| **TensorFlow** | LSTM price model; LSTM permutation importance | XGBoost still trains and is reported; LSTM rows/plots are skipped with a logged warning |
| **SHAP** | Global + local explanations | Falls back to XGBoost gain importance; waterfalls skipped |
| **Prophet** | Sector-return forecasting | Falls back to a statsmodels Exponential-Smoothing (ETS) forecast with a normal-approx band |

`arch` (GARCH) and `hmmlearn` (HMM regimes) are in `requirements.txt`, so
Optional C and the GARCH half of Optional D run out of the box.

---

## 7. Output catalogue

```
outputs/
├── eda/                 price trends, return distributions + skew/kurtosis,
│                        sector cumulative returns, correlation heatmap +
│                        low-corr pairs, volume/liquidity, rolling volatility,
│                        coverage report, CAGR leaderboard, drawdown curves,
│                        00_master_summary.csv
├── models/              lstm_<SYM>.keras (if TF), pred_<SYM>.png
├── model_comparison.csv full LSTM-vs-XGBoost metric table
├── portfolios/          portfolio_{conservative,balanced,aggressive}.csv,
│                        weights_*.png, backtest_vs_benchmark.png,
│                        performance_summary.csv
├── risk/                risk_report.csv, portfolio_risk.csv,
│                        risk_return_scatter.png, sector_risk_heatmap.png,
│                        var_barchart.png
├── explainability/      shap_global_importance.png, shap_waterfall_*.png,
│                        global_importance.csv, importance_comparison.csv,
│                        plain_english_recommendations.csv
├── strategies/          strategy_<persona>.txt, sip_<persona>.csv (3 personas)
├── anomalies/           anomaly_log.csv, 01_anomaly_timeline.png,
│                        02_event_crossref.csv, 03_anomaly_heatmap.png,
│                        04_hmm_regimes.png, hmm_regime_labels.csv
└── forecasting/         garch_<SYM>.png, garch_summary.csv,
                         sector_forecast_<SECTOR>.csv, sector_return_forecast.png,
                         montecarlo_<profile>.png, monte_carlo_summary.csv
```

---

## 8. Assumptions & limitations

* **Adjusted close.** The NSE files have no `Adj Close` column, so the daily
  `Close` is used as the adjusted close. Pre-adjustment splits/bonuses in the
  oldest history can therefore exaggerate some very long-run drawdowns — a known
  artefact, documented rather than silently corrected.
* **Predicting price, not return.** The predictor targets next-day *price* (as
  specified). Tree models cannot extrapolate beyond their training range, so a
  stock whose test-period price exceeds anything seen in training can show a poor
  R² even with good directional accuracy. **For production, predict returns (or
  log-returns) and reconstruct price** — noted in `predictor.py`.
* **Compute / subset.** Training all 50 LSTMs is GPU-heavy. Use `--quick` to run
  the representative subset (≈2 stocks per major sector, defined in
  `config.REPRESENTATIVE_SUBSET`); the full universe runs with plain `python
  main.py`. This choice is stated in code comments and here.
* **Forecasts are historical-analogue projections**, not guarantees. SIP and
  Monte-Carlo figures assume return distributions resemble the past; intervals
  communicate uncertainty but cannot capture regime breaks.

---

## 9. Project structure

```
nifty50-investment-platform/
├── data/
│   ├── raw/            # place the two unzipped datasets here
│   └── processed/      # auto-generated merged data + merge_report.csv
├── src/
│   ├── config.py            # paths, seed, constants, sector maps
│   ├── utils.py             # financial primitives + plotting/seeding helpers
│   ├── data_loader.py       # ingestion, merging, cleaning, benchmark
│   ├── feature_engineering.py
│   ├── eda.py               # Mandatory 1
│   ├── predictor.py         # Mandatory 2
│   ├── portfolio.py         # Mandatory 3
│   ├── risk.py              # Mandatory 4
│   ├── explainability.py    # Optional A
│   ├── strategies.py        # Optional B
│   ├── anomaly_detection.py # Optional C
│   └── forecasting.py       # Optional D
├── outputs/            # all generated charts, tables and model files
├── main.py             # single entry point
├── requirements.txt
└── README.md
```
