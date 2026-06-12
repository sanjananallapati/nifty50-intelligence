"""
main.py — NIFTY-50 Investment Intelligence Platform : pipeline entry point
==========================================================================

Runs the full analytical pipeline end-to-end, in dependency order::

    data_loader  →  eda  →  predictor  →  portfolio  →  risk
                 →  explainability  →  strategies  →  anomalies  →  forecasting

Everything is reproducible: ``set_seeds(42)`` is the very first thing called.

Usage
-----
    python main.py                      # full pipeline, all 50 stocks
    python main.py --quick              # fast run on the representative subset
    python main.py --skip-lstm          # XGBoost only (no TensorFlow needed)
    python main.py --raw-dir path/to/raw
    python main.py --tasks eda,portfolio,risk      # run a chosen subset
    python main.py --tasks all --quick --skip-lstm # typical laptop run

Tasks accepted by ``--tasks`` (comma-separated, or ``all``):
    data, eda, predictor, portfolio, risk,
    explainability, strategies, anomalies, forecasting

Notes
-----
* The mandatory tasks (eda, predictor, portfolio, risk) always run under
  ``all``; optional tasks are included too but each degrades gracefully if its
  optional dependency (TensorFlow / SHAP / Prophet) is missing.
* ``--quick`` restricts every stage to ``config.REPRESENTATIVE_SUBSET`` so the
  whole pipeline finishes in minutes on a CPU-only machine.
"""
from __future__ import annotations

import argparse
import time

from src import config
from src.utils import set_seeds, header, log, warn

ALL_TASKS = ["data", "eda", "predictor", "portfolio", "risk",
             "explainability", "strategies", "anomalies", "forecasting"]


def parse_args() -> argparse.Namespace:
    """Parse command-line options controlling scope and cost of the run."""
    p = argparse.ArgumentParser(
        description="NIFTY-50 Investment Intelligence Platform pipeline.")
    p.add_argument("--raw-dir", default=str(config.RAW_DIR),
                   help="directory containing the two unzipped raw datasets")
    p.add_argument("--quick", action="store_true",
                   help="run on the representative stock subset only (fast)")
    p.add_argument("--skip-lstm", action="store_true",
                   help="skip LSTM training (XGBoost-only predictor)")
    p.add_argument("--tasks", default="all",
                   help="comma-separated task list or 'all' (see module docstring)")
    p.add_argument("--epochs", type=int, default=60,
                   help="LSTM training epochs (when LSTM is enabled)")
    return p.parse_args()


def main() -> None:
    """Orchestrate the full pipeline according to CLI options."""
    args = parse_args()
    set_seeds(config.SEED)                       # reproducibility first

    tasks = ALL_TASKS if args.tasks.strip() == "all" \
        else [t.strip() for t in args.tasks.split(",") if t.strip()]
    subset = config.REPRESENTATIVE_SUBSET if args.quick else None

    header("NIFTY-50 INVESTMENT INTELLIGENCE PLATFORM")
    print(config.env_summary())
    print(f"  tasks      : {', '.join(tasks)}")
    print(f"  scope      : {'representative subset' if args.quick else 'all stocks'}")
    print(f"  LSTM       : {'disabled' if args.skip_lstm else 'enabled'}")
    t0 = time.time()

    # Shared state passed between stages (avoids recomputation).
    portfolios = None
    risk_tab = None

    # 1. DATA — build the merged/cleaned processed dataset + benchmark.
    if "data" in tasks:
        from src import data_loader as dl
        from pathlib import Path
        header("STAGE 1 — DATA INGESTION & MERGING")
        dl.build_processed_dataset(raw_dir=Path(args.raw_dir), symbols=subset)
        dl.load_benchmark(raw_dir=Path(args.raw_dir))

    # 2. EDA
    if "eda" in tasks:
        from src import eda
        eda.run(symbols=subset)

    # 3. PREDICTOR
    if "predictor" in tasks:
        from src import predictor
        predictor.run(symbols=subset,
                      train_lstm_flag=not args.skip_lstm,
                      epochs=args.epochs)

    # 4. PORTFOLIO
    if "portfolio" in tasks:
        from src import portfolio
        portfolios = portfolio.run(symbols=subset)

    # 5. RISK
    if "risk" in tasks:
        from src import risk
        if portfolios is None:
            from src import portfolio
            portfolios = portfolio.run(symbols=subset)
        risk.run(portfolios=portfolios, symbols=subset)
        # cache the per-stock risk table for downstream optional tasks
        try:
            from src import data_loader as dl
            data = dl.load_all_processed(subset)
            risk_tab = risk.stock_risk_table(data, dl.benchmark_returns(),
                                             dl.sector_map())
        except Exception as e:
            warn(f"could not cache risk table ({e})")

    # 6. EXPLAINABILITY (Optional A)
    if "explainability" in tasks:
        from src import explainability
        explainability.run(symbols=subset)

    # 7. STRATEGIES (Optional B)
    if "strategies" in tasks:
        from src import strategies
        if portfolios is None:
            from src import portfolio
            portfolios = portfolio.run(symbols=subset)
        strategies.run(portfolios=portfolios, risk_tab=risk_tab)

    # 8. ANOMALY DETECTION (Optional C)
    if "anomalies" in tasks:
        from src import anomaly_detection
        anomaly_detection.run(symbols=subset)

    # 9. FORECASTING (Optional D)
    if "forecasting" in tasks:
        from src import forecasting
        if portfolios is None:
            from src import portfolio
            portfolios = portfolio.run(symbols=subset)
        forecasting.run(portfolios=portfolios, symbols=subset)

    header("PIPELINE COMPLETE")
    log(f"total wall-clock time: {time.time() - t0:,.1f}s")
    log(f"all artefacts saved under: {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
