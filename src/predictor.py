"""
predictor.py
============
Stock Predictor Engine (Mandatory Task 2).

Two next-day closing-price models are trained and rigorously compared on a
strictly time-ordered 70/15/15 train/val/test split (no look-ahead leakage —
every scaler/model is fit on the training segment only):

  * Model A — LSTM (primary)
      60-day look-back sequences ->
      LSTM(128, return_sequences) -> Dropout(0.2) ->
      LSTM(64) -> Dropout(0.2) -> Dense(32, relu) -> Dense(1)
      Adam(1e-3), MSE loss, EarlyStopping(val_loss, patience=10).
      Target normalised per-stock with a MinMaxScaler fit on train only.
      Requires TensorFlow; if unavailable the LSTM is skipped gracefully and
      only XGBoost runs (clearly logged).

  * Model B — XGBoost (baseline)
      Same features flattened (non-sequential), same split.
      n_estimators=500, max_depth=6, learning_rate=0.01, subsample=0.8.

Metrics on the held-out test set: MAE, RMSE, R2, Directional Accuracy.
Outputs: per-stock weights to ``outputs/models/``, the full
``outputs/model_comparison.csv`` table, side-by-side actual-vs-predicted plots
for representative stocks, and a printed winner analysis.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config
from . import data_loader as dl
from . import feature_engineering as fe
from .utils import header, log, warn, plot_style, savefig, set_seeds

# Optional deep-learning stack
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dropout, Dense, Input
    from tensorflow.keras.callbacks import EarlyStopping
    _HAS_TF = True
except Exception:
    _HAS_TF = False

import xgboost as xgb


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                         last_close: np.ndarray) -> float:
    """Fraction of days where predicted move direction matches the actual move.

    Direction is measured against the *previous* actual close (``last_close``),
    so a correct call means the model got the up/down sign of the next-day
    change right — the metric that matters for trading, not just level error.
    """
    true_dir = np.sign(y_true - last_close)
    pred_dir = np.sign(y_pred - last_close)
    mask = true_dir != 0
    if mask.sum() == 0:
        return np.nan
    return float((true_dir[mask] == pred_dir[mask]).mean())


def _metrics(y_true, y_pred, last_close) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "DirAcc": directional_accuracy(y_true, y_pred, last_close),
    }


# --------------------------------------------------------------------------- #
# Split helper (time-ordered, leakage-free)
# --------------------------------------------------------------------------- #
def _split_indices(n: int) -> Tuple[int, int]:
    tr = int(n * config.TRAIN_FRAC)
    va = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))
    return tr, va


# --------------------------------------------------------------------------- #
# XGBoost baseline
# --------------------------------------------------------------------------- #
def train_xgboost(feat: pd.DataFrame) -> Optional[dict]:
    """Train the XGBoost baseline on flattened features for one stock.

    Returns a dict with test-set metrics, predictions and the fitted model, or
    ``None`` if there is not enough data.
    """
    X = feat[fe.FEATURE_COLUMNS].values
    y = feat["target"].values
    last_close = feat["close"].values
    n = len(feat)
    if n < 300:
        return None
    tr, va = _split_indices(n)
    # Scale features on train only (no leakage). Tree models don't need it, but
    # it keeps parity with the LSTM pipeline and stabilises early stopping.
    scaler = StandardScaler().fit(X[:tr])
    Xs = scaler.transform(X)

    model = xgb.XGBRegressor(
        n_estimators=500, max_depth=6, learning_rate=0.01, subsample=0.8,
        random_state=config.SEED, n_jobs=4, objective="reg:squarederror",
    )
    model.fit(Xs[:tr], y[:tr],
              eval_set=[(Xs[tr:va], y[tr:va])], verbose=False)

    y_test = y[va:]
    y_pred = model.predict(Xs[va:])
    m = _metrics(y_test, y_pred, last_close[va:])
    return {"metrics": m, "model": model, "scaler": scaler,
            "test_idx": feat.index[va:], "y_test": y_test, "y_pred": y_pred,
            "features": fe.FEATURE_COLUMNS}


# --------------------------------------------------------------------------- #
# LSTM primary
# --------------------------------------------------------------------------- #
def _make_sequences(X: np.ndarray, y: np.ndarray, lookback: int):
    """Build (samples, lookback, features) sequences and aligned targets."""
    xs, ys = [], []
    for i in range(lookback, len(X)):
        xs.append(X[i - lookback:i])
        ys.append(y[i])
    return np.asarray(xs), np.asarray(ys)


def build_lstm(n_features: int) -> "tf.keras.Model":
    """Construct the LSTM architecture specified in the brief."""
    model = Sequential([
        Input(shape=(config.LSTM_LOOKBACK, n_features)),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(64),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def train_lstm(feat: pd.DataFrame, symbol: str, epochs: int = 60
               ) -> Optional[dict]:
    """Train the per-stock LSTM with leakage-free per-stock MinMax scaling.

    Returns test metrics/predictions/model or ``None`` (skipped) if TF is
    missing or data is insufficient.
    """
    if not _HAS_TF:
        return None
    lb = config.LSTM_LOOKBACK
    X = feat[fe.FEATURE_COLUMNS].values.astype("float32")
    y = feat["target"].values.astype("float32").reshape(-1, 1)
    last_close = feat["close"].values
    n = len(feat)
    if n < lb + 300:
        return None
    tr, va = _split_indices(n)

    # Per-stock MinMax scalers fit on TRAIN rows only.
    x_scaler = MinMaxScaler().fit(X[:tr])
    y_scaler = MinMaxScaler().fit(y[:tr])
    Xs = x_scaler.transform(X); ys = y_scaler.transform(y).ravel()

    Xseq, yseq = _make_sequences(Xs, ys, lb)
    # Sequence i predicts row (i+lb); map split boundaries into sequence space.
    tr_s, va_s = tr - lb, va - lb
    Xtr, ytr = Xseq[:tr_s], yseq[:tr_s]
    Xva, yva = Xseq[tr_s:va_s], yseq[tr_s:va_s]
    Xte, yte = Xseq[va_s:], yseq[va_s:]
    if len(Xtr) < 50 or len(Xte) < 20:
        return None

    set_seeds()
    model = build_lstm(len(fe.FEATURE_COLUMNS))
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs,
              batch_size=32, callbacks=[es], verbose=0)

    pred_s = model.predict(Xte, verbose=0).ravel()
    y_pred = y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()
    y_test = y_scaler.inverse_transform(yte.reshape(-1, 1)).ravel()
    lc = last_close[va:][:len(y_test)]
    m = _metrics(y_test, y_pred, lc)

    model.save(config.MODELS_DIR / f"lstm_{symbol}.keras")
    return {"metrics": m, "model": model,
            "test_idx": feat.index[va:][:len(y_test)],
            "y_test": y_test, "y_pred": y_pred}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _plot_actual_vs_pred(symbol, xgb_res, lstm_res):
    """Side-by-side actual-vs-predicted plot for one representative stock."""
    with plot_style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
        for ax, res, name in ((axes[0], xgb_res, "XGBoost"),
                              (axes[1], lstm_res, "LSTM")):
            if res is None:
                ax.set_title(f"{symbol} — {name} (n/a)")
                ax.text(0.5, 0.5, "model unavailable", ha="center",
                        transform=ax.transAxes)
                continue
            ax.plot(res["test_idx"], res["y_test"], label="Actual", lw=1.1)
            ax.plot(res["test_idx"], res["y_pred"], label="Predicted",
                    lw=1.0, alpha=0.8)
            m = res["metrics"]
            ax.set_title(f"{symbol} — {name}  "
                         f"(RMSE={m['RMSE']:.1f}, DirAcc={m['DirAcc']:.0%})")
            ax.set_xlabel("Date"); ax.legend(fontsize=8)
        axes[0].set_ylabel("Close (INR)")
        savefig(plt, config.MODELS_DIR / f"pred_{symbol}.png")


def run(symbols=None, train_lstm_flag: bool = True, epochs: int = 60):
    """Train and compare both models across the chosen symbols.

    Parameters
    ----------
    symbols : list[str] | None
        Stocks to train on. Defaults to ``config.REPRESENTATIVE_SUBSET`` to
        keep runtime bounded (see the brief's performance note).
    train_lstm_flag : bool
        Set False (or run without TensorFlow installed) to skip the LSTM.
    """
    header("MANDATORY TASK 2 — STOCK PREDICTOR ENGINE (LSTM vs XGBoost)")
    if not _HAS_TF and train_lstm_flag:
        warn("TensorFlow not installed — LSTM will be skipped, XGBoost only.")
    syms = symbols or config.REPRESENTATIVE_SUBSET
    data = dl.load_all_processed()
    syms = [s for s in syms if s in data]
    log(f"training on {len(syms)} stocks: {', '.join(syms)}")

    rows = []
    try:
        from tqdm import tqdm
        it = tqdm(syms, desc="predict", unit="stk")
    except Exception:
        it = syms
    for s in it:
        try:
            feat = fe.feature_target_frame(data[s])
            xgb_res = train_xgboost(feat)
            lstm_res = train_lstm(feat, s, epochs) if train_lstm_flag else None
            if xgb_res:
                rows.append({"symbol": s, "model": "XGBoost", **xgb_res["metrics"]})
            if lstm_res:
                rows.append({"symbol": s, "model": "LSTM", **lstm_res["metrics"]})
            if s in config.PLOT_REPRESENTATIVES:
                _plot_actual_vs_pred(s, xgb_res, lstm_res)
        except Exception as e:                       # skip & log failed stocks
            warn(f"{s}: prediction failed ({e})")

    if not rows:
        warn("no models trained")
        return None
    comp = pd.DataFrame(rows)
    out = config.OUTPUTS_DIR / "model_comparison.csv"
    comp.to_csv(out, index=False)
    log(f"model_comparison.csv written ({len(comp)} rows)")

    _winner_analysis(comp)
    return comp


def _winner_analysis(comp: pd.DataFrame):
    """Print a clear per-metric winner analysis with rationale."""
    header("PREDICTOR — WINNER ANALYSIS")
    agg = comp.groupby("model")[["MAE", "RMSE", "R2", "DirAcc"]].mean()
    with pd.option_context("display.width", 120):
        print(agg.round(4).to_string())
    if len(agg) < 2:
        print("\nOnly one model available — install TensorFlow to compare LSTM.")
        return
    print()
    # Lower is better for MAE/RMSE; higher is better for R2/DirAcc.
    for metric, better in [("MAE", "min"), ("RMSE", "min"),
                           ("R2", "max"), ("DirAcc", "max")]:
        win = agg[metric].idxmin() if better == "min" else agg[metric].idxmax()
        print(f"  {metric:7s}: winner = {win}")
    print(
        "\nInterpretation: XGBoost usually wins level-accuracy (MAE/RMSE/R2) on "
        "range-bound stocks because gradient-boosted trees exploit the strong "
        "autocorrelation of price cheaply. BUT trees cannot extrapolate beyond "
        "the training price range, so for strongly-trending names whose test "
        "prices exceed anything seen in training (e.g. MARUTI) XGBoost R2 can go "
        "sharply negative — a key limitation. The LSTM, trained on MinMax-scaled "
        "sequences, handles such trends better and is often competitive on "
        "Directional Accuracy by capturing sequential momentum. For a "
        "decision-support tool Directional Accuracy matters most, so the two are "
        "reported together rather than ranked on RMSE alone. (A production fix is "
        "to predict next-day *return* rather than price level — noted in README.)"
    )


if __name__ == "__main__":
    set_seeds()
    run(train_lstm_flag=_HAS_TF)
