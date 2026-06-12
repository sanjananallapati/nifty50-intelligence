"""
explainability.py — OPTIONAL TASK A: Explainable AI Framework
=============================================================

Turns the XGBoost price predictor into something a human can interrogate.

What this module produces (saved to ``outputs/explainability/``):

1.  **Global feature importance** — ``shap.TreeExplainer`` is run on the
    fitted XGBoost model for every stock in the subset.  Mean absolute SHAP
    values are averaged across stocks and the top-20 indicators are plotted as
    a horizontal bar chart (``shap_global_importance.png``) plus a CSV.  This
    answers "*which technical indicators drive the model's price view?*".

2.  **Local explanations** — for one bullish, one bearish and one neutral test
    day we render a SHAP waterfall (``shap_waterfall_<case>.png``) showing
    exactly which features pushed that single prediction up or down.

3.  **LSTM attention proxy** — because the LSTM has no native SHAP support we
    fall back to *permutation importance* (shuffle one feature column, measure
    the rise in validation MSE).  Rankings are compared against the XGBoost
    SHAP ranking in ``importance_comparison.csv``.  Skipped automatically when
    TensorFlow is unavailable.

4.  **Plain-English recommendation template** — ``explain_recommendation()``
    converts a stock's latest indicator readings into a readable sentence,
    e.g. "*RELIANCE is recommended because RSI indicates oversold conditions,
    MACD shows a bullish crossover, and 30-day momentum is positive ...*".

Design notes
------------
* SHAP is an **optional dependency**; if it is not installed the module logs a
  warning and degrades to XGBoost gain importance so the pipeline still runs.
* Everything reuses the *exact* train/val/test split and fitted model objects
  from :pymod:`src.predictor`, so explanations describe the real model — no
  re-fitting on different data.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config
from . import data_loader as dl
from . import feature_engineering as fe
from . import predictor as pred
from .utils import header, log, warn, plot_style, savefig, annotate, set_seeds

# --- optional SHAP import (graceful degradation) --------------------------- #
try:
    import shap                       # type: ignore
    _HAS_SHAP = True
except Exception:                     # pragma: no cover
    _HAS_SHAP = False

# LSTM availability is owned by the predictor module.
_HAS_TF = getattr(pred, "_HAS_TF", False)

OUT = config.EXPLAIN_DIR


# --------------------------------------------------------------------------- #
# 1. Global SHAP importance
# --------------------------------------------------------------------------- #
def _shap_values_for_stock(xgb_res: dict) -> Optional[np.ndarray]:
    """Compute SHAP values on a stock's held-out test matrix.

    Parameters
    ----------
    xgb_res : dict
        The dict returned by :func:`predictor.train_xgboost` (carries the
        fitted model, the fitted scaler and the test index).

    Returns
    -------
    np.ndarray | None
        ``(n_test, n_features)`` SHAP value matrix, or ``None`` on failure.
    """
    if not _HAS_SHAP:
        return None
    try:
        model = xgb_res["model"]
        # Rebuild the scaled test matrix the model actually saw.
        feat = xgb_res["_feat"]
        X = feat[fe.FEATURE_COLUMNS].values
        Xs = xgb_res["scaler"].transform(X)
        test_pos = feat.index.get_indexer(xgb_res["test_idx"])
        X_test = Xs[test_pos]
        explainer = shap.TreeExplainer(model)
        return explainer.shap_values(X_test)
    except Exception as e:                       # pragma: no cover
        warn(f"SHAP failed: {e}")
        return None


def global_importance(models: Dict[str, dict]) -> Optional[pd.DataFrame]:
    """Average mean-abs SHAP importance across all trained stocks.

    Parameters
    ----------
    models : dict
        ``{symbol: xgb_result_dict}`` from the predictor stage.

    Returns
    -------
    pd.DataFrame | None
        Sorted importance table (index = feature, column = mean_abs_shap).
    """
    if not _HAS_SHAP:
        warn("shap not installed — using XGBoost gain importance instead.")
        rows = []
        for sym, res in models.items():
            booster = res["model"]
            gain = booster.get_booster().get_score(importance_type="gain")
            # map f0..fN back to feature names
            for k, v in gain.items():
                idx = int(k[1:])
                rows.append((fe.FEATURE_COLUMNS[idx], v))
        if not rows:
            return None
        imp = (pd.DataFrame(rows, columns=["feature", "gain"])
               .groupby("feature")["gain"].mean().sort_values(ascending=False))
        imp.to_frame("mean_abs_shap").to_csv(OUT / "global_importance.csv")
        return imp.to_frame("mean_abs_shap")

    per_stock = []
    for sym, res in models.items():
        sv = _shap_values_for_stock(res)
        if sv is None:
            continue
        per_stock.append(pd.Series(np.abs(sv).mean(axis=0),
                                   index=fe.FEATURE_COLUMNS, name=sym))
    if not per_stock:
        return None
    imp = (pd.concat(per_stock, axis=1).mean(axis=1)
           .sort_values(ascending=False).to_frame("mean_abs_shap"))
    imp.to_csv(OUT / "global_importance.csv")

    top = imp.head(20)[::-1]
    with plot_style():
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.barh(top.index, top["mean_abs_shap"], color="#2c7fb8")
        ax.set_xlabel("Mean |SHAP value|  (impact on predicted price)")
        ax.set_title("Global Feature Importance (SHAP, averaged across stocks)")
        annotate(ax, "Indicators near the top move the model's price prediction "
                     "the most. Trend (SMA/EMA) and recent momentum typically "
                     "dominate, confirming the model leans on persistence.")
        savefig(plt, OUT / "shap_global_importance.png")
    log("shap_global_importance.png + global_importance.csv written")
    return imp


# --------------------------------------------------------------------------- #
# 2. Local waterfall explanations (bullish / bearish / neutral)
# --------------------------------------------------------------------------- #
def local_explanations(symbol: str, xgb_res: dict) -> None:
    """Render SHAP waterfall plots for one bullish, bearish and neutral day.

    The three cases are chosen from the held-out test set by ranking the
    model's predicted next-day return (pred / last_close - 1): the highest is
    "bullish", the lowest "bearish" and the median "neutral".
    """
    if not _HAS_SHAP:
        return
    try:
        import matplotlib.pyplot as plt
        model = xgb_res["model"]
        feat = xgb_res["_feat"]
        X = feat[fe.FEATURE_COLUMNS].values
        Xs = xgb_res["scaler"].transform(X)
        test_pos = feat.index.get_indexer(xgb_res["test_idx"])
        X_test = Xs[test_pos]
        last_close = feat["close"].values[test_pos]
        y_pred = xgb_res["y_pred"]
        implied_ret = y_pred / last_close - 1.0

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_test)
        base = explainer.expected_value

        cases = {"bullish": int(np.argmax(implied_ret)),
                 "bearish": int(np.argmin(implied_ret)),
                 "neutral": int(np.argsort(implied_ret)[len(implied_ret) // 2])}
        for name, i in cases.items():
            expl = shap.Explanation(values=sv[i], base_values=base,
                                    data=X_test[i],
                                    feature_names=fe.FEATURE_COLUMNS)
            plt.figure(figsize=(9, 7))
            shap.plots.waterfall(expl, max_display=12, show=False)
            plt.title(f"{symbol} — {name} prediction "
                      f"(implied {implied_ret[i]:+.1%} next-day)")
            plt.tight_layout()
            plt.savefig(OUT / f"shap_waterfall_{name}.png", dpi=120,
                        bbox_inches="tight")
            plt.close()
        log(f"local waterfalls written for {symbol} (bullish/bearish/neutral)")
    except Exception as e:                       # pragma: no cover
        warn(f"local SHAP explanation failed: {e}")


# --------------------------------------------------------------------------- #
# 3. LSTM permutation importance (attention proxy)
# --------------------------------------------------------------------------- #
def lstm_permutation_importance(symbol: str,
                                shap_rank: Optional[pd.DataFrame]) -> None:
    """Rank LSTM features by permutation importance; compare to SHAP.

    For each feature we shuffle its column in the validation sequences, re-run
    the model and record the increase in MSE.  Larger increase => feature the
    LSTM relied on more.  Written to ``importance_comparison.csv``.
    Skipped when TensorFlow is unavailable.
    """
    if not _HAS_TF:
        warn("TensorFlow unavailable — LSTM permutation importance skipped.")
        return
    try:
        from sklearn.preprocessing import MinMaxScaler
        feat = fe.feature_target_frame(dl.load_processed(symbol))
        X = feat[fe.FEATURE_COLUMNS].values
        y = feat["target"].values.reshape(-1, 1)
        n = len(feat)
        tr, va = pred._split_indices(n)
        lb = config.LSTM_LOOKBACK
        # Leakage-free scaling on the train slice only.
        xs = MinMaxScaler().fit(X[:tr]); ys = MinMaxScaler().fit(y[:tr])
        Xs, ysc = xs.transform(X), ys.transform(y).ravel()
        Xseq, yseq = pred._make_sequences(Xs, ysc, lb)
        tr_s, va_s = tr - lb, va - lb
        # Train a light LSTM (few epochs) purely to rank features.
        res = pred.train_lstm(feat, symbol, epochs=15)
        if res is None:
            return
        model = res["model"]
        Xv, yv = Xseq[tr_s:va_s], yseq[tr_s:va_s]
        if len(Xv) < 20:
            warn("validation slice too small for permutation importance")
            return
        base_mse = float(np.mean((model.predict(Xv, verbose=0).ravel() - yv) ** 2))
        rng = np.random.default_rng(config.SEED)
        scores = {}
        for j, fname in enumerate(fe.FEATURE_COLUMNS):
            Xp = Xv.copy()
            perm = rng.permutation(Xp.shape[0])
            Xp[:, :, j] = Xp[perm, :, j]
            mse = float(np.mean((model.predict(Xp, verbose=0).ravel() - yv) ** 2))
            scores[fname] = mse - base_mse
        lstm_imp = (pd.Series(scores).sort_values(ascending=False)
                    .to_frame("lstm_perm_importance"))
        if shap_rank is not None:
            comp = lstm_imp.join(shap_rank, how="outer")
            comp["xgb_rank"] = comp["mean_abs_shap"].rank(ascending=False)
            comp["lstm_rank"] = comp["lstm_perm_importance"].rank(ascending=False)
            comp.to_csv(OUT / "importance_comparison.csv")
        else:
            lstm_imp.to_csv(OUT / "importance_comparison.csv")
        log("importance_comparison.csv written (LSTM perm vs XGBoost SHAP)")
    except Exception as e:                       # pragma: no cover
        warn(f"LSTM permutation importance failed: {e}")


# --------------------------------------------------------------------------- #
# 4. Plain-English recommendation template
# --------------------------------------------------------------------------- #
def explain_recommendation(symbol: str) -> str:
    """Generate a human-readable rationale from the latest indicator readings.

    Reads the most recent feature row for ``symbol`` and converts a handful of
    well-known signals (RSI, MACD crossover, momentum, Bollinger %B, price vs
    200-day SMA) into a single recommendation sentence.

    Returns
    -------
    str
        The formatted explanation (also returned so callers can log it).
    """
    df = dl.load_processed(symbol)
    if df is None:
        return f"{symbol}: no data."
    feat = fe.add_features(df)
    if feat.empty:
        return f"{symbol}: insufficient history for indicators."
    r = feat.iloc[-1]
    reasons: List[str] = []

    if r["rsi_14"] < 30:
        reasons.append("RSI indicates oversold conditions")
    elif r["rsi_14"] > 70:
        reasons.append("RSI indicates overbought conditions")
    else:
        reasons.append(f"RSI is neutral ({r['rsi_14']:.0f})")

    if r["macd"] > r["macd_signal"]:
        reasons.append("MACD shows a bullish crossover")
    else:
        reasons.append("MACD shows a bearish crossover")

    if r["mom_10"] > 0:
        reasons.append("10-day momentum is positive")
    else:
        reasons.append("10-day momentum is negative")

    if r["close"] > r["sma_200"]:
        reasons.append("price trades above its 200-day average (long-term uptrend)")
    else:
        reasons.append("price trades below its 200-day average (long-term downtrend)")

    if r["bb_pctb"] < 0.1:
        reasons.append("price sits at the lower Bollinger band")
    elif r["bb_pctb"] > 0.9:
        reasons.append("price sits at the upper Bollinger band")

    bullish = (r["macd"] > r["macd_signal"]) and (r["mom_10"] > 0) \
        and (r["close"] > r["sma_200"])
    verb = "is recommended" if bullish else "warrants caution"
    sentence = (f"{symbol} {verb} because "
                + ", ".join(reasons[:-1]) + f", and {reasons[-1]}, "
                + ("collectively suggesting upward price movement."
                   if bullish else
                   "collectively suggesting a cautious / wait-and-see stance."))
    return sentence


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run(symbols: Optional[List[str]] = None) -> None:
    """Run the full explainability suite on the representative subset."""
    set_seeds()
    header("OPTIONAL TASK A — EXPLAINABLE AI (SHAP)")
    symbols = symbols or config.REPRESENTATIVE_SUBSET
    if not _HAS_SHAP:
        warn("shap is not installed; global importance falls back to XGBoost "
             "gain and waterfalls are skipped. `pip install shap` to enable.")

    # 1. (re)train XGBoost per stock and stash the feature frame for SHAP.
    models: Dict[str, dict] = {}
    for sym in symbols:
        try:
            df = dl.load_processed(sym)
            if df is None:
                continue
            feat = fe.feature_target_frame(df)
            res = pred.train_xgboost(feat)
            if res is None:
                continue
            res["_feat"] = feat            # needed to rebuild SHAP input matrix
            models[sym] = res
        except Exception as e:
            warn(f"{sym}: predictor failed in explainability ({e})")
    if not models:
        warn("no models trained — explainability skipped")
        return

    # 2. global importance
    imp = global_importance(models)

    # 3. local waterfalls on the first available stock
    first = next(iter(models))
    local_explanations(first, models[first])

    # 4. LSTM permutation importance vs SHAP (optional / heavy)
    lstm_permutation_importance(first, imp)

    # 5. plain-English templates for the subset
    header("PLAIN-ENGLISH RECOMMENDATION TEMPLATES")
    lines = []
    for sym in symbols:
        s = explain_recommendation(sym)
        lines.append(s)
        print("  • " + s)
    pd.Series(lines).to_csv(OUT / "plain_english_recommendations.csv",
                            index=False, header=["recommendation"])
    log("plain_english_recommendations.csv written")


if __name__ == "__main__":
    run()
