"""
feature_engineering.py
======================
Technical-indicator feature engineering for the predictor and explainability
modules. Every indicator required by the brief is implemented here using the
``ta`` library (with NumPy/Pandas fallbacks so the module degrades gracefully
if a specific ``ta`` sub-module is unavailable).

Indicator families
------------------
Trend       : SMA 20/50/200, EMA 12/26
Momentum    : MACD / signal / histogram, RSI(14), price momentum 5d & 10d
Volatility  : Bollinger upper/lower/width/%B, ATR(14), rolling vol 30d
Volume      : OBV, Volume SMA 20, Volume ratio
Returns     : daily log return, weekly (5d) return, monthly (21d) return

The canonical feature list is exposed as ``FEATURE_COLUMNS`` so the predictor
and SHAP modules share exactly the same ordering.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

try:
    from ta.trend import MACD, SMAIndicator, EMAIndicator
    from ta.momentum import RSIIndicator
    from ta.volatility import BollingerBands, AverageTrueRange
    from ta.volume import OnBalanceVolumeIndicator
    _HAS_TA = True
except Exception:                                   # pragma: no cover
    _HAS_TA = False

# Canonical, ordered feature list used everywhere downstream.
FEATURE_COLUMNS: List[str] = [
    # trend
    "sma_20", "sma_50", "sma_200", "ema_12", "ema_26",
    # momentum
    "macd", "macd_signal", "macd_hist", "rsi_14", "mom_5", "mom_10",
    # volatility
    "bb_high", "bb_low", "bb_width", "bb_pctb", "atr_14", "vol_30",
    # volume
    "obv", "vol_sma_20", "vol_ratio",
    # returns
    "log_ret", "weekly_ret", "monthly_ret",
]


def add_features(df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Append all technical indicators to a processed OHLCV frame.

    Parameters
    ----------
    df : DataFrame
        Processed stock frame indexed by date with at least
        ``open, high, low, close, volume`` columns.
    dropna : bool
        If True (default) drop the leading rows containing NaNs created by the
        indicator look-back windows (notably the 200-day SMA).

    Returns
    -------
    A new DataFrame containing the original columns plus ``FEATURE_COLUMNS``.
    """
    out = df.copy()
    close, high, low, vol = out["close"], out["high"], out["low"], out["volume"]

    # ---- Trend ----------------------------------------------------------- #
    if _HAS_TA:
        out["sma_20"] = SMAIndicator(close, 20).sma_indicator()
        out["sma_50"] = SMAIndicator(close, 50).sma_indicator()
        out["sma_200"] = SMAIndicator(close, 200).sma_indicator()
        out["ema_12"] = EMAIndicator(close, 12).ema_indicator()
        out["ema_26"] = EMAIndicator(close, 26).ema_indicator()
    else:
        out["sma_20"] = close.rolling(20).mean()
        out["sma_50"] = close.rolling(50).mean()
        out["sma_200"] = close.rolling(200).mean()
        out["ema_12"] = close.ewm(span=12, adjust=False).mean()
        out["ema_26"] = close.ewm(span=26, adjust=False).mean()

    # ---- Momentum -------------------------------------------------------- #
    if _HAS_TA:
        macd = MACD(close)
        out["macd"] = macd.macd()
        out["macd_signal"] = macd.macd_signal()
        out["macd_hist"] = macd.macd_diff()
        out["rsi_14"] = RSIIndicator(close, 14).rsi()
    else:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        out["macd"] = ema12 - ema26
        out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
        out["macd_hist"] = out["macd"] - out["macd_signal"]
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        out["rsi_14"] = 100 - 100 / (1 + rs)
    out["mom_5"] = close.pct_change(5)
    out["mom_10"] = close.pct_change(10)

    # ---- Volatility ------------------------------------------------------ #
    if _HAS_TA:
        bb = BollingerBands(close, window=20, window_dev=2)
        out["bb_high"] = bb.bollinger_hband()
        out["bb_low"] = bb.bollinger_lband()
        out["bb_width"] = bb.bollinger_wband()
        out["bb_pctb"] = bb.bollinger_pband()
        out["atr_14"] = AverageTrueRange(high, low, close, 14).average_true_range()
    else:
        mid = close.rolling(20).mean()
        sd = close.rolling(20).std()
        out["bb_high"] = mid + 2 * sd
        out["bb_low"] = mid - 2 * sd
        out["bb_width"] = (out["bb_high"] - out["bb_low"]) / mid
        out["bb_pctb"] = (close - out["bb_low"]) / (out["bb_high"] - out["bb_low"])
        tr = pd.concat([(high - low),
                        (high - close.shift()).abs(),
                        (low - close.shift()).abs()], axis=1).max(axis=1)
        out["atr_14"] = tr.rolling(14).mean()
    out["vol_30"] = close.pct_change().rolling(30).std()

    # ---- Volume ---------------------------------------------------------- #
    if _HAS_TA:
        out["obv"] = OnBalanceVolumeIndicator(close, vol).on_balance_volume()
    else:
        direction = np.sign(close.diff()).fillna(0)
        out["obv"] = (direction * vol).cumsum()
    out["vol_sma_20"] = vol.rolling(20).mean()
    out["vol_ratio"] = vol / out["vol_sma_20"].replace(0, np.nan)

    # ---- Returns --------------------------------------------------------- #
    out["log_ret"] = np.log(close / close.shift(1))
    out["weekly_ret"] = close.pct_change(5)
    out["monthly_ret"] = close.pct_change(21)

    out = out.replace([np.inf, -np.inf], np.nan)
    if dropna:
        out = out.dropna(subset=FEATURE_COLUMNS)
    return out


def feature_target_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the supervised target = next-day close, drop the final NaN row.

    Returns a frame with all features plus a ``target`` column suitable for
    both the LSTM (sequential) and XGBoost (flattened) predictors.
    """
    feat = add_features(df, dropna=True)
    feat["target"] = feat["close"].shift(-1)
    return feat.dropna(subset=["target"])
