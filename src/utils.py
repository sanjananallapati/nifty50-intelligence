"""
utils.py
========
Small shared helpers used across every module: deterministic seeding, a
consistent logger / section-header printer, a matplotlib style context, and a
handful of vectorised financial primitives (log returns, drawdown, annualised
stats, Sharpe / Sortino, historical VaR / CVaR).

Keeping these in one place guarantees that, e.g., "annualised volatility" is
computed identically by the EDA, risk and portfolio modules.
"""
from __future__ import annotations

import os
import random
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seeds(seed: int = config.SEED) -> None:
    """Seed every RNG the platform can touch so runs are reproducible.

    Parameters
    ----------
    seed : int
        The global seed (defaults to ``config.SEED`` == 42).

    Notes
    -----
    TensorFlow / PyTorch are seeded only if importable so this stays cheap and
    dependency-light when the deep-learning extras are not installed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # optional, only if TF present
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass
    try:  # optional, only if torch present
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Logging / console
# --------------------------------------------------------------------------- #
def header(title: str, char: str = "=", width: int = 78) -> None:
    """Print a clearly delimited section header to stdout."""
    bar = char * width
    print(f"\n{bar}\n{title.center(width)}\n{bar}", flush=True)


def log(msg: str) -> None:
    """Lightweight timestamped log line."""
    print(f"  • {msg}", flush=True)


def warn(msg: str) -> None:
    """Print a warning to stderr without halting the pipeline."""
    print(f"  [!] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
@contextmanager
def plot_style():
    """Context manager applying a consistent seaborn/matplotlib theme.

    Usage
    -----
    >>> with plot_style():
    ...     fig, ax = plt.subplots()
    """
    import matplotlib
    matplotlib.use("Agg")  # headless / file-only backend
    import matplotlib.pyplot as plt
    import seaborn as sns

    with plt.style.context("seaborn-v0_8-whitegrid"):
        sns.set_palette("deep")
        plt.rcParams.update({
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "figure.autolayout": True,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "font.size": 9,
        })
        yield plt


def annotate(ax, text: str) -> None:
    """Attach a 2-3 line business-implication annotation under an Axes.

    The text is rendered in a soft box at the bottom of the figure so every
    EDA chart carries an explicit interpretation, as required by the brief.
    """
    ax.figure.text(
        0.01, -0.02, text, ha="left", va="top", fontsize=8,
        style="italic", wrap=True,
        bbox=dict(boxstyle="round,pad=0.4", fc="#fffbe6", ec="#e0c97f", lw=0.8),
    )


def savefig(plt, path, tight: bool = True) -> None:
    """Save and close the current figure, ensuring annotations are not clipped."""
    if tight:
        plt.savefig(path, bbox_inches="tight")
    else:
        plt.savefig(path)
    plt.close("all")


# --------------------------------------------------------------------------- #
# Financial primitives  (single source of truth for the whole platform)
# --------------------------------------------------------------------------- #
def log_returns(close: pd.Series) -> pd.Series:
    """Daily log returns: ln(P_t / P_{t-1})."""
    return np.log(close / close.shift(1))


def simple_returns(close: pd.Series) -> pd.Series:
    """Daily simple (arithmetic) returns."""
    return close.pct_change()


def annualised_return(daily_returns: pd.Series,
                      trading_days: int = config.TRADING_DAYS) -> float:
    """Geometric annualised return from a series of daily *simple* returns."""
    r = daily_returns.dropna()
    if r.empty:
        return np.nan
    growth = float((1.0 + r).prod())
    years = len(r) / trading_days
    if years <= 0 or growth <= 0:
        return np.nan
    return growth ** (1.0 / years) - 1.0


def annualised_vol(daily_returns: pd.Series,
                   trading_days: int = config.TRADING_DAYS) -> float:
    """Annualised volatility: std(daily) * sqrt(252)."""
    return float(daily_returns.dropna().std(ddof=1) * np.sqrt(trading_days))


def sharpe_ratio(daily_returns: pd.Series,
                 rf: float = config.RISK_FREE_RATE,
                 trading_days: int = config.TRADING_DAYS) -> float:
    """Annualised Sharpe ratio = (ann_return - rf) / ann_vol."""
    vol = annualised_vol(daily_returns, trading_days)
    if vol == 0 or np.isnan(vol):
        return np.nan
    return (annualised_return(daily_returns, trading_days) - rf) / vol


def sortino_ratio(daily_returns: pd.Series,
                  rf: float = config.RISK_FREE_RATE,
                  trading_days: int = config.TRADING_DAYS) -> float:
    """Annualised Sortino ratio — penalises only downside deviation."""
    r = daily_returns.dropna()
    downside = r[r < 0]
    dd = downside.std(ddof=1) * np.sqrt(trading_days)
    if dd == 0 or np.isnan(dd):
        return np.nan
    return (annualised_return(r, trading_days) - rf) / dd


def drawdown_curve(daily_returns: pd.Series) -> pd.Series:
    """Running drawdown series (fraction below the running peak, <= 0)."""
    cum = (1.0 + daily_returns.fillna(0)).cumprod()
    peak = cum.cummax()
    return cum / peak - 1.0


def max_drawdown(daily_returns: pd.Series) -> float:
    """Maximum (most negative) drawdown over the series."""
    dd = drawdown_curve(daily_returns)
    return float(dd.min()) if not dd.empty else np.nan


def historical_var(daily_returns: pd.Series, level: float = 0.95) -> float:
    """Historical Value-at-Risk: the (1-level) empirical quantile of returns.

    Returned as a (typically negative) daily return, e.g. -0.032 == a 3.2%
    one-day loss is exceeded only 5% of the time at the 95% level.
    """
    r = daily_returns.dropna()
    if r.empty:
        return np.nan
    return float(np.percentile(r, (1.0 - level) * 100.0))


def historical_cvar(daily_returns: pd.Series, level: float = 0.95) -> float:
    """Conditional VaR / Expected Shortfall: mean of returns beyond the VaR."""
    r = daily_returns.dropna()
    var = historical_var(r, level)
    tail = r[r <= var]
    return float(tail.mean()) if not tail.empty else np.nan


def beta(stock_returns: pd.Series, market_returns: pd.Series) -> float:
    """CAPM beta = Cov(stock, market) / Var(market) on aligned daily returns."""
    df = pd.concat([stock_returns, market_returns], axis=1, join="inner").dropna()
    if len(df) < 30:
        return np.nan
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])
    var_m = cov[1, 1]
    return float(cov[0, 1] / var_m) if var_m else np.nan


def cagr(close: pd.Series) -> float:
    """Compound annual growth rate from a price series."""
    s = close.dropna()
    if len(s) < 2:
        return np.nan
    years = (s.index[-1] - s.index[0]).days / 365.25
    if years <= 0 or s.iloc[0] <= 0:
        return np.nan
    return (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
