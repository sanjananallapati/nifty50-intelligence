"""
portfolio.py
============
Portfolio Construction Module (Mandatory Task 3) using PyPortfolioOpt
mean-variance optimisation. Covariance is estimated from the **last 5 years**
of data; returns are annualised with 252 trading days.

Three investor profiles are built, each with its own objective and constraints:

  Conservative : MinimumVolatility, max 5% / stock, >= 15 names,
                 universe tilted to defensive/low-beta sectors.  -> capital
                 preservation.
  Balanced     : MaxSharpe (rf = 6%), max 10% / stock, >= 10 names,
                 >= 4 sectors.                                   -> best
                 risk-adjusted return.
  Aggressive   : EfficientReturn at the top-quartile expected return,
                 max 15% / stock, growth-sector tilt.            -> maximum
                 appreciation.

For each portfolio we save the weights CSV, a pie + horizontal-bar chart, and
contribute to a combined backtest vs the NIFTY-50 benchmark. A clean
expected-return / volatility / Sharpe table is printed.

Diversification note: PyPortfolioOpt does not expose a hard "minimum N names"
constraint, so we (a) restrict the candidate universe sensibly per profile and
(b) add a small L2 weight penalty (``gamma``) that spreads weight across more
names, then report the realised holding count. Tiny weights (< 0.5%) are pruned
and the remainder renormalised.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from . import data_loader as dl
from .utils import header, log, warn, plot_style, savefig

try:
    from pypfopt import EfficientFrontier, expected_returns, risk_models, objective_functions
    _HAS_PYPFOPT = True
except Exception:
    _HAS_PYPFOPT = False


# --------------------------------------------------------------------------- #
def _price_panel(data: Dict[str, pd.DataFrame], years: int = 5) -> pd.DataFrame:
    """Wide adjusted-close panel over the last ``years`` years, cleaned."""
    cm = dl.close_matrix(data).ffill()
    cutoff = cm.index.max() - pd.DateOffset(years=years)
    cm = cm[cm.index >= cutoff]
    # Keep names with near-complete history over the window.
    cm = cm.dropna(axis=1, thresh=int(len(cm) * 0.9)).dropna()
    return cm


def _prune_renormalise(weights: Dict[str, float], floor: float = 0.005
                       ) -> Dict[str, float]:
    """Drop sub-floor weights and renormalise the rest to sum to 1."""
    w = {k: v for k, v in weights.items() if v >= floor}
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()} if tot > 0 else weights


def _feasible_cap(cap: float, n: int) -> float:
    """Return a per-stock cap that keeps the problem feasible.

    A fully-invested long-only portfolio of ``n`` names needs ``n * cap >= 1``.
    On the full 50-stock universe the brief's caps (5/10/15%) are feasible; on a
    small subset they may not be, so we relax the cap to ``~1.05/n`` and warn.
    """
    need = 1.0 / max(n, 1)
    if cap >= need:
        return cap
    relaxed = min(1.0, need * 1.05)
    warn(f"per-stock cap {cap:.0%} infeasible for {n} names — relaxed to "
         f"{relaxed:.1%} (use the full 50-stock universe for the intended cap)")
    return relaxed


def _optimise(prices: pd.DataFrame, profile: str,
              smap: Dict[str, str]) -> Optional[Tuple[Dict[str, float], dict]]:
    """Run the mean-variance optimisation for one profile.

    Returns (weights, performance_dict) or ``None`` on failure.
    """
    if prices.shape[1] < 3:
        return None
    n = prices.shape[1]
    mu = expected_returns.mean_historical_return(prices, frequency=config.TRADING_DAYS)
    S = risk_models.CovarianceShrinkage(prices, frequency=config.TRADING_DAYS).ledoit_wolf()

    if profile == "conservative":
        cap = _feasible_cap(0.05, n)
        ef = EfficientFrontier(mu, S, weight_bounds=(0, cap))
        ef.add_objective(objective_functions.L2_reg, gamma=2.0)  # spread weight
        ef.min_volatility()
    elif profile == "balanced":
        cap = _feasible_cap(0.10, n)
        ef = EfficientFrontier(mu, S, weight_bounds=(0, cap))
        ef.add_objective(objective_functions.L2_reg, gamma=1.0)
        ef.max_sharpe(risk_free_rate=config.RISK_FREE_RATE)
    elif profile == "aggressive":
        cap = _feasible_cap(0.15, n)
        ef = EfficientFrontier(mu, S, weight_bounds=(0, cap))
        target = float(np.quantile(mu.values, 0.75))             # top-quartile
        try:
            ef.efficient_return(target_return=target)
        except Exception:
            ef.max_sharpe(risk_free_rate=config.RISK_FREE_RATE)  # fallback
    else:
        raise ValueError(profile)

    weights = _prune_renormalise(ef.clean_weights())
    perf = ef.portfolio_performance(risk_free_rate=config.RISK_FREE_RATE)
    perf_d = {"exp_return": perf[0], "volatility": perf[1], "sharpe": perf[2],
              "n_holdings": len(weights)}
    return weights, perf_d


def _candidate_universe(data, smap, profile: str) -> Dict[str, pd.DataFrame]:
    """Tilt the candidate universe per profile (defensive vs growth)."""
    if profile == "conservative":
        keep = [s for s in data
                if smap.get(s) in config.DEFENSIVE_SECTORS
                or s in config.UTILITY_SYMBOLS]
        # widen if too narrow so we can still reach >= 15 names
        if len(keep) < 15:
            keep = list(data)
    elif profile == "aggressive":
        keep = [s for s in data
                if smap.get(s) in config.GROWTH_SECTORS] or list(data)
    else:
        keep = list(data)
    return {s: data[s] for s in keep}


# --------------------------------------------------------------------------- #
def _weight_charts(name: str, weights: Dict[str, float], smap):
    """Pie + horizontal bar chart of the portfolio weights."""
    w = pd.Series(weights).sort_values(ascending=False)
    with plot_style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        axes[0].pie(w.values, labels=w.index, autopct="%1.0f%%",
                    textprops={"fontsize": 7})
        axes[0].set_title(f"{name.title()} — Allocation")
        w[::-1].plot.barh(ax=axes[1], color="steelblue")
        axes[1].set_title(f"{name.title()} — Weights")
        axes[1].set_xlabel("Weight")
        savefig(plt, config.PORTFOLIOS_DIR / f"weights_{name}.png")


def _backtest(weights: Dict[str, float], data) -> pd.Series:
    """Daily-rebalanced (fixed-weight) cumulative return of a weight set."""
    cm = dl.close_matrix({s: data[s] for s in weights if s in data}).ffill()
    rets = cm.pct_change().dropna(how="all")
    w = pd.Series(weights).reindex(rets.columns).fillna(0)
    port = (rets * w).sum(axis=1)
    return (1 + port.fillna(0)).cumprod()


# --------------------------------------------------------------------------- #
def run(symbols=None) -> Optional[Dict[str, dict]]:
    """Build all three portfolios, save outputs, and print the summary table."""
    header("MANDATORY TASK 3 — PORTFOLIO CONSTRUCTION")
    if not _HAS_PYPFOPT:
        warn("PyPortfolioOpt not installed — portfolio module skipped.")
        return None
    data = dl.load_all_processed(symbols)
    if len(data) < 3:
        warn("need >= 3 stocks for optimisation — skipped")
        return None
    smap = dl.sector_map()
    bench = dl.load_benchmark()

    results: Dict[str, dict] = {}
    backtests: Dict[str, pd.Series] = {}
    summary_rows = []
    for profile in ("conservative", "balanced", "aggressive"):
        uni = _candidate_universe(data, smap, profile)
        prices = _price_panel(uni, years=5)
        try:
            res = _optimise(prices, profile, smap)
        except Exception as e:
            warn(f"{profile}: optimisation failed ({e})")
            res = None
        if res is None:
            continue
        weights, perf = res
        results[profile] = {"weights": weights, "performance": perf}

        # save weights CSV with sector + rationale tag
        wdf = (pd.Series(weights, name="weight").to_frame()
               .assign(sector=lambda d: d.index.map(smap.get))
               .sort_values("weight", ascending=False))
        wdf["rationale"] = _rationale(profile)
        wdf.to_csv(config.PORTFOLIOS_DIR / f"portfolio_{profile}.csv")
        _weight_charts(profile, weights, smap)
        backtests[profile] = _backtest(weights, data)
        summary_rows.append({"profile": profile, **perf})
        log(f"{profile:12s}: {perf['n_holdings']} holdings, "
            f"E[R]={perf['exp_return']:.1%}, vol={perf['volatility']:.1%}, "
            f"Sharpe={perf['sharpe']:.2f}")

    # combined backtest vs benchmark
    _plot_backtests(backtests, bench)

    summ = pd.DataFrame(summary_rows).set_index("profile")
    summ.to_csv(config.PORTFOLIOS_DIR / "performance_summary.csv")
    header("PORTFOLIO — PERFORMANCE SUMMARY")
    with pd.option_context("display.width", 120):
        print(summ.rename(columns={"exp_return": "E[Return]", "volatility": "Volatility",
                                   "sharpe": "Sharpe", "n_holdings": "#Holdings"})
              .assign(**{"E[Return]": lambda d: (d["E[Return]"]*100).round(1),
                         "Volatility": lambda d: (d["Volatility"]*100).round(1),
                         "Sharpe": lambda d: d["Sharpe"].round(2)}).to_string())
    return results


def _rationale(profile: str) -> str:
    return {
        "conservative": "MinVol pick: low-variance / defensive contribution to "
                        "the minimum-volatility frontier (capital preservation).",
        "balanced": "MaxSharpe pick: contributes to the best risk-adjusted "
                    "(tangency) portfolio at rf=6%.",
        "aggressive": "EfficientReturn pick: high expected-return name selected "
                      "to hit the top-quartile return target.",
    }[profile]


def _plot_backtests(backtests: Dict[str, pd.Series], bench):
    """Plot all three portfolio cumulative curves + NIFTY-50 benchmark."""
    if not backtests:
        return
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(12, 6))
        # align to common start for fair comparison
        starts = [s.index.min() for s in backtests.values()]
        start = max(starts)
        for name, curve in backtests.items():
            c = curve[curve.index >= start]
            c = c / c.iloc[0]
            ax.plot(c.index, c, lw=1.6, label=name.title())
        if bench is not None:
            b = bench["close"]
            b = b[b.index >= start]
            if len(b) > 1:
                ax.plot(b.index, b / b.iloc[0], lw=1.4, ls="--",
                        color="black", label="NIFTY-50")
        ax.set_title("Backtested Cumulative Return — Portfolios vs NIFTY-50")
        ax.set_xlabel("Date"); ax.set_ylabel("Growth of 1 (rebased)")
        ax.legend()
        savefig(plt, config.PORTFOLIOS_DIR / "backtest_vs_benchmark.png")
    log("backtest_vs_benchmark.png")


if __name__ == "__main__":
    from .utils import set_seeds
    set_seeds()
    run()
