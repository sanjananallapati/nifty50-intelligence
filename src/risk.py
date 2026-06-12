"""
risk.py
=======
Risk Assessment Module (Mandatory Task 4).

Computes a full risk metric table for every individual stock AND for the three
constructed portfolios:

  Annualised Volatility, Sharpe, Sortino, Maximum Drawdown,
  Risk-Adjusted Return (ann_return / |max_dd|), Beta (vs NIFTY-50),
  VaR 95% (historical), CVaR 95% (expected shortfall).

Visualisations
--------------
* Risk-vs-Return scatter (x=vol, y=ann.return, size=Sharpe, colour=sector,
  labelled by ticker)
* Drawdown curves over time for all three portfolios on one chart
* Sector heatmap of average Sharpe / Volatility / Max-Drawdown
* VaR bar chart — top-10 riskiest and top-10 safest stocks

Saves ``outputs/risk/risk_report.csv`` and prints the top-10 / bottom-10
ranking by Sharpe ratio.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import config
from . import data_loader as dl
from .utils import (header, log, warn, plot_style, savefig,
                    annualised_return, annualised_vol, sharpe_ratio,
                    sortino_ratio, max_drawdown, drawdown_curve,
                    historical_var, historical_cvar, beta)


# --------------------------------------------------------------------------- #
def stock_risk_table(data: Dict[str, pd.DataFrame],
                     bench_ret: Optional[pd.Series], smap) -> pd.DataFrame:
    """Compute the full per-stock risk metric table."""
    rows = []
    for s, df in data.items():
        r = df["close"].pct_change().dropna()
        if len(r) < 60:
            continue
        annr = annualised_return(r)
        mdd = max_drawdown(r)
        rows.append({
            "symbol": s, "sector": smap.get(s, "Other"),
            "ann_return": annr,
            "ann_vol": annualised_vol(r),
            "sharpe": sharpe_ratio(r),
            "sortino": sortino_ratio(r),
            "max_drawdown": mdd,
            "risk_adj_return": annr / abs(mdd) if mdd and not np.isnan(mdd) else np.nan,
            "beta": beta(r, bench_ret) if bench_ret is not None else np.nan,
            "var_95": historical_var(r, 0.95),
            "cvar_95": historical_cvar(r, 0.95),
        })
    return pd.DataFrame(rows).set_index("symbol")


def portfolio_risk_table(portfolios: Dict[str, dict], data,
                         bench_ret) -> pd.DataFrame:
    """Compute the same risk metrics for the three portfolios' daily returns."""
    rows = []
    curves = {}
    for name, res in (portfolios or {}).items():
        w = pd.Series(res["weights"])
        cm = dl.close_matrix({s: data[s] for s in w.index if s in data}).ffill()
        rets = cm.pct_change().dropna(how="all")
        wv = w.reindex(rets.columns).fillna(0)
        pr = (rets * wv).sum(axis=1).dropna()
        curves[name] = pr
        annr = annualised_return(pr); mdd = max_drawdown(pr)
        rows.append({
            "portfolio": name, "ann_return": annr, "ann_vol": annualised_vol(pr),
            "sharpe": sharpe_ratio(pr), "sortino": sortino_ratio(pr),
            "max_drawdown": mdd,
            "risk_adj_return": annr / abs(mdd) if mdd else np.nan,
            "beta": beta(pr, bench_ret) if bench_ret is not None else np.nan,
            "var_95": historical_var(pr, 0.95), "cvar_95": historical_cvar(pr, 0.95),
        })
    return pd.DataFrame(rows).set_index("portfolio"), curves


# --------------------------------------------------------------------------- #
def _risk_return_scatter(tab: pd.DataFrame):
    with plot_style() as plt:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(11, 7))
        sectors = tab["sector"].astype("category")
        palette = dict(zip(sectors.cat.categories,
                           sns.color_palette("tab20", len(sectors.cat.categories))))
        sizes = (tab["sharpe"].clip(lower=0).fillna(0) * 250 + 40)
        for sec in sectors.cat.categories:
            sub = tab[tab["sector"] == sec]
            ax.scatter(sub["ann_vol"], sub["ann_return"],
                       s=sizes[sub.index], color=palette[sec], alpha=0.7,
                       edgecolor="k", linewidth=0.4, label=sec)
        for s, row in tab.iterrows():
            ax.annotate(s, (row["ann_vol"], row["ann_return"]), fontsize=6,
                        xytext=(2, 2), textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title("Risk vs Return (bubble = Sharpe, colour = sector)")
        ax.set_xlabel("Annualised volatility"); ax.set_ylabel("Annualised return")
        ax.legend(fontsize=6, ncol=2)
        savefig(plt, config.RISK_DIR / "risk_return_scatter.png")
    log("risk_return_scatter.png")


def _portfolio_drawdowns(curves: Dict[str, pd.Series]):
    if not curves:
        return
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(12, 5.5))
        for name, pr in curves.items():
            dd = drawdown_curve(pr)
            ax.plot(dd.index, dd, lw=1.3, label=name.title())
        ax.set_title("Portfolio Drawdown Curves")
        ax.set_xlabel("Date"); ax.set_ylabel("Drawdown")
        ax.legend()
        savefig(plt, config.RISK_DIR / "portfolio_drawdowns.png")
    log("portfolio_drawdowns.png")


def _sector_heatmap(tab: pd.DataFrame):
    agg = tab.groupby("sector")[["sharpe", "ann_vol", "max_drawdown"]].mean()
    with plot_style() as plt:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(7, max(4, 0.45 * len(agg))))
        sns.heatmap(agg.rename(columns={"sharpe": "Sharpe", "ann_vol": "Vol",
                                        "max_drawdown": "MaxDD"}),
                    annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax)
        ax.set_title("Sector-wise Average Risk Metrics")
        savefig(plt, config.RISK_DIR / "sector_risk_heatmap.png")
    log("sector_risk_heatmap.png")


def _var_barchart(tab: pd.DataFrame):
    ranked = tab["var_95"].dropna().sort_values()      # most negative = riskiest
    riskiest, safest = ranked.head(10), ranked.tail(10)
    with plot_style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        (riskiest * 100)[::-1].plot.barh(ax=axes[0], color="crimson")
        axes[0].set_title("10 Riskiest (most negative 95% VaR)")
        axes[0].set_xlabel("Daily VaR 95% (%)")
        (safest * 100)[::-1].plot.barh(ax=axes[1], color="seagreen")
        axes[1].set_title("10 Safest (least negative 95% VaR)")
        axes[1].set_xlabel("Daily VaR 95% (%)")
        savefig(plt, config.RISK_DIR / "var_barchart.png")
    log("var_barchart.png")


# --------------------------------------------------------------------------- #
def run(portfolios: Optional[Dict[str, dict]] = None, symbols=None):
    """Compute all risk metrics, render charts and write the master report."""
    header("MANDATORY TASK 4 — RISK ASSESSMENT")
    data = dl.load_all_processed(symbols)
    if not data:
        warn("no processed data — skipped")
        return None
    smap = dl.sector_map()
    bench_ret = dl.benchmark_returns()

    tab = stock_risk_table(data, bench_ret, smap)
    tab.to_csv(config.RISK_DIR / "risk_report.csv")
    log(f"risk_report.csv written ({len(tab)} stocks)")

    if portfolios:
        ptab, curves = portfolio_risk_table(portfolios, data, bench_ret)
        ptab.to_csv(config.RISK_DIR / "portfolio_risk.csv")
        _portfolio_drawdowns(curves)
        header("PORTFOLIO RISK METRICS")
        with pd.option_context("display.width", 140):
            print(ptab.round(3).to_string())

    _risk_return_scatter(tab)
    _sector_heatmap(tab)
    _var_barchart(tab)

    header("RISK — SHARPE RANKING")
    ranked = tab["sharpe"].dropna().sort_values(ascending=False)
    print("Top 10 by Sharpe:")
    print(ranked.head(10).round(3).to_string())
    print("\nBottom 10 by Sharpe:")
    print(ranked.tail(10).round(3).to_string())
    return tab


if __name__ == "__main__":
    from .utils import set_seeds
    set_seeds()
    run()
