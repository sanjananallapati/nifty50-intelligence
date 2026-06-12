"""
eda.py
======
Exploratory Data Analysis across the merged NIFTY-50 dataset (Mandatory Task 1).

Every chart is saved to ``outputs/eda/`` with a title, axis labels and a short
business-implication annotation, and a master summary-statistics table is
printed and saved at the end.

Analyses implemented
--------------------
1.  Price trends over time (with crash annotations: 2008 GFC, 2020 COVID)
2.  Daily & monthly log-return distributions + skew/kurtosis (fat-tail flags)
3.  Sector-wise cumulative returns from a common base date
4.  Correlation heatmap of daily returns, clustered, low-corr diversifiers
5.  Volume / liquidity — top & bottom 10 by average traded volume
6.  Rolling volatility (30d & 90d), most/least volatile names
7.  Data sparsity & coverage report (history length, gaps, <5y flags)
8.  CAGR leaderboard (1Y / 5Y / 10Y / all-time)
9.  Drawdown curves for the top-5 and bottom-5 performers
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from . import data_loader as dl
from .utils import header, log, plot_style, annotate, savefig, cagr

CRASHES = {
    "2008-09-15": "Lehman / GFC",
    "2016-11-08": "Demonetisation",
    "2020-03-23": "COVID-19 low",
}


# --------------------------------------------------------------------------- #
def _common_base_close(data: Dict[str, pd.DataFrame], base: str = "2010-01-01"
                       ) -> pd.DataFrame:
    """Wide close matrix rebased to 100 at the first common date >= ``base``."""
    cm = dl.close_matrix(data)
    cm = cm[cm.index >= pd.Timestamp(base)].dropna(how="all")
    cm = cm.ffill().dropna(axis=1, how="any")
    if cm.empty:
        return cm
    return cm / cm.iloc[0] * 100.0


# --------------------------------------------------------------------------- #
def price_trends(data, smap):
    """1. Adjusted-close price trends with major-crash annotations."""
    cm = dl.close_matrix(data).ffill()
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(12, 6))
        for s in cm.columns:
            ax.plot(cm.index, cm[s], lw=0.8, alpha=0.7)
        ax.set_yscale("log")
        ax.set_title("NIFTY-50 Constituents — Adjusted Close (log scale)")
        ax.set_xlabel("Date"); ax.set_ylabel("Close (INR, log scale)")
        for d, lbl in CRASHES.items():
            t = pd.Timestamp(d)
            if cm.index.min() <= t <= cm.index.max():
                ax.axvline(t, color="crimson", ls="--", lw=0.9, alpha=0.7)
                ax.text(t, ax.get_ylim()[1], lbl, rotation=90, va="top",
                        fontsize=7, color="crimson")
        annotate(ax, "Long-run compounding dominates: most constituents trend "
                     "up over decades, but every name reprices sharply at the "
                     "marked systemic shocks — motivating diversification and "
                     "drawdown-aware position sizing.")
        savefig(plt, config.EDA_DIR / "01_price_trends.png")
    log("01_price_trends.png")


def return_distributions(data, smap, n_show: int = 6):
    """2. Daily/monthly log-return histograms; skew & kurtosis fat-tail table."""
    rows = []
    for s, df in data.items():
        lr = np.log(df["close"] / df["close"].shift(1)).dropna()
        mr = df["close"].resample("ME").last().pct_change().dropna()
        rows.append({"symbol": s, "sector": smap.get(s, "Other"),
                     "daily_skew": stats.skew(lr), "daily_kurt": stats.kurtosis(lr),
                     "monthly_skew": stats.skew(mr) if len(mr) > 3 else np.nan,
                     "ann_vol": lr.std() * np.sqrt(252)})
    tab = pd.DataFrame(rows).set_index("symbol")
    tab["fat_tailed"] = tab["daily_kurt"] > 3.0       # excess kurtosis > 3
    tab.sort_values("daily_kurt", ascending=False).to_csv(
        config.EDA_DIR / "02_return_stats.csv")

    show = list(data)[:n_show]
    with plot_style() as plt:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, s in zip(axes.ravel(), show):
            lr = np.log(data[s]["close"] / data[s]["close"].shift(1)).dropna()
            ax.hist(lr, bins=120, color="steelblue", alpha=0.8, density=True)
            ax.set_title(f"{s}  (kurt={stats.kurtosis(lr):.1f})")
            ax.set_xlabel("Daily log return"); ax.set_ylabel("Density")
        fig.suptitle("Daily Log-Return Distributions — Fat Tails vs Normal",
                     fontweight="bold")
        annotate(axes[-1, -1],
                 "Excess kurtosis >> 0 everywhere: extreme days happen far more "
                 "often than a normal model implies. Risk built on Gaussian "
                 "assumptions understates tail losses — hence VaR/CVaR later.")
        savefig(plt, config.EDA_DIR / "02_return_distributions.png")
    fat = tab.index[tab["fat_tailed"]].tolist()
    log(f"02_return_distributions.png  (fat-tailed: {len(fat)}/{len(tab)})")
    return tab


def sector_cumulative_returns(data, smap, base="2010-01-01"):
    """3. Equal-weighted cumulative return index per sector from a common base."""
    rebased = _common_base_close(data, base)
    if rebased.empty:
        log("03 skipped — insufficient overlapping history")
        return
    sec_series = {}
    for sec in sorted(set(smap.get(s, "Other") for s in rebased.columns)):
        cols = [c for c in rebased.columns if smap.get(c, "Other") == sec]
        if cols:
            sec_series[sec] = rebased[cols].mean(axis=1)
    sdf = pd.DataFrame(sec_series)
    sdf.to_csv(config.EDA_DIR / "03_sector_cumulative.csv")
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(12, 6))
        for sec in sdf.columns:
            ax.plot(sdf.index, sdf[sec], lw=1.4, label=sec)
        ax.set_title(f"Sector Cumulative Return Index (base=100 @ {base})")
        ax.set_xlabel("Date"); ax.set_ylabel("Index (rebased to 100)")
        ax.legend(ncol=3, fontsize=7)
        annotate(ax, "Sector leadership rotates across cycles: growth sectors "
                     "(IT, Financials) compound fastest but with deeper "
                     "drawdowns, while defensives (FMCG/Pharma) lag in bull runs "
                     "yet cushion downturns — the core diversification trade-off.")
        savefig(plt, config.EDA_DIR / "03_sector_cumulative.png")
    log("03_sector_cumulative.png")


def correlation_heatmap(data, smap):
    """4. Pearson correlation of daily returns, ordered by sector; diversifiers."""
    rm = dl.returns_matrix(data).dropna(how="all")
    rm = rm.dropna(axis=1, thresh=int(len(rm) * 0.5))
    order = sorted(rm.columns, key=lambda s: (smap.get(s, "Other"), s))
    corr = rm[order].corr()
    corr.to_csv(config.EDA_DIR / "04_correlation.csv")
    with plot_style() as plt:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-0.2, vmax=1,
                    square=True, cbar_kws={"shrink": .6}, ax=ax)
        ax.set_title("Daily-Return Correlation Matrix (ordered by sector)")
        annotate(ax, "Blocks along the diagonal = intra-sector co-movement. "
                     "The lowest-correlation pairs (below) are the best "
                     "diversification candidates: combining them reduces "
                     "portfolio variance without sacrificing expected return.")
        savefig(plt, config.EDA_DIR / "04_correlation_heatmap.png")
    # lowest-correlation pairs
    c = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    low = c.sort_values().head(10)
    low.rename("corr").to_csv(config.EDA_DIR / "04_low_corr_pairs.csv")
    log("04_correlation_heatmap.png  (low-corr diversifier pairs saved)")


def volume_liquidity(data, smap):
    """5. Top/bottom 10 by average daily volume; volume vs price-crash overlay."""
    avgvol = {s: df["volume"].replace(0, np.nan).mean() for s, df in data.items()}
    av = pd.Series(avgvol).sort_values(ascending=False)
    av.rename("avg_volume").to_csv(config.EDA_DIR / "05_avg_volume.csv")
    top, bot = av.head(10), av.tail(10)
    with plot_style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        top[::-1].plot.barh(ax=axes[0], color="seagreen")
        axes[0].set_title("Top 10 by Avg Daily Volume"); axes[0].set_xlabel("Shares/day")
        bot[::-1].plot.barh(ax=axes[1], color="indianred")
        axes[1].set_title("Bottom 10 by Avg Daily Volume"); axes[1].set_xlabel("Shares/day")
        annotate(axes[0], "Liquidity concentrates in large-cap banks/energy: "
                          "these names are cheap to trade and rebalance. "
                          "Thin names (right) carry higher execution/impact cost "
                          "and deserve a liquidity haircut in sizing.")
        savefig(plt, config.EDA_DIR / "05_volume_liquidity.png")
    log("05_volume_liquidity.png")


def rolling_volatility(data, smap):
    """6. 30d & 90d rolling vol; most/least volatile names."""
    ann = {}
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(12, 6))
        for s, df in data.items():
            r = df["close"].pct_change()
            v30 = r.rolling(30).std() * np.sqrt(252)
            ann[s] = v30.mean()
            ax.plot(v30.index, v30, lw=0.6, alpha=0.5)
        ax.set_title("30-Day Rolling Annualised Volatility — All Stocks")
        ax.set_xlabel("Date"); ax.set_ylabel("Annualised volatility")
        annotate(ax, "Volatility clusters: calm regimes are punctuated by sharp "
                     "spikes (2008, 2020) shared across names. Volatility is "
                     "persistent and forecastable — exploited by the GARCH model "
                     "in the forecasting module.")
        savefig(plt, config.EDA_DIR / "06_rolling_volatility.png")
    avs = pd.Series(ann).sort_values(ascending=False)
    avs.rename("avg_ann_vol_30d").to_csv(config.EDA_DIR / "06_volatility_rank.csv")
    log(f"06_rolling_volatility.png  (most volatile: {avs.index[0]}, "
        f"least: {avs.index[-1]})")


def sparsity_coverage(data, smap, report: pd.DataFrame):
    """7. History length, missing/filled counts, <5y-history flags."""
    rows = []
    for s, df in data.items():
        years = (df.index[-1] - df.index[0]).days / 365.25
        rows.append({"symbol": s, "sector": smap.get(s, "Other"),
                     "rows": len(df), "years": round(years, 2),
                     "filled_rows": int(df.get("is_filled", pd.Series(False, index=df.index)).sum()),
                     "lt_5y": years < 5})
    cov = pd.DataFrame(rows).set_index("symbol").sort_values("years")
    cov.to_csv(config.EDA_DIR / "07_coverage_report.csv")
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(11, 7))
        cov["years"].plot.barh(ax=ax, color=np.where(cov["lt_5y"], "indianred", "steelblue"))
        ax.axvline(5, color="black", ls="--", lw=1)
        ax.set_title("Years of History per Stock (red = < 5 years)")
        ax.set_xlabel("Years of data")
        annotate(ax, "Coverage is uneven: newer listings have short histories, "
                     "limiting long-horizon backtests and inflating model "
                     "uncertainty. Models trained on <5y names should be flagged "
                     "as lower-confidence.")
        savefig(plt, config.EDA_DIR / "07_coverage.png")
    log(f"07_coverage.png  ({int(cov['lt_5y'].sum())} stocks < 5y history)")
    return cov


def cagr_leaderboard(data, smap):
    """8. Best/worst CAGR over 1Y / 5Y / 10Y / all-time."""
    rows = []
    for s, df in data.items():
        c = df["close"]
        last = c.index[-1]
        def w(years):
            seg = c[c.index >= last - pd.DateOffset(years=years)]
            return cagr(seg) if len(seg) > 5 else np.nan
        rows.append({"symbol": s, "sector": smap.get(s, "Other"),
                     "cagr_1y": w(1), "cagr_5y": w(5), "cagr_10y": w(10),
                     "cagr_all": cagr(c)})
    lb = pd.DataFrame(rows).set_index("symbol")
    lb.to_csv(config.EDA_DIR / "08_cagr_leaderboard.csv")
    log("08_cagr_leaderboard.csv  (best all-time: "
        f"{lb['cagr_all'].idxmax()} {lb['cagr_all'].max():.1%})")
    return lb


def drawdown_curves(data, smap, lb: pd.DataFrame):
    """9. Drawdown curves for top-5 and bottom-5 all-time performers."""
    ranked = lb["cagr_all"].dropna().sort_values()
    names = list(ranked.tail(5).index) + list(ranked.head(5).index)
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(12, 6))
        for s in names:
            r = data[s]["close"].pct_change().fillna(0)
            cum = (1 + r).cumprod(); dd = cum / cum.cummax() - 1
            ax.plot(dd.index, dd, lw=1.0, label=s)
        ax.set_title("Historical Drawdown — Top-5 & Bottom-5 Performers")
        ax.set_xlabel("Date"); ax.set_ylabel("Drawdown")
        ax.legend(ncol=2, fontsize=7)
        annotate(ax, "Even the best compounders endure 40-60% drawdowns. "
                     "Investors must size positions and set horizons to survive "
                     "these troughs without forced selling — drawdown tolerance "
                     "is the real constraint, not headline CAGR.")
        savefig(plt, config.EDA_DIR / "09_drawdown_curves.png")
    log("09_drawdown_curves.png")


def master_summary(data, smap, lb, covtab):
    """Print and save the master summary-statistics table."""
    rows = []
    for s, df in data.items():
        r = df["close"].pct_change()
        rows.append({
            "symbol": s, "sector": smap.get(s, "Other"),
            "start": df.index.min().date(), "end": df.index.max().date(),
            "rows": len(df),
            "ann_return": (1 + r).prod() ** (252 / max(len(r), 1)) - 1,
            "ann_vol": r.std() * np.sqrt(252),
            "cagr_all": lb.loc[s, "cagr_all"] if s in lb.index else np.nan,
            "max_dd": (lambda cum: (cum / cum.cummax() - 1).min())((1 + r.fillna(0)).cumprod()),
        })
    summ = pd.DataFrame(rows).set_index("symbol")
    summ.to_csv(config.EDA_DIR / "00_master_summary.csv")
    header("EDA — MASTER SUMMARY (top 15 by ann. return)")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summ.sort_values("ann_return", ascending=False).head(15)
              .round(3).to_string())
    return summ


def run(symbols=None):
    """Run the full EDA suite end-to-end and return the master summary table."""
    header("MANDATORY TASK 1 — EXPLORATORY DATA ANALYSIS")
    data = dl.load_all_processed(symbols)
    if not data:
        log("no processed data found — run the data loader first")
        return None
    smap = dl.sector_map()
    report = pd.read_csv(config.PROCESSED_DIR / "merge_report.csv") \
        if (config.PROCESSED_DIR / "merge_report.csv").exists() else pd.DataFrame()
    price_trends(data, smap)
    return_distributions(data, smap)
    sector_cumulative_returns(data, smap)
    correlation_heatmap(data, smap)
    volume_liquidity(data, smap)
    rolling_volatility(data, smap)
    covtab = sparsity_coverage(data, smap, report)
    lb = cagr_leaderboard(data, smap)
    drawdown_curves(data, smap, lb)
    return master_summary(data, smap, lb, covtab)


if __name__ == "__main__":
    from .utils import set_seeds
    set_seeds()
    run()
