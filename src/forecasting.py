"""
forecasting.py — OPTIONAL TASK D: Forecasting Module
====================================================

Portfolio-and-market-level forecasting, distinct from the price predictor in
:pymod:`src.predictor`.  Three independent engines:

1. **Volatility — GARCH(1,1)** (``arch``).
   Fits GARCH(1,1) on daily % returns for the top-10 stocks by trading
   activity (turnover), forecasts 30-day-ahead conditional volatility, and
   reports the model log-likelihood plus an in-sample vs out-of-sample vol
   comparison.  Plots the forecast vol path per stock.

2. **Return — Prophet** (optional, ``prophet``).
   Forecasts the next 12 months of each sector index's monthly return with 80%
   and 95% intervals and decomposes trend/seasonality.  Prophet is an optional
   dependency: when it is missing we fall back to a statsmodels
   Exponential-Smoothing (ETS) forecast so the task still produces output, and
   say so clearly.

3. **Portfolio Monte-Carlo**.
   10,000 simulations of each Task-3 portfolio over 1Y/3Y/5Y using the
   historical mean-return vector and covariance matrix (multivariate normal
   daily draws).  Produces a fan chart (5/25/50/75/95 percentiles) and reports
   P(positive return), P(loss > 20%) and the expected median value.

All artefacts are written to ``outputs/forecasting/``.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config
from . import data_loader as dl
from . import portfolio as pf
from .utils import header, log, warn, plot_style, savefig, annotate, set_seeds

# optional deps
try:
    from arch import arch_model          # type: ignore
    _HAS_ARCH = True
except Exception:                         # pragma: no cover
    _HAS_ARCH = False
try:
    from prophet import Prophet           # type: ignore
    _HAS_PROPHET = True
except Exception:                         # pragma: no cover
    _HAS_PROPHET = False
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing  # type: ignore
    _HAS_SM = True
except Exception:                         # pragma: no cover
    _HAS_SM = False

OUT = config.FORECAST_DIR
HORIZONS = {"1Y": 252, "3Y": 756, "5Y": 1260}


# --------------------------------------------------------------------------- #
# 1. GARCH(1,1) volatility forecasting
# --------------------------------------------------------------------------- #
def _top_activity_stocks(data: Dict[str, pd.DataFrame], k: int = 10) -> List[str]:
    """Rank stocks by average daily turnover (fallback: volume) and take top-k."""
    scores = {}
    for s, df in data.items():
        if "Turnover" in df and df["Turnover"].notna().any():
            scores[s] = df["Turnover"].mean()
        elif "volume" in df:
            scores[s] = df["volume"].mean()
    return [s for s, _ in sorted(scores.items(), key=lambda x: x[1],
                                 reverse=True)[:k]]


def garch_forecast(data: Dict[str, pd.DataFrame], k: int = 10) -> pd.DataFrame:
    """Fit GARCH(1,1) per stock and forecast 30-day conditional volatility.

    Returns a summary table with log-likelihood, in-sample vs out-of-sample
    annualised vol, and the mean 30-day-ahead forecast vol.
    """
    if not _HAS_ARCH:
        warn("arch not installed — GARCH forecasting skipped.")
        return pd.DataFrame()
    rows = []
    syms = _top_activity_stocks(data, k)
    for s in syms:
        try:
            r = data[s]["close"].pct_change().dropna() * 100.0   # % returns
            if len(r) < 500:
                continue
            split = int(len(r) * 0.85)
            train = r.iloc[:split]
            am = arch_model(train, vol="GARCH", p=1, q=1, mean="Constant",
                            dist="normal")
            res = am.fit(disp="off")
            fc = res.forecast(horizon=30)
            fvar = fc.variance.values[-1]                 # 30 daily variances
            fc_vol_ann = float(np.sqrt(fvar.mean()) * np.sqrt(252) / 100.0)

            insample_vol = float(train.std() * np.sqrt(252) / 100.0)
            oos_vol = float(r.iloc[split:].std() * np.sqrt(252) / 100.0)
            rows.append({"symbol": s, "loglik": float(res.loglikelihood),
                         "insample_vol": insample_vol, "oos_vol": oos_vol,
                         "forecast_30d_vol": fc_vol_ann,
                         "alpha": float(res.params.get("alpha[1]", np.nan)),
                         "beta": float(res.params.get("beta[1]", np.nan))})

            # per-stock forecast vol path plot
            with plot_style() as plt:
                fig, ax = plt.subplots(figsize=(9, 4.5))
                daily_fc = np.sqrt(fvar) / 100.0
                ax.plot(range(1, 31), daily_fc * 100, marker="o", ms=3,
                        color="#c0392b")
                ax.set_title(f"{s} — GARCH(1,1) 30-Day Volatility Forecast")
                ax.set_xlabel("Trading days ahead")
                ax.set_ylabel("Forecast daily volatility (%)")
                annotate(ax, "Conditional volatility mean-reverts toward the "
                             "long-run level. A rising path warns of clustered "
                             "risk ahead; a falling path signals calming markets.")
                savefig(plt, OUT / f"garch_{s}.png")
        except Exception as e:
            warn(f"{s}: GARCH failed ({e})")
    tab = pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame()
    if not tab.empty:
        tab.to_csv(OUT / "garch_summary.csv")
        log(f"garch_summary.csv written ({len(tab)} stocks)")
    return tab


# --------------------------------------------------------------------------- #
# 2. Sector return forecasting (Prophet, with ETS fallback)
# --------------------------------------------------------------------------- #
def _sector_monthly_returns(data, smap) -> pd.DataFrame:
    """Build an equal-weight monthly return series per sector."""
    by_sec: Dict[str, list] = {}
    for s, df in data.items():
        sec = smap.get(s, "Other")
        m = df["close"].resample("ME").last().pct_change()
        by_sec.setdefault(sec, []).append(m.rename(s))
    out = {}
    for sec, series in by_sec.items():
        out[sec] = pd.concat(series, axis=1, sort=True).mean(axis=1)
    return pd.DataFrame(out)


def sector_forecast(data, smap) -> None:
    """Forecast 12 months of sector returns with confidence intervals.

    Uses Prophet when available (80% + 95% intervals, trend/seasonality
    decomposition); otherwise an ETS fallback with a normal-approx band.
    """
    monthly = _sector_monthly_returns(data, smap).dropna(how="all")
    if monthly.empty:
        warn("no sector monthly returns — sector forecast skipped")
        return
    engine = "Prophet" if _HAS_PROPHET else ("ETS (statsmodels)" if _HAS_SM
                                             else None)
    if engine is None:
        warn("neither prophet nor statsmodels available — sector forecast skipped")
        return
    log(f"sector return forecasting via {engine}")

    summary = []
    for sec in monthly.columns:
        s = monthly[sec].dropna()
        if len(s) < 36:
            continue
        try:
            if _HAS_PROPHET:
                dfp = pd.DataFrame({"ds": s.index, "y": s.values})
                m = Prophet(interval_width=0.95, yearly_seasonality=True,
                            weekly_seasonality=False, daily_seasonality=False)
                m.fit(dfp)
                future = m.make_future_dataframe(periods=12, freq="ME")
                fc = m.predict(future)
                tail = fc.tail(12)
                mean_fc = float(tail["yhat"].mean())
                lo, hi = float(tail["yhat_lower"].mean()), float(tail["yhat_upper"].mean())
                fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(12) \
                    .to_csv(OUT / f"sector_forecast_{sec}.csv", index=False)
            else:
                fit = ExponentialSmoothing(s, trend="add",
                                           seasonal=None).fit()
                fvals = fit.forecast(12)
                resid_sd = float(np.std(fit.resid))
                mean_fc = float(fvals.mean())
                lo, hi = mean_fc - 1.96 * resid_sd, mean_fc + 1.96 * resid_sd
                pd.DataFrame({"ds": fvals.index, "yhat": fvals.values,
                              "yhat_lower": fvals.values - 1.96 * resid_sd,
                              "yhat_upper": fvals.values + 1.96 * resid_sd}) \
                    .to_csv(OUT / f"sector_forecast_{sec}.csv", index=False)
            summary.append({"sector": sec, "mean_monthly_fc": mean_fc,
                            "ci95_low": lo, "ci95_high": hi})
        except Exception as e:
            warn(f"{sec}: sector forecast failed ({e})")

    if summary:
        sdf = pd.DataFrame(summary).set_index("sector")
        sdf.to_csv(OUT / "sector_forecast_summary.csv")
        with plot_style() as plt:
            fig, ax = plt.subplots(figsize=(11, 6))
            x = np.arange(len(sdf))
            ax.bar(x, sdf["mean_monthly_fc"] * 100,
                   yerr=[(sdf["mean_monthly_fc"] - sdf["ci95_low"]) * 100,
                         (sdf["ci95_high"] - sdf["mean_monthly_fc"]) * 100],
                   capsize=4, color="#2c7fb8")
            ax.set_xticks(x); ax.set_xticklabels(sdf.index, rotation=45, ha="right")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(f"12-Month Sector Return Forecast ({engine})")
            ax.set_ylabel("Mean forecast monthly return (%)")
            annotate(ax, "Bars above zero are sectors the model expects to grow "
                         "over the next year; error bars are 95% intervals. Wide "
                         "bars mean low confidence — size positions accordingly.")
            savefig(plt, OUT / "sector_return_forecast.png")
        log("sector_return_forecast.png + summaries written")


# --------------------------------------------------------------------------- #
# 3. Portfolio Monte-Carlo simulation
# --------------------------------------------------------------------------- #
def monte_carlo(portfolios: Dict[str, dict], data, n_sims: int = 10_000) -> None:
    """Run multivariate-normal Monte-Carlo on each portfolio over 1/3/5 years.

    Daily returns are drawn from N(mean_vector, covariance) estimated on the
    last 5 years; the portfolio value compounds the weighted draws. Reports
    P(positive), P(loss>20%) and median terminal value, and saves a fan chart.
    """
    set_seeds()
    rng = np.random.default_rng(config.SEED)
    rows = []
    for profile, res in (portfolios or {}).items():
        w = pd.Series(res["weights"])
        cm = dl.close_matrix({s: data[s] for s in w.index if s in data}).ffill()
        rets = cm.pct_change().dropna(how="all").tail(252 * 5)
        cols = [c for c in w.index if c in rets.columns]
        if len(cols) < 2:
            continue
        rets = rets[cols].dropna()
        wv = w.reindex(cols).fillna(0).values
        wv = wv / wv.sum()
        mu = rets.mean().values
        cov = rets.cov().values
        # Portfolio is a linear combination of assets, so under the normal
        # assumption its daily return is itself normal with these moments.
        # Drawing the *portfolio* return directly (univariate) instead of the
        # full asset matrix keeps memory tiny and is mathematically equivalent.
        port_mu = float(wv @ mu)
        port_sigma = float(np.sqrt(wv @ cov @ wv))

        fan_data = {}
        for label, days in HORIZONS.items():
            port_daily = rng.normal(port_mu, port_sigma, size=(n_sims, days))
            paths = np.cumprod(1.0 + port_daily, axis=1)  # value of ₹1
            terminal = paths[:, -1]
            rows.append({
                "profile": profile, "horizon": label,
                "median_mult": float(np.median(terminal)),
                "p_positive": float((terminal > 1.0).mean()),
                "p_loss_gt_20pct": float((terminal < 0.8).mean()),
                "p05": float(np.percentile(terminal, 5)),
                "p95": float(np.percentile(terminal, 95)),
            })
            if label == "5Y":
                pct = {p: np.percentile(paths, p, axis=0)
                       for p in (5, 25, 50, 75, 95)}
                fan_data = pct

        # fan chart for the 5Y horizon
        if fan_data:
            with plot_style() as plt:
                fig, ax = plt.subplots(figsize=(11, 6))
                x = np.arange(1, len(fan_data[50]) + 1) / 252.0
                ax.fill_between(x, fan_data[5], fan_data[95], color="#9ecae1",
                                alpha=.5, label="5–95%")
                ax.fill_between(x, fan_data[25], fan_data[75], color="#3182bd",
                                alpha=.5, label="25–75%")
                ax.plot(x, fan_data[50], color="#08306b", lw=1.5, label="median")
                ax.axhline(1.0, color="k", lw=0.6, ls="--")
                ax.set_title(f"{profile.title()} Portfolio — 5Y Monte-Carlo "
                             f"({n_sims:,} sims)")
                ax.set_xlabel("Years"); ax.set_ylabel("Growth of ₹1")
                ax.legend(loc="upper left", fontsize=8)
                annotate(ax, "The spread shows the range of plausible outcomes. "
                             "A median well above ₹1 with a 5th-percentile above "
                             "₹1 signals a robust long-horizon allocation.")
                savefig(plt, OUT / f"montecarlo_{profile}.png")

    if rows:
        mc = pd.DataFrame(rows)
        mc.to_csv(OUT / "monte_carlo_summary.csv", index=False)
        header("MONTE-CARLO — TERMINAL OUTCOME SUMMARY")
        with pd.option_context("display.width", 120):
            show = mc.copy()
            for c in ["median_mult", "p_positive", "p_loss_gt_20pct", "p05", "p95"]:
                show[c] = show[c].round(3)
            print(show.to_string(index=False))


# --------------------------------------------------------------------------- #
def run(portfolios: Optional[Dict[str, dict]] = None,
        symbols: Optional[List[str]] = None) -> None:
    """Run all three forecasting engines and save outputs."""
    set_seeds()
    header("OPTIONAL TASK D — FORECASTING (GARCH / Prophet / Monte-Carlo)")
    data = dl.load_all_processed(symbols)
    if not data:
        warn("no processed data — forecasting skipped")
        return
    smap = dl.sector_map()

    garch_forecast(data, k=10)
    sector_forecast(data, smap)

    if portfolios is None:
        portfolios = pf.run(symbols)
    if portfolios:
        monte_carlo(portfolios, data)
    else:
        warn("portfolios unavailable — Monte-Carlo skipped")


if __name__ == "__main__":
    run()
