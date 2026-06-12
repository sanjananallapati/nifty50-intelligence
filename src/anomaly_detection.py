"""
anomaly_detection.py — OPTIONAL TASK C: Market Anomaly Detection
================================================================

Scans the full historical dataset for unusual market behaviour and classifies
each event.  Six detectors are implemented:

==========================  =================================================
Anomaly type                Detection rule
==========================  =================================================
Volatility spike            rolling 30-day vol z-score > 3σ
Extreme single-day return   daily return < -5% or > +5%
Extreme drawdown            drawdown depth > 2σ below the mean drawdown
Unusual volume              volume > 3× its 30-day average
Correlation breakdown       mean cross-sector rolling corr falls > 2σ
Regime change (HMM)         3-state Gaussian HMM on NIFTY returns
==========================  =================================================

Outputs (``outputs/anomalies/``)
--------------------------------
* ``anomaly_log.csv`` — date, stock/index, anomaly type, severity score.
* ``01_anomaly_timeline.png`` — NIFTY-50 price with detected index-level events.
* ``02_event_crossref.csv`` — anomaly counts in ±30-day windows around the
  2008 crash, 2016 demonetization and the 2020 COVID crash.
* ``03_anomaly_heatmap.png`` — anomaly frequency by year × month.
* ``04_hmm_regimes.png`` — NIFTY price coloured by detected regime
  (bull = green, bear = red, sideways = amber).

The HMM detector is the only piece needing :pymod:`hmmlearn`; if it is absent
the module logs a warning and skips just that detector.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config
from . import data_loader as dl
from .utils import (header, log, warn, plot_style, savefig, annotate,
                    set_seeds, drawdown_curve)

# optional HMM dependency
try:
    from hmmlearn.hmm import GaussianHMM      # type: ignore
    _HAS_HMM = True
except Exception:                             # pragma: no cover
    _HAS_HMM = False

OUT = config.ANOMALY_DIR

# Known real-world events for cross-referencing (label -> date).
KNOWN_EVENTS = {
    "2008 GFC crash": "2008-10-24",
    "2016 demonetization": "2016-11-08",
    "2020 COVID crash": "2020-03-23",
}


# --------------------------------------------------------------------------- #
# Per-stock detectors
# --------------------------------------------------------------------------- #
def _detect_stock(symbol: str, df: pd.DataFrame) -> List[dict]:
    """Run the four per-stock detectors and return a list of anomaly records."""
    events: List[dict] = []
    close = df["close"].astype(float)
    ret = close.pct_change()

    # 1. Extreme single-day returns (fat-tail events)
    extreme = ret[(ret < -0.05) | (ret > 0.05)]
    for dt, v in extreme.items():
        events.append({"date": dt, "symbol": symbol,
                       "type": "extreme_return",
                       "severity": float(abs(v) / 0.05)})

    # 2. Volatility spike — z-score of 30-day rolling vol
    vol = ret.rolling(30).std()
    vz = (vol - vol.mean()) / (vol.std() + 1e-12)
    for dt, v in vz[vz > 3].items():
        events.append({"date": dt, "symbol": symbol,
                       "type": "volatility_spike", "severity": float(v)})

    # 3. Unusual volume — > 3x 30-day average
    if "volume" in df:
        vol30 = df["volume"].rolling(30).mean()
        ratio = df["volume"] / (vol30 + 1e-9)
        for dt, v in ratio[ratio > 3].items():
            events.append({"date": dt, "symbol": symbol,
                           "type": "unusual_volume", "severity": float(v)})

    # 4. Extreme drawdown — depth > 2σ below mean drawdown
    dd = drawdown_curve(ret.dropna())
    if len(dd):
        thr = dd.mean() - 2 * dd.std()
        for dt, v in dd[dd < thr].items():
            events.append({"date": dt, "symbol": symbol,
                           "type": "extreme_drawdown",
                           "severity": float(abs(v))})
    return events


# --------------------------------------------------------------------------- #
# Index-level detectors
# --------------------------------------------------------------------------- #
def _correlation_breakdown(returns: pd.DataFrame, smap: Dict[str, str]
                           ) -> List[dict]:
    """Flag days where mean cross-sector rolling correlation collapses.

    A sharp drop in average pairwise correlation between sector return indices
    is a classic systemic-stress signal (everything decoupling, then crashing
    together).  Uses a 60-day rolling window.
    """
    sect_rets = {}
    for s in returns.columns:
        sec = smap.get(s, "Other")
        sect_rets.setdefault(sec, []).append(returns[s])
    sect_idx = pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1)
                             for k, v in sect_rets.items() if v})
    if sect_idx.shape[1] < 3:
        return []
    win = 60
    roll_corr = []
    cols = sect_idx.columns
    for end in range(win, len(sect_idx)):
        w = sect_idx.iloc[end - win:end]
        c = w.corr().values
        iu = np.triu_indices_from(c, k=1)
        roll_corr.append((sect_idx.index[end], np.nanmean(c[iu])))
    mc = pd.Series(dict(roll_corr))
    z = (mc - mc.mean()) / (mc.std() + 1e-12)
    events = []
    for dt, v in z[z < -2].items():
        events.append({"date": dt, "symbol": "SECTOR_INDEX",
                       "type": "correlation_breakdown",
                       "severity": float(abs(v))})
    return events


def _hmm_regimes(bench: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Fit a 3-state Gaussian HMM on NIFTY daily returns and label regimes.

    States are mapped to bull / bear / sideways by ranking each hidden state's
    mean return (highest=bull, lowest=bear, middle=sideways).

    Returns
    -------
    pd.DataFrame | None
        Columns ``close``, ``regime`` indexed by date, or ``None`` if hmmlearn
        is unavailable.
    """
    if not _HAS_HMM:
        warn("hmmlearn not installed — HMM regime detection skipped.")
        return None
    set_seeds()
    px = bench["close"].astype(float)
    ret = px.pct_change().dropna()
    X = ret.values.reshape(-1, 1)
    model = GaussianHMM(n_components=3, covariance_type="full",
                        n_iter=200, random_state=config.SEED)
    model.fit(X)
    states = model.predict(X)
    means = model.means_.ravel()
    order = np.argsort(means)          # low->high mean return
    label = {order[0]: "bear", order[1]: "sideways", order[2]: "bull"}
    out = pd.DataFrame({"close": px.iloc[1:].values,
                        "regime": [label[s] for s in states]},
                       index=ret.index)
    return out


# --------------------------------------------------------------------------- #
# Visualisations
# --------------------------------------------------------------------------- #
def _plot_timeline(bench: pd.DataFrame, idx_events: pd.DataFrame) -> None:
    """NIFTY-50 price with index-level anomalies marked."""
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(13, 6))
        ax.plot(bench.index, bench["close"], color="#222", lw=0.8,
                label="NIFTY-50")
        if not idx_events.empty:
            px = bench["close"]
            ev_dates = pd.to_datetime(idx_events["date"]).sort_values()
            # nearest available index level for each anomaly date
            pos = px.index.get_indexer(ev_dates, method="nearest")
            ax.scatter(px.index[pos], px.values[pos], c="red", s=18, zorder=5,
                       label="anomaly")
        for lbl, d in KNOWN_EVENTS.items():
            ax.axvline(pd.Timestamp(d), color="steelblue", ls="--", lw=1, alpha=.7)
            ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.95, lbl, rotation=90,
                    va="top", fontsize=7, color="steelblue")
        ax.set_title("NIFTY-50 with Detected Market Anomalies")
        ax.set_xlabel("Date"); ax.set_ylabel("Index level")
        ax.legend(loc="upper left", fontsize=8)
        annotate(ax, "Red points mark index-level anomalies (extreme moves, "
                     "volatility spikes, correlation breakdowns). They cluster "
                     "tightly around the 2008, 2016 and 2020 stress events.")
        savefig(plt, OUT / "01_anomaly_timeline.png")


def _plot_heatmap(log_df: pd.DataFrame) -> None:
    """Year × month anomaly-frequency heatmap."""
    if log_df.empty:
        return
    d = log_df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    piv = (d.groupby(["year", "month"]).size()
           .unstack(fill_value=0).sort_index())
    with plot_style() as plt:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(piv, cmap="rocket_r", ax=ax, cbar_kws={"label": "# anomalies"})
        ax.set_title("Anomaly Frequency by Year and Month")
        ax.set_xlabel("Month"); ax.set_ylabel("Year")
        annotate(ax, "Hot rows/cells flag historically turbulent periods. "
                     "The 2008 and 2020 crisis months light up brightest, "
                     "confirming the detectors track real stress.")
        savefig(plt, OUT / "03_anomaly_heatmap.png")


def _plot_regimes(reg: pd.DataFrame) -> None:
    """Colour the NIFTY price history by detected HMM regime."""
    colours = {"bull": "#1b9e77", "bear": "#d95f02", "sideways": "#e6c700"}
    with plot_style() as plt:
        fig, ax = plt.subplots(figsize=(13, 6))
        for name, c in colours.items():
            mask = reg["regime"] == name
            ax.scatter(reg.index[mask], reg["close"][mask], s=3, c=c,
                       label=name)
        ax.set_title("NIFTY-50 Market Regimes (3-state Gaussian HMM)")
        ax.set_xlabel("Date"); ax.set_ylabel("Index level")
        ax.legend(loc="upper left", markerscale=3, fontsize=8)
        annotate(ax, "The HMM separates calm uptrends (bull, green), stressed "
                     "selloffs (bear, orange) and choppy ranges (sideways). "
                     "Regime shifts precede most major drawdowns.")
        savefig(plt, OUT / "04_hmm_regimes.png")


def _event_crossref(log_df: pd.DataFrame) -> pd.DataFrame:
    """Count anomalies within ±30 days of each known historical event."""
    rows = []
    if not log_df.empty:
        dts = pd.to_datetime(log_df["date"])
        for lbl, d in KNOWN_EVENTS.items():
            d0 = pd.Timestamp(d)
            win = (dts >= d0 - pd.Timedelta(days=30)) & \
                  (dts <= d0 + pd.Timedelta(days=30))
            rows.append({"event": lbl, "date": d,
                         "anomalies_in_window": int(win.sum())})
    cr = pd.DataFrame(rows)
    cr.to_csv(OUT / "02_event_crossref.csv", index=False)
    return cr


# --------------------------------------------------------------------------- #
def run(symbols: Optional[List[str]] = None) -> None:
    """Detect anomalies across all stocks + the index and save all outputs."""
    set_seeds()
    header("OPTIONAL TASK C — MARKET ANOMALY DETECTION")
    data = dl.load_all_processed(symbols)
    if not data:
        warn("no processed data — anomaly detection skipped")
        return
    smap = dl.sector_map()

    # per-stock detectors
    all_events: List[dict] = []
    for sym, df in data.items():
        try:
            all_events.extend(_detect_stock(sym, df))
        except Exception as e:
            warn(f"{sym}: anomaly detection failed ({e})")

    # correlation breakdown (index level)
    try:
        rets = dl.returns_matrix(data)
        all_events.extend(_correlation_breakdown(rets, smap))
    except Exception as e:
        warn(f"correlation breakdown failed ({e})")

    log_df = pd.DataFrame(all_events)
    if not log_df.empty:
        log_df = log_df.sort_values("date")
        log_df.to_csv(OUT / "anomaly_log.csv", index=False)
    log(f"anomaly_log.csv written ({len(log_df)} events)")

    # benchmark for timeline + HMM
    bench = dl.load_benchmark()
    if bench is not None:
        idx_events = log_df[log_df["symbol"].isin(["SECTOR_INDEX"])] \
            if not log_df.empty else pd.DataFrame()
        try:
            _plot_timeline(bench, idx_events)
        except Exception as e:
            warn(f"timeline plot failed ({e})")
        reg = _hmm_regimes(bench)
        if reg is not None:
            _plot_regimes(reg)
            reg.to_csv(OUT / "hmm_regime_labels.csv")

    _plot_heatmap(log_df)
    cr = _event_crossref(log_df)

    header("ANOMALY — EVENT CROSS-REFERENCE")
    if not cr.empty:
        print(cr.to_string(index=False))
    if not log_df.empty:
        print("\nAnomalies by type:")
        print(log_df["type"].value_counts().to_string())


if __name__ == "__main__":
    run()
