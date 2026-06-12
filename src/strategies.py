"""
strategies.py — OPTIONAL TASK B: Personalized Investment Strategies
===================================================================

A recommendation engine that turns an investor profile into a concrete,
quantitatively-justified plan.  The public entry point is::

    generate_strategy(risk_tolerance, horizon, sectors, monthly_amount)

which prints a formatted report and returns it as a dict.

How the pieces fit together
---------------------------
* **Recommended portfolio** — ``risk_tolerance`` maps to one of the three
  Task-3 portfolios (low→conservative, medium→balanced, high→aggressive).
  Weights come straight from :pymod:`src.portfolio`.
* **Top-5 picks** — holdings of the chosen portfolio, optionally filtered to
  the investor's preferred sectors, ranked by a blend of optimiser weight and
  Sharpe ratio (from :pymod:`src.risk`).  Each pick gets a plain-English
  rationale from :pymod:`src.explainability`.
* **SIP simulation** — projects the value of investing ``monthly_amount`` every
  month over the horizon using the portfolio's historical CAGR, with a
  confidence band derived from its annualised volatility (±1σ on the annual
  growth path).  This is a *historical-analogue* projection, not a guarantee —
  stated clearly in the report.
* **Risk warnings** — flags any recommended holding whose VaR(95%) breaches a
  threshold, whose Beta exceeds 1.5, or whose historical max drawdown is worse
  than 40%.
* **Rebalancing rule** — recommends quarterly review and a trade trigger when a
  holding drifts more than 5 percentage points from its target weight.

The module degrades gracefully: if portfolio optimisation is unavailable it
says so and returns ``None`` rather than crashing the pipeline.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import config
from . import data_loader as dl
from . import portfolio as pf
from . import risk as rk
from . import explainability as expl
from .utils import header, log, warn, set_seeds

OUT = config.STRATEGIES_DIR

# Investor risk tolerance → Task-3 portfolio profile.
_RISK_TO_PROFILE = {"low": "conservative",
                    "medium": "balanced",
                    "high": "aggressive"}

# Horizon label → number of years for the SIP projection.
_HORIZON_YEARS = {"short": 1, "medium": 4, "long": 10}

# Risk-flag thresholds (documented in the brief).
_VAR_THRESHOLD = -0.05        # worse than -5% daily VaR(95%)
_BETA_THRESHOLD = 1.5
_MDD_THRESHOLD = -0.40        # worse than -40% historical drawdown
_DRIFT_TRIGGER = 0.05         # 5pp weight drift => rebalance


def _sip_projection(monthly: float, years: int, cagr: float,
                    ann_vol: float) -> pd.DataFrame:
    """Project a monthly SIP forward with a ±1σ confidence band.

    Each month contributes ``monthly`` which then compounds at the monthly
    equivalent of ``cagr``.  The optimistic / pessimistic paths apply
    ``cagr ± ann_vol`` so the band widens with the portfolio's own volatility.

    Returns
    -------
    pd.DataFrame
        Indexed by month, columns ``invested``, ``expected``, ``low``, ``high``.
    """
    months = years * 12
    rows = []
    paths = {"expected": cagr,
             "low": cagr - ann_vol,
             "high": cagr + ann_vol}
    balances = {k: 0.0 for k in paths}
    for m in range(1, months + 1):
        rec = {"month": m, "invested": monthly * m}
        for name, g in paths.items():
            mr = (1.0 + max(g, -0.99)) ** (1 / 12) - 1.0
            balances[name] = (balances[name] + monthly) * (1.0 + mr)
            rec[name] = balances[name]
        rows.append(rec)
    return pd.DataFrame(rows).set_index("month")


def _risk_warnings(picks: Sequence[str], risk_tab: pd.DataFrame) -> List[str]:
    """Return human-readable risk flags for the recommended holdings."""
    out = []
    for s in picks:
        if s not in risk_tab.index:
            continue
        row = risk_tab.loc[s]
        if row["var_95"] < _VAR_THRESHOLD:
            out.append(f"{s}: daily VaR(95%) is {row['var_95']:.1%} "
                       f"(worse than {_VAR_THRESHOLD:.0%}) — large single-day loss risk.")
        if not np.isnan(row["beta"]) and row["beta"] > _BETA_THRESHOLD:
            out.append(f"{s}: Beta {row['beta']:.2f} (> {_BETA_THRESHOLD}) — "
                       f"amplifies market moves.")
        if row["max_drawdown"] < _MDD_THRESHOLD:
            out.append(f"{s}: historical max drawdown {row['max_drawdown']:.0%} "
                       f"(worse than {_MDD_THRESHOLD:.0%}) — has fallen hard before.")
    if not out:
        out.append("No recommended holding breaches the VaR / Beta / drawdown "
                   "thresholds — risk profile looks contained.")
    return out


def generate_strategy(risk_tolerance: str,
                      horizon: str,
                      sectors: Optional[List[str]] = None,
                      monthly_amount: float = 10_000.0,
                      portfolios: Optional[Dict[str, dict]] = None,
                      risk_tab: Optional[pd.DataFrame] = None,
                      save_tag: Optional[str] = None) -> Optional[dict]:
    """Produce a tailored investment strategy report for one investor profile.

    Parameters
    ----------
    risk_tolerance : {'low','medium','high'}
        Maps to conservative / balanced / aggressive portfolios.
    horizon : {'short','medium','long'}
        1Y / ~4Y / 10Y SIP projection horizon.
    sectors : list[str] | None
        Preferred sectors to bias the Top-5 picks toward (``None`` / ['any']
        means no filter).
    monthly_amount : float
        Monthly SIP contribution (₹) for the projection.
    portfolios, risk_tab : optional
        Pre-computed Task-3 / Task-4 outputs (passed by :func:`run` to avoid
        recomputation). Built on demand when omitted.
    save_tag : str | None
        If given, persona outputs are written to ``outputs/strategies/``.

    Returns
    -------
    dict | None
        Structured strategy (also printed). ``None`` if optimisation failed.
    """
    set_seeds()
    rt = risk_tolerance.lower().strip()
    hz = horizon.lower().strip()
    profile = _RISK_TO_PROFILE.get(rt, "balanced")
    years = _HORIZON_YEARS.get(hz, 4)
    sectors = None if not sectors or "any" in [s.lower() for s in sectors] else sectors

    if portfolios is None:
        portfolios = pf.run()
    if not portfolios or profile not in portfolios:
        warn(f"portfolio '{profile}' unavailable — strategy skipped")
        return None
    if risk_tab is None:
        data = dl.load_all_processed()
        risk_tab = rk.stock_risk_table(data, dl.benchmark_returns(), dl.sector_map())

    weights = pd.Series(portfolios[profile]["weights"]).sort_values(ascending=False)
    perf = portfolios[profile]["performance"]

    # ---- Top-5 picks: blend optimiser weight with Sharpe, sector-filtered --- #
    smap = dl.sector_map()
    cand = weights.to_frame("weight")
    cand["sector"] = cand.index.map(lambda s: smap.get(s, "Other"))
    cand["sharpe"] = cand.index.map(lambda s: risk_tab["sharpe"].get(s, np.nan))
    if sectors:
        keep = cand[cand["sector"].isin(sectors)]
        cand = keep if len(keep) >= 3 else cand   # fall back if filter too strict
    # normalised blend score: 60% weight rank, 40% Sharpe rank
    cand["score"] = (0.6 * cand["weight"].rank(pct=True)
                     + 0.4 * cand["sharpe"].rank(pct=True))
    picks = list(cand.sort_values("score", ascending=False).head(5).index)

    # ---- SIP simulation ----------------------------------------------------- #
    cagr = float(perf["exp_return"])
    ann_vol = float(perf["volatility"])
    sip = _sip_projection(monthly_amount, years, cagr, ann_vol)
    final = sip.iloc[-1]

    # ---- assemble + print --------------------------------------------------- #
    header(f"STRATEGY — {rt.upper()} RISK / {hz.upper()} HORIZON")
    print(f"  Recommended portfolio : {profile.title()}")
    print(f"  Expected annual return: {cagr:.1%}   "
          f"Volatility: {ann_vol:.1%}   Sharpe: {perf['sharpe']:.2f}")
    print(f"  Holdings              : {perf['n_holdings']}")
    print(f"\n  Top-5 picks (rationale):")
    rationales = {}
    for s in picks:
        sentence = expl.explain_recommendation(s)
        rationales[s] = sentence
        print(f"    • {s} ({smap.get(s,'Other')}, "
              f"w={weights.get(s,0):.1%}): {sentence}")

    print(f"\n  SIP simulation — ₹{monthly_amount:,.0f}/month for {years}Y:")
    print(f"    Total invested      : ₹{final['invested']:,.0f}")
    print(f"    Expected value      : ₹{final['expected']:,.0f} "
          f"(×{final['expected']/final['invested']:.2f})")
    print(f"    Confidence band     : ₹{final['low']:,.0f}  —  ₹{final['high']:,.0f}")

    warnings_list = _risk_warnings(picks, risk_tab)
    print("\n  Risk warnings:")
    for w in warnings_list:
        print(f"    ! {w}")

    print(f"\n  Rebalancing rule: review quarterly; trade any holding that "
          f"drifts > {_DRIFT_TRIGGER:.0%} from its target weight back to target.")
    print("\n  NOTE: SIP figures are historical-analogue projections, not "
          "guarantees. Past performance does not predict future returns.")

    strategy = {
        "risk_tolerance": rt, "horizon": hz, "profile": profile,
        "years": years, "monthly_amount": monthly_amount,
        "expected_return": cagr, "volatility": ann_vol,
        "picks": picks, "rationales": rationales,
        "sip_final": final.to_dict(), "warnings": warnings_list,
    }

    if save_tag:
        sip.to_csv(OUT / f"sip_{save_tag}.csv")
        rep = [f"Strategy: {rt} risk / {hz} horizon -> {profile} portfolio",
               f"Expected return {cagr:.1%}, volatility {ann_vol:.1%}, "
               f"Sharpe {perf['sharpe']:.2f}",
               "",
               "Top-5 picks:"]
        rep += [f"  - {s} ({smap.get(s,'Other')}, w={weights.get(s,0):.1%}): "
                f"{rationales[s]}" for s in picks]
        rep += ["",
                f"SIP Rs{monthly_amount:,.0f}/mo x {years}Y: invested "
                f"Rs{final['invested']:,.0f} -> expected Rs{final['expected']:,.0f} "
                f"(band Rs{final['low']:,.0f}–Rs{final['high']:,.0f})",
                "",
                "Risk warnings:"]
        rep += [f"  ! {w}" for w in warnings_list]
        rep += ["",
                f"Rebalance quarterly; trigger at >{_DRIFT_TRIGGER:.0%} drift.",
                "NOTE: historical-analogue projection, not a guarantee."]
        (OUT / f"strategy_{save_tag}.txt").write_text("\n".join(rep))
        log(f"strategy_{save_tag}.txt + sip_{save_tag}.csv written")

    return strategy


# --------------------------------------------------------------------------- #
def run(portfolios: Optional[Dict[str, dict]] = None,
        risk_tab: Optional[pd.DataFrame] = None) -> None:
    """Generate three illustrative investor personas and save them."""
    header("OPTIONAL TASK B — PERSONALIZED INVESTMENT STRATEGIES")
    if portfolios is None:
        portfolios = pf.run()
    if not portfolios:
        warn("no portfolios available — strategies skipped")
        return
    if risk_tab is None:
        data = dl.load_all_processed()
        risk_tab = rk.stock_risk_table(data, dl.benchmark_returns(), dl.sector_map())

    personas = [
        dict(risk_tolerance="low", horizon="long", sectors=["FMCG", "Pharma"],
             monthly_amount=15_000, save_tag="retiree_conservative"),
        dict(risk_tolerance="medium", horizon="medium", sectors=None,
             monthly_amount=25_000, save_tag="professional_balanced"),
        dict(risk_tolerance="high", horizon="long", sectors=["IT", "Banking", "Auto"],
             monthly_amount=20_000, save_tag="young_aggressive"),
    ]
    for p in personas:
        generate_strategy(portfolios=portfolios, risk_tab=risk_tab, **p)


if __name__ == "__main__":
    run()
