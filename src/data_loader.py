"""
data_loader.py
==============
Data ingestion, merging and cleaning for the NIFTY-50 platform.

Two source datasets are combined (see README for download instructions):

  * PRIMARY   — rohanrao/nifty50-stock-market-data (2000-2021)
                one ``<SYMBOL>.csv`` per stock + ``stock_metadata.csv``
                + ``NIFTY50_all.csv``.
  * SECONDARY — stoicstatic/india-stock-data-nse-1990-2020
                ``Datasets/SCRIP/<SYMBOL>.csv`` per stock (deeper history)
                + ``Datasets/INDEX/NIFTY 50.csv`` (benchmark from 1990).

Both share an identical 15-column NSE bhav-copy schema, which makes the merge
clean.

MERGING STRATEGY  (documented, deterministic, and emitted to
``data/processed/merge_report.csv``)
-----------------------------------------------------------------------------
1. For each of the 50 symbols, read the primary and (if present) the secondary
   per-stock file and standardise columns to
   ``[open, high, low, close, volume, turnover, vwap]`` indexed by date.
2. Concatenate the two, then **deduplicate by (symbol, date) preferring the
   PRIMARY row** when a date exists in both. The primary set is the officially
   designated dataset; the secondary is used only to *extend depth* — backward
   (pre-2000 history) and very slightly forward (the primary ends 2021-04-30,
   the secondary runs to 2021-07-01).
3. Sort chronologically.
4. **Forward-fill minor gaps (<= 3 calendar days)** only: reindex onto the
   business-day calendar spanning the symbol's range, forward-fill the OHLC/VWAP
   columns with ``limit=3`` (bridges 1-3 day holiday/missing gaps), mark filled
   rows (``is_filled``), set their volume/turnover to 0 (no trading occurred),
   and drop any rows still NaN (gaps > 3 days are left as genuine gaps).

There is **no "Adjusted Close"** column in either source. NSE end-of-day Close
is used as the adjusted close throughout, and this assumption is stated in the
README. ``Series`` is filtered to ``EQ`` (cash equity) rows only.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from .utils import header, log, warn

# Standardised price columns produced for every stock.
STD_PRICE_COLS = ["open", "high", "low", "close", "volume", "turnover", "vwap"]
_FFILL_COLS = ["open", "high", "low", "close", "vwap"]  # not volume/turnover


# --------------------------------------------------------------------------- #
# Symbol <-> on-disk file-stem mapping
# --------------------------------------------------------------------------- #
def symbol_to_stem(symbol: str) -> str:
    """Map a metadata symbol to its on-disk file stem (``M&M`` -> ``MM``)."""
    return symbol.replace("&", "")


# --------------------------------------------------------------------------- #
# Source discovery
# --------------------------------------------------------------------------- #
def discover_sources(raw_dir: Path = config.RAW_DIR) -> dict:
    """Locate the primary and secondary dataset roots beneath ``raw_dir``.

    The function is tolerant of how the user unpacked the archives: it searches
    recursively for the two anchor files (``stock_metadata.csv`` for the primary
    set and a ``Datasets/SCRIP`` folder for the secondary set).

    Returns
    -------
    dict with keys ``primary_dir``, ``metadata``, ``nifty_all``,
    ``secondary_scrip``, ``secondary_index`` (any may be ``None`` if absent).
    """
    raw_dir = Path(raw_dir)
    out: dict = {k: None for k in
                 ("primary_dir", "metadata", "nifty_all",
                  "secondary_scrip", "secondary_index")}

    meta_hits = list(raw_dir.rglob("stock_metadata.csv"))
    if meta_hits:
        out["metadata"] = meta_hits[0]
        out["primary_dir"] = meta_hits[0].parent
        na = list(meta_hits[0].parent.rglob("NIFTY50_all.csv"))
        out["nifty_all"] = na[0] if na else None

    scrip_hits = [p for p in raw_dir.rglob("SCRIP") if p.is_dir()]
    if scrip_hits:
        out["secondary_scrip"] = scrip_hits[0]
        idx = scrip_hits[0].parent / "INDEX"
        out["secondary_index"] = idx if idx.is_dir() else None

    return out


# --------------------------------------------------------------------------- #
# Metadata / universe
# --------------------------------------------------------------------------- #
def _classify_sector(stem: str, industry: str) -> str:
    """Map (file-stem, industry) -> analysis sector, splitting banks out."""
    if stem in config.BANK_SYMBOLS:
        return "Banking"
    return config.INDUSTRY_TO_SECTOR.get(str(industry).strip().upper(), "Other")


def load_metadata(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """Load company metadata indexed by canonical file-stem symbol.

    Returns
    -------
    DataFrame indexed by ``symbol`` (file stem) with columns
    ``[company, industry, sector, symbol_raw, isin]``.
    """
    src = discover_sources(raw_dir)
    if not src["metadata"]:
        raise FileNotFoundError(
            f"stock_metadata.csv not found under {raw_dir}. "
            "Place the primary dataset in data/raw/ (see README)."
        )
    meta = pd.read_csv(src["metadata"])
    meta.columns = [c.strip() for c in meta.columns]
    meta = meta.rename(columns={
        "Company Name": "company", "Industry": "industry",
        "Symbol": "symbol_raw", "ISIN Code": "isin",
    })
    meta["symbol"] = meta["symbol_raw"].map(symbol_to_stem)
    meta["sector"] = [
        _classify_sector(s, i) for s, i in zip(meta["symbol"], meta["industry"])
    ]
    meta = meta.set_index("symbol")[["company", "industry", "sector",
                                     "symbol_raw", "isin"]]
    return meta


def nifty50_symbols(raw_dir: Path = config.RAW_DIR) -> List[str]:
    """Return the list of canonical NIFTY-50 file-stem symbols from metadata."""
    return load_metadata(raw_dir).index.tolist()


def sector_map(raw_dir: Path = config.RAW_DIR) -> Dict[str, str]:
    """Return ``{symbol: sector}`` for the full universe."""
    return load_metadata(raw_dir)["sector"].to_dict()


# --------------------------------------------------------------------------- #
# Per-stock readers
# --------------------------------------------------------------------------- #
def _read_raw_stock(path: Path) -> Optional[pd.DataFrame]:
    """Read one raw NSE bhav-copy CSV and standardise to STD_PRICE_COLS.

    Returns ``None`` for header-only / empty files (e.g. the primary
    INFRATEL.csv which contains only a header row).
    """
    try:
        df = pd.read_csv(path)
    except Exception as e:  # unreadable file -> skip gracefully
        warn(f"could not read {path.name}: {e}")
        return None
    if df.empty:
        return None
    df.columns = [c.strip() for c in df.columns]
    if "Series" in df.columns:
        df = df[df["Series"].astype(str).str.upper() == "EQ"]
    rename = {
        "Date": "date", "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume", "Turnover": "turnover",
        "VWAP": "vwap",
    }
    df = df.rename(columns=rename)
    if "date" not in df.columns or "close" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    for c in STD_PRICE_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[STD_PRICE_COLS]
    df = df[df["close"] > 0]           # drop junk / zero-price rows
    return df if not df.empty else None


def merge_stock(symbol: str, raw_dir: Path = config.RAW_DIR
                ) -> Tuple[Optional[pd.DataFrame], dict]:
    """Merge primary + secondary history for one symbol per the strategy above.

    Parameters
    ----------
    symbol : str
        Canonical file-stem symbol (e.g. ``RELIANCE``, ``MM``).
    raw_dir : Path
        Root containing the unpacked datasets.

    Returns
    -------
    (df, report) where ``df`` is the cleaned merged frame (or ``None``) and
    ``report`` is a dict of merge diagnostics for ``merge_report.csv``.
    """
    src = discover_sources(raw_dir)
    stem = symbol_to_stem(symbol)
    rep = {"symbol": symbol, "rows_primary": 0, "rows_secondary": 0,
           "rows_secondary_added": 0, "rows_filled": 0, "rows_final": 0,
           "start": None, "end": None, "years": 0.0}

    prim = sec = None
    if src["primary_dir"]:
        p = src["primary_dir"] / f"{stem}.csv"
        if p.exists():
            prim = _read_raw_stock(p)
    if src["secondary_scrip"]:
        p = src["secondary_scrip"] / f"{stem}.csv"
        if p.exists():
            sec = _read_raw_stock(p)

    if prim is None and sec is None:
        return None, rep
    rep["rows_primary"] = 0 if prim is None else len(prim)
    rep["rows_secondary"] = 0 if sec is None else len(sec)

    # ---- combine, preferring PRIMARY on duplicate dates ------------------- #
    frames = []
    if prim is not None:
        prim = prim.copy(); prim["_source"] = "primary"; frames.append(prim)
    if sec is not None:
        sec = sec.copy(); sec["_source"] = "secondary"; frames.append(sec)
    # Deterministic dedupe preferring primary: tag secondary rows with a higher
    # sort key so that, for identical dates, the primary row is kept first.
    combined = pd.concat(frames)
    combined["_pref"] = (combined["_source"] == "secondary").astype(int)
    combined = (combined.reset_index()
                        .sort_values(["date", "_pref"])
                        .drop_duplicates("date", keep="first")
                        .set_index("date").sort_index())
    if prim is not None:
        rep["rows_secondary_added"] = int((combined["_source"] == "secondary").sum())
    df = combined.drop(columns=["_source", "_pref"])

    # ---- forward-fill minor gaps (<= 3 days) ------------------------------ #
    full = pd.bdate_range(df.index.min(), df.index.max())
    df = df.reindex(full)
    df["is_filled"] = df["close"].isna()
    df[_FFILL_COLS] = df[_FFILL_COLS].ffill(limit=3)
    df.loc[df["is_filled"], ["volume", "turnover"]] = 0.0
    df = df.dropna(subset=["close"])     # gaps > 3 days remain dropped
    df["is_filled"] = df["is_filled"].fillna(False)
    rep["rows_filled"] = int(df["is_filled"].sum())

    rep["rows_final"] = len(df)
    if len(df):
        rep["start"] = df.index.min().date().isoformat()
        rep["end"] = df.index.max().date().isoformat()
        rep["years"] = round((df.index[-1] - df.index[0]).days / 365.25, 2)
    df.index.name = "date"
    return df, rep


# --------------------------------------------------------------------------- #
# Full build / cache
# --------------------------------------------------------------------------- #
def build_processed_dataset(raw_dir: Path = config.RAW_DIR,
                            symbols: Optional[List[str]] = None,
                            force: bool = False) -> pd.DataFrame:
    """Merge every symbol, cache to ``data/processed/`` and write a merge report.

    Parameters
    ----------
    symbols : list[str] | None
        Restrict the build to these symbols (default: full NIFTY-50 universe).
    force : bool
        Re-merge even if a processed cache already exists.

    Returns
    -------
    The merge-report DataFrame (one row per symbol).
    """
    header("DATA LOADING & MERGING")
    syms = symbols or nifty50_symbols(raw_dir)
    log(f"merging {len(syms)} symbols from {raw_dir}")
    reports = []
    try:
        from tqdm import tqdm
        it = tqdm(syms, desc="merge", unit="stk")
    except Exception:
        it = syms
    for sym in it:
        out_path = config.PROCESSED_DIR / f"{sym}.csv"
        if out_path.exists() and not force:
            df = pd.read_csv(out_path, parse_dates=["date"]).set_index("date")
            rep = {"symbol": sym, "rows_final": len(df),
                   "start": df.index.min().date().isoformat() if len(df) else None,
                   "end": df.index.max().date().isoformat() if len(df) else None,
                   "rows_primary": np.nan, "rows_secondary": np.nan,
                   "rows_secondary_added": np.nan, "rows_filled": int(df.get("is_filled", pd.Series(dtype=bool)).sum()),
                   "years": round((df.index[-1]-df.index[0]).days/365.25, 2) if len(df) else 0.0}
            reports.append(rep)
            continue
        try:
            df, rep = merge_stock(sym, raw_dir)
            if df is None or df.empty:
                warn(f"{sym}: no usable data in either dataset — skipped")
            else:
                df.reset_index().to_csv(out_path, index=False)
            reports.append(rep)
        except Exception as e:                       # never let one stock kill the build
            warn(f"{sym}: merge failed ({e}) — skipped")
            reports.append({"symbol": sym, "error": str(e)})

    report = pd.DataFrame(reports)
    report.to_csv(config.PROCESSED_DIR / "merge_report.csv", index=False)
    ok = report["rows_final"].fillna(0).gt(0).sum() if "rows_final" in report else 0
    log(f"merged {int(ok)}/{len(syms)} symbols  -> {config.PROCESSED_DIR}")
    log("merge report written to data/processed/merge_report.csv")
    return report


def load_processed(symbol: str) -> Optional[pd.DataFrame]:
    """Load a single cached processed stock (or ``None`` if absent)."""
    p = config.PROCESSED_DIR / f"{symbol}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()


def load_all_processed(symbols: Optional[List[str]] = None
                       ) -> Dict[str, pd.DataFrame]:
    """Load all cached processed stocks into ``{symbol: DataFrame}``.

    Loads lazily per-file (one frame at a time) to keep peak memory modest.
    """
    if symbols is None:
        reserved = {"merge_report"}
        symbols = [Path(p).stem for p in
                   glob.glob(str(config.PROCESSED_DIR / "*.csv"))
                   if Path(p).stem not in reserved
                   and not Path(p).stem.startswith("BENCHMARK")]
    out = {}
    for s in symbols:
        df = load_processed(s)
        if df is not None and not df.empty:
            out[s] = df
    return out


def close_matrix(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide adjusted-close matrix (index=date, columns=symbol)."""
    return pd.DataFrame({s: df["close"] for s, df in data.items()}).sort_index()


def returns_matrix(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide daily simple-return matrix aligned across symbols."""
    return close_matrix(data).pct_change()


# --------------------------------------------------------------------------- #
# Benchmark (NIFTY-50 index)
# --------------------------------------------------------------------------- #
def load_benchmark(raw_dir: Path = config.RAW_DIR) -> Optional[pd.DataFrame]:
    """Load the NIFTY-50 index benchmark from the secondary dataset.

    Returns a DataFrame indexed by date with at least a ``close`` column, or
    ``None`` if the index file is unavailable.
    """
    src = discover_sources(raw_dir)
    if not src["secondary_index"]:
        warn("NIFTY 50 index not found in secondary dataset — benchmark disabled")
        return None
    p = src["secondary_index"] / "NIFTY 50.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Date": "date", "Close": "close", "Open": "open",
                            "High": "high", "Low": "low", "Volume": "volume"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df[df["close"] > 0]
    out = config.PROCESSED_DIR / "BENCHMARK_NIFTY50.csv"
    df.reset_index()[["date", "close"]].to_csv(out, index=False)
    return df


def benchmark_returns(raw_dir: Path = config.RAW_DIR) -> Optional[pd.Series]:
    """Daily simple returns of the NIFTY-50 benchmark (or ``None``)."""
    bench = load_benchmark(raw_dir)
    if bench is None:
        return None
    r = bench["close"].pct_change().rename("NIFTY50")
    return r
