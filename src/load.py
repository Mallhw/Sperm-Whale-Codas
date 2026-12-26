"""Load and sanity-check the two public CSVs from Sharma et al. 2024.

The data lives in the git submodule at external/sw-combinatoriality/data/ and
is read from there; nothing is copied into this repo.

Usage as a module:
    from src.load import load_catalogue, load_dialogues
Usage as a script (prints the sanity report):
    python -m src.load
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Resolve paths from this file, not the current directory, so the loaders work
# the same from notebooks/, from the repo root, and from the CLI.
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "external" / "sw-combinatoriality" / "data"
FIGURES = REPO / "figures"
RESULTS = REPO / "results"

CATALOGUE_CSV = DATA / "DominicaCodas.csv"
DIALOGUES_CSV = DATA / "sperm-whale-dialogues.csv"

# Tolerance for "Duration == sum of ICIs". The catalogue is rounded to 1 ms, so
# up to 9 rounded ICIs can drift by a few ms; 5 ms flags only real mismatches.
DUR_TOL = 0.005


def ici_cols(df: pd.DataFrame) -> list[str]:
    """ICI column names in numeric order (ICI1, ICI2, ... not ICI1, ICI10)."""
    cols = [c for c in df.columns if c.startswith("ICI")]
    return sorted(cols, key=lambda c: int(c[3:]))


def _add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add columns every later step needs, computed from the ICIs themselves."""
    ici = df[ici_cols(df)].to_numpy(dtype=float)
    df["n_ici"] = (ici > 0).sum(axis=1)          # how many real gaps
    df["ici_sum"] = ici.sum(axis=1)              # padding is 0, so a plain sum works
    df["dur_err"] = df["Duration"] - df["ici_sum"]
    # True when the zeros are not all at the end (a 0 gap before a real gap).
    last_real = np.where(ici > 0, np.arange(1, ici.shape[1] + 1), 0).max(axis=1)
    df["gap_in_icis"] = last_real != df["n_ici"]
    return df


def load_catalogue() -> pd.DataFrame:
    """DominicaCodas.csv: 8,719 hand-labelled codas, no time order.

    The file starts with a byte-order mark, so it needs encoding='utf-8-sig'
    or the first column comes back as '\\ufeffcodaNUM2018'.
    """
    df = pd.read_csv(CATALOGUE_CSV, encoding="utf-8-sig")
    # 6,797 rows are DD/MM/YYYY and 1,922 rows (2014-2016) are DD-MM-YYYY.
    # Both are day-first, so normalise the separator and parse strictly.
    df["Date"] = pd.to_datetime(df["Date"].str.replace("-", "/"), format="%d/%m/%Y")
    df["Year"] = df["Date"].dt.year
    df["is_noise"] = df["CodaType"].str.contains("NOISE")
    # IDN is the whale ID field; 0 means the caller was not identified.
    df["IDN"] = df["IDN"].astype(str)
    df["known_whale"] = df["IDN"] != "0"
    return _add_derived(df)


def load_dialogues() -> pd.DataFrame:
    """sperm-whale-dialogues.csv: 3,840 codas in time order within recordings.

    REC looks like 'sw061b001_124'. Following the authors' notebooks:
      tag  = first 6 chars ('sw061b')    one tag deployment (one tagged whale, one day)
      file = first 9 chars ('sw061b001') one audio file of that deployment
    TsTo runs continuously across a whole tag deployment. Conversations are
    rebuilt by sorting on (REC, TsTo). `tag` is the safest
    grouping key for train/test splits because every REC from one deployment
    shares the same whales.
    """
    df = pd.read_csv(DIALOGUES_CSV)
    df["tag"] = df["REC"].str[:6]
    df["file"] = df["REC"].str[:9]
    df["row"] = np.arange(len(df))               # original row order, used by the authors' pickles
    df = _add_derived(df)
    df = df.sort_values(["REC", "TsTo"], kind="stable").reset_index(drop=True)
    df["end"] = df["TsTo"] + df["Duration"]
    return df


def _match_key(df: pd.DataFrame) -> pd.Series:
    """Text key of click count + first nine ICIs rounded to 10 microseconds."""
    first9 = [f"ICI{i}" for i in range(1, 10)]
    return df["nClicks"].astype(str) + "|" + df[first9].round(5).astype(str).agg("|".join, axis=1)


def label_dialogues(dlg: pd.DataFrame | None = None, cat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach catalogue labels (CodaType, Unit, IDN, Year) to dialogue codas.

    Why this works: tag names encode the day of year ('sw061b' = day 61), and the
    catalogue's 2014-2016 rows are the same codas with identical ICIs. Matching on
    (day of year, click count, ICIs) labels ~94% of dialogue rows. Unmatched rows
    keep NaN labels; most of them are click trains longer than 10 clicks, which
    the catalogue does not contain.
    """
    dlg = load_dialogues() if dlg is None else dlg.copy()
    cat = load_catalogue() if cat is None else cat
    dlg["doy"] = dlg["tag"].str[2:5].astype(int)
    c = cat[cat["Year"] >= 2014].assign(doy=lambda d: d["Date"].dt.day_of_year, k=_match_key)
    c = c.drop_duplicates(["k", "doy"])[["k", "doy", "codaNUM2018", "CodaType", "Unit", "IDN", "Year"]]
    out = dlg.assign(k=_match_key).merge(c, on=["k", "doy"], how="left").drop(columns="k")
    out["labelled"] = out["CodaType"].notna()
    # A coda the paper would analyse: 3-10 clicks (it excludes >10) and self-consistent timing.
    out["is_coda"] = out["nClicks"].between(3, 10) & (out["dur_err"].abs() <= DUR_TOL)
    # Whale numbers restart in every tag, so a global speaker ID needs the tag too.
    out["speaker"] = out["tag"] + "_" + out["Whale"].astype(str)
    return out


def sanity_report(df: pd.DataFrame, name: str) -> dict:
    """Count every way a row can disagree with itself. Returns a flat dict."""
    ici = df[ici_cols(df)].to_numpy(dtype=float)
    raw = [c for c in df.columns if c in ("REC", "nClicks", "Duration", "Whale", "TsTo", "Date",
                                          "CodaType", "Clan", "Unit", "UnitNum", "IDN")] + ici_cols(df)
    return {
        "table": name,
        "rows": len(df),
        "missing_cells": int(df[raw].isna().sum().sum()),
        "duplicate_rows": int(df.duplicated(subset=raw).sum()),
        "negative_icis": int((ici < 0).sum()),
        "nclicks_minus1_ne_n_ici": int((df["nClicks"] - 1 != df["n_ici"]).sum()),
        "zero_gap_before_real_gap": int(df["gap_in_icis"].sum()),
        f"duration_off_by_over_{int(DUR_TOL * 1000)}ms": int((df["dur_err"].abs() > DUR_TOL).sum()),
        "max_abs_duration_error_s": round(float(df["dur_err"].abs().max()), 4),
        "duration_le_0": int((df["Duration"] <= 0).sum()),
        "duration_over_2s": int((df["Duration"] > 2).sum()),
        "ici_under_10ms": int(((ici > 0) & (ici < 0.01)).sum()),
        "ici_over_1s": int((ici > 1).sum()),
        "nclicks_min": int(df["nClicks"].min()),
        "nclicks_max": int(df["nClicks"].max()),
    }


if __name__ == "__main__":
    cat, dlg = load_catalogue(), load_dialogues()
    rep = pd.DataFrame([sanity_report(cat, "DominicaCodas"), sanity_report(dlg, "dialogues")]).set_index("table").T
    print(rep.to_string())
