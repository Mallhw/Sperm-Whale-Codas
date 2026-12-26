"""Turn dialogue codas into discrete tokens and per-REC sequences.

Token = (rhythm, tempo, ornament), the paper's combinatorial description:
  rhythm    nearest of the authors' 18 rhythm centres (same click count)
  tempo     duration bin 0..4, boundaries = the paper's KDE minima
  ornament  1 if the group rule flags an extra final click

For an ornamented coda the extra click is removed first, so its rhythm and
tempo describe the underlying coda. Click trains outside 3-10 clicks get the
rhythm symbol 'L' (long) or 'S' (short).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F
from .load import ici_cols


def tokenize(dlg: pd.DataFrame) -> pd.DataFrame:
    """Add rhythm, tempo, orn and token columns. Returns a copy sorted by (REC, TsTo)."""
    d = dlg.sort_values(["REC", "TsTo"], kind="stable").reset_index(drop=True).copy()
    d["orn"] = F.detect_ornaments(d, rule="group").astype(int)

    # Remove the ornament click: drop the last ICI and shorten the duration.
    core = d.copy()
    cols = ici_cols(core)
    last = (core["nClicks"] - 2).clip(lower=0).to_numpy()
    ici = core[cols].to_numpy(dtype=float, copy=True)   # copy: pandas 3 hands back a read-only view
    is_orn = core["orn"].to_numpy() == 1
    rows = np.where(is_orn)[0]
    core.loc[is_orn, "Duration"] = core.loc[is_orn, "Duration"] - ici[rows, last[rows]]
    ici[rows, last[rows]] = 0.0
    core[cols] = ici
    core.loc[is_orn, "nClicks"] = core.loc[is_orn, "nClicks"] - 1

    centre = F.nearest_centre(core, F.load_paper_centres())
    d["rhythm"] = np.where(core["nClicks"] > 10, "L", np.where(core["nClicks"] < 3, "S", centre.astype(str)))
    d["tempo"] = F.tempo_bin(core["Duration"])
    d["core_duration"] = core["Duration"]
    d["core_clicks"] = core["nClicks"]
    d["token"] = d["rhythm"] + "|" + d["tempo"].astype(str) + "|" + d["orn"].astype(str)
    return d


def build_sequences(d: pd.DataFrame, token_col: str = "token") -> list[dict]:
    """One dict per REC: tokens in time order plus what is known about speakers.

    For each position t (the coda to predict):
      spk[t]       speaker slot: 0 for the first whale heard in the REC, 1 for the second ... capped at 4
      switch[t]    1 if coda t comes from a different whale than coda t-1
      own_prev[t]  the last token this same whale produced earlier in the REC ('<none>' if first)
    Whale numbers are not global identities, so only these relative facts are used.
    """
    seqs = []
    for rec, g in d.groupby("REC", sort=False):
        tok = g[token_col].tolist()
        whale = g["Whale"].tolist()
        slots, spk, own_prev, last_by = {}, [], [], {}
        for t, w in zip(tok, whale):
            spk.append(min(slots.setdefault(w, len(slots)), 4))
            own_prev.append(last_by.get(w, "<none>"))
            last_by[w] = t
        switch = [0] + [int(whale[i] != whale[i - 1]) for i in range(1, len(whale))]
        seqs.append({"REC": rec, "tag": g["tag"].iloc[0], "tok": tok, "whale": whale, "spk": spk,
                     "switch": switch, "own_prev": own_prev})
    return seqs


def shuffle_order(seqs: list[dict], rng: np.random.Generator) -> list[dict]:
    """Control: permute the codas inside each REC (token and speaker move together).

    Keeps what each REC contains and who said it, destroys the order.
    """
    out = []
    for s in seqs:
        p = rng.permutation(len(s["tok"]))
        out.append(_rebuild(s, [s["tok"][i] for i in p], [s["whale"][i] for i in p]))
    return out


def shuffle_speakers(seqs: list[dict], rng: np.random.Generator) -> list[dict]:
    """Control: keep the token order, permute which whale said which coda inside each REC."""
    out = []
    for s in seqs:
        p = rng.permutation(len(s["tok"]))
        out.append(_rebuild(s, s["tok"], [s["whale"][i] for i in p]))
    return out


def _rebuild(s: dict, tok: list, whale: list) -> dict:
    g = pd.DataFrame({"REC": s["REC"], "tag": s["tag"], "token": tok, "Whale": whale})
    return build_sequences(g)[0]
