"""The paper's four coda features: rhythm, tempo, rubato, ornamentation.

Definitions follow Sharma et al. 2024 and the authors' notebooks in
external/sw-combinatoriality/code/ (2-tempo, 3-rhythm, 4-rubato, 5-ornament).
Where this file departs from them, the docstring says so.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity

from .load import DATA, ici_cols

SEED = 0

# ----------------------------------------------------------------------------
# Paper constants
# ----------------------------------------------------------------------------
# CodaType -> rhythm id, copied from the authors' 3-rhythm.ipynb. 18 rhythms.
# Tempo variants (5R1/5R2/5R3) share a rhythm. NOISE labels have no rhythm (-1).
# '7R' (EC2 only) is absent from their map, so it also gets -1.
PAPER_RHYTHM = {
    "3D": 0, "3R": 1, "4D": 2, "4R1": 3, "4R2": 3, "1+31": 4, "1+32": 4, "1+1+3": 5,
    "5R1": 6, "5R2": 6, "5R3": 6, "2+3": 7, "6R": 8, "6i": 9, "7D1": 10, "7D2": 10,
    "7i": 11, "8D": 12, "8R": 12, "8i": 13, "9R": 14, "9i": 15, "10R": 16, "10i": 17,
}
RHYTHM_NAME = {0: "3D", 1: "3R", 2: "4D", 3: "4R", 4: "1+3", 5: "1+1+3", 6: "5R", 7: "2+3", 8: "6R",
               9: "6i", 10: "7D", 11: "7i", 12: "8D/R", 13: "8i", 14: "9R", 15: "9i", 16: "10R", 17: "10i"}

# Tempo KDE settings and results from the authors' 2-tempo.ipynb.
TEMPO_BW = 0.035
TEMPO_RANGE = (0.1, 1.75)
PAPER_TEMPO_EDGES = np.array([0.45, 0.61, 0.93, 1.08])        # KDE minima = bin boundaries
PAPER_TEMPO_MODES = np.array([0.33, 0.51, 0.80, 1.02, 1.26])  # KDE maxima


# ----------------------------------------------------------------------------
# Rhythm
# ----------------------------------------------------------------------------
def standardized_icis(df: pd.DataFrame) -> list[np.ndarray]:
    """Per coda: ICIs divided by their sum. Removes tempo, keeps rhythm.

    Uses the ICI sum rather than the Duration column so each vector sums to
    exactly 1 even for the few rows where Duration is slightly off.
    """
    ici = df[ici_cols(df)].to_numpy(dtype=float)
    return [row[row > 0] / row[row > 0].sum() if (row > 0).any() else np.array([]) for row in ici]


def click_times(df: pd.DataFrame) -> list[np.ndarray]:
    """Per coda: time of each click measured from the first click (starts at 0)."""
    ici = df[ici_cols(df)].to_numpy(dtype=float)
    return [np.concatenate([[0.0], np.cumsum(row[row > 0])]) for row in ici]


def cluster_rhythms(df: pd.DataFrame, k_by_clicks: dict[int, int] | None = None, method: str = "kmeans",
                    max_k: int = 6, seed: int = SEED) -> pd.Series:
    """Cluster standardized ICIs separately for each click count.

    Codas with different click counts live in spaces of different dimension, so
    they cannot share one clustering. Returns labels like '5c0', '5c1' (click
    count, cluster number).

    method='kmeans' needs k_by_clicks. method='gmm' picks k by BIC up to max_k.
    """
    vecs = pd.Series(standardized_icis(df), index=df.index)
    out = pd.Series(index=df.index, dtype=object)
    for n, idx in df.groupby("nClicks").groups.items():
        X = np.vstack(vecs.loc[idx].to_numpy())
        if method == "kmeans":
            k = min(k_by_clicks.get(int(n), 1), len(X))
            lab = KMeans(k, n_init=10, random_state=seed).fit_predict(X)
        else:
            fits = [GaussianMixture(k, n_init=3, random_state=seed, reg_covar=1e-5).fit(X)
                    for k in range(1, min(max_k, len(X) // 10) + 1)]
            lab = min(fits, key=lambda g: g.bic(X)).predict(X)
        out.loc[idx] = [f"{int(n)}c{c}" for c in lab]
    return out


def load_paper_centres() -> list[np.ndarray]:
    """The authors' 18 rhythm centres (mean_codas.p): normalised click times 0..1.

    A pickle from the authors' repo. It only contains numpy arrays (checked with
    pickletools before first use). Index in this list is NOT the PAPER_RHYTHM id.
    """
    with open(DATA / "mean_codas.p", "rb") as f:
        return [np.asarray(c, dtype=float) for c in pickle.load(f)]


def load_paper_dialogue_labels() -> pd.DataFrame:
    """The authors' per-row labels for the dialogue CSV, in original row order.

    ornaments.p: 1 if the authors flagged the coda as ornamented.
    rhythms.p:   their rhythm cluster id for the coda (17 = everything else).
    Both are plain lists of 3,840 ints.
    """
    with open(DATA / "ornaments.p", "rb") as f:
        orn = pickle.load(f)
    with open(DATA / "rhythms.p", "rb") as f:
        rhy = pickle.load(f)
    return pd.DataFrame({"row": np.arange(len(orn)), "orn_paper": orn, "rhythm_paper": rhy})


def nearest_centre(df: pd.DataFrame, centres: list[np.ndarray]) -> pd.Series:
    """Assign each coda to the closest centre with the same number of clicks (-1 if none)."""
    out = []
    for t in click_times(df):
        if len(t) < 2 or t[-1] <= 0:
            out.append(-1)
            continue
        t = t / t[-1]
        cands = [(float(((t - c) ** 2).mean()), j) for j, c in enumerate(centres) if len(c) == len(t)]
        out.append(min(cands)[1] if cands else -1)
    return pd.Series(out, index=df.index)


# ----------------------------------------------------------------------------
# Tempo
# ----------------------------------------------------------------------------
def tempo_kde(durations, bw: float = TEMPO_BW, lo: float = TEMPO_RANGE[0], hi: float = TEMPO_RANGE[1], step: float = 0.01):
    """Gaussian KDE of coda durations, as in the authors' 2-tempo.ipynb.

    Returns (grid, log_density, modes, minima). Modes are local maxima of the
    density, minima are the valleys between them (the tempo bin edges).
    """
    d = np.asarray(durations, dtype=float)
    d = d[(d > lo) & (d < hi)]
    grid = np.arange(lo, hi + step, step)
    logp = KernelDensity(kernel="gaussian", bandwidth=bw).fit(d.reshape(-1, 1)).score_samples(grid.reshape(-1, 1))
    return grid, logp, grid[argrelextrema(logp, np.greater)[0]], grid[argrelextrema(logp, np.less)[0]]


def tempo_bin(durations, edges=PAPER_TEMPO_EDGES) -> np.ndarray:
    """Tempo type 0..len(edges) from duration, using KDE minima as boundaries."""
    return np.digitize(np.asarray(durations, dtype=float), edges)


# ----------------------------------------------------------------------------
# Ornamentation
# ----------------------------------------------------------------------------
def detect_ornaments(df: pd.DataFrame, window: float = 10.0, rule: str = "group", same_whale: bool = True,
                     group: str = "tag", min_clicks: int = 4) -> pd.Series:
    """Flag codas that carry one extra click compared with their neighbours.

    Two rules, both using codas in the same `group` within `window` seconds
    (from the same whale when same_whale=True):

    rule='nearest'  literal reading of the paper's Results text: the coda has
                    exactly one more click than the nearest preceding OR the
                    nearest following coda.
    rule='group'    the paper's Table 1 wording ("extra click appended to the end
                    of a coda in a group of shorter codas"): the coda has exactly
                    one more click than the LONGEST neighbour in the window, so
                    every neighbour is shorter. Needs at least one neighbour.

    'group' agrees far better with the authors' own flags (ornaments.p), so it
    is the default. See notebooks/02_reproduce.ipynb for the comparison.
    """
    flag = pd.Series(False, index=df.index)
    keys = [group, "Whale"] if same_whale else [group]
    for _, g in df.sort_values("TsTo").groupby(keys, sort=False):
        t, n = g["TsTo"].to_numpy(), g["nClicks"].to_numpy()
        if rule == "nearest":
            prev_ok = np.r_[False, (t[1:] - t[:-1] <= window) & (n[1:] == n[:-1] + 1)]
            next_ok = np.r_[(t[1:] - t[:-1] <= window) & (n[:-1] == n[1:] + 1), False]
            ok = prev_ok | next_ok
        else:
            ok = np.zeros(len(t), dtype=bool)
            lo = np.searchsorted(t, t - window, side="left")    # first neighbour inside the window
            hi = np.searchsorted(t, t + window, side="right")   # one past the last
            for i in range(len(t)):
                nb = np.r_[n[lo[i]:i], n[i + 1:hi[i]]]
                ok[i] = len(nb) > 0 and nb.max() == n[i] - 1
        flag.loc[g.index] = ok & (n >= min_clicks)
    return flag


def call_sequences(df: pd.DataFrame, max_gap: float = 8.0, group: str = "tag") -> pd.DataFrame:
    """Split each whale's codas into call sequences (paper: gaps of at most 8 s).

    Adds: seq (id), seq_len, seq_pos (0 = first coda, 1 = last, by time; NaN for
    single-coda sequences).
    """
    d = df.sort_values([group, "Whale", "TsTo"]).copy()
    new = (d[group] != d[group].shift()) | (d["Whale"] != d["Whale"].shift()) | (d["TsTo"].diff() >= max_gap)
    d["seq"] = new.cumsum()
    grp = d.groupby("seq")["TsTo"]
    span = grp.transform("max") - grp.transform("min")
    d["seq_len"] = grp.transform("size")
    d["seq_pos"] = np.where(span > 0, (d["TsTo"] - grp.transform("min")) / span.replace(0, np.nan), np.nan)
    return d.loc[df.index]


# ----------------------------------------------------------------------------
# Rubato
# ----------------------------------------------------------------------------
def consecutive_pairs(df: pd.DataFrame, type_col: str, max_gap: float = 8.0, group: str = "REC") -> pd.DataFrame:
    """Pairs of back-to-back codas by the same whale, same type, within max_gap seconds.

    Returns one row per pair with positional indices (a, b) into df, durations
    and the grouping keys needed to build null pools.
    """
    d = df.reset_index(drop=True).reset_index(names="pos").sort_values([group, "Whale", "TsTo"])
    nxt = d.groupby([group, "Whale"]).shift(-1)
    ok = nxt["pos"].notna() & (nxt[type_col] == d[type_col]) & ((nxt["TsTo"] - d["TsTo"]) <= max_gap)
    return pd.DataFrame({
        "a": d.loc[ok, "pos"].to_numpy(), "b": nxt.loc[ok, "pos"].astype(int).to_numpy(),
        "dur_a": d.loc[ok, "Duration"].to_numpy(), "dur_b": nxt.loc[ok, "Duration"].to_numpy(),
        "type": d.loc[ok, type_col].to_numpy(), group: d.loc[ok, group].to_numpy(),
        "Whale": d.loc[ok, "Whale"].to_numpy(), "gap": (nxt.loc[ok, "TsTo"] - d.loc[ok, "TsTo"]).to_numpy(),
    })


def random_partner_null(df: pd.DataFrame, pairs: pd.DataFrame, pool_keys: list[str], n_perm: int = 10_000,
                        seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Null distribution of mean |duration difference| with random partners.

    For each observed pair (a, b), coda b is replaced by a coda drawn at random
    from a's pool: all codas that share a's values in `pool_keys`, excluding a
    itself. Pairs whose pool has no other coda are dropped.

    Returns (null_means [n_perm], kept [bool mask over pairs]).
    """
    rng = np.random.default_rng(seed)
    d = df.reset_index(drop=True)
    dur = d["Duration"].to_numpy()
    pools = {k: v.to_numpy() for k, v in d.groupby(pool_keys).groups.items()}
    key_of = list(zip(*[d[k].to_numpy() for k in pool_keys])) if len(pool_keys) > 1 else d[pool_keys[0]].to_numpy()
    total, kept = np.zeros(n_perm), np.zeros(len(pairs), dtype=bool)
    for i, a in enumerate(pairs["a"].to_numpy()):
        pool = pools[key_of[a]]
        pool = pool[pool != a]
        if len(pool) == 0:
            continue
        kept[i] = True
        total += np.abs(dur[a] - dur[rng.choice(pool, size=n_perm)])
    return total / max(kept.sum(), 1), kept


def perm_p(observed: float, null: np.ndarray, tail: str = "less") -> float:
    """One-sided permutation p-value with the +1 correction (never exactly 0)."""
    hits = (null <= observed).sum() if tail == "less" else (null >= observed).sum()
    return float((hits + 1) / (len(null) + 1))


# ----------------------------------------------------------------------------
# The authors' exact rubato procedure (4-rubato.ipynb), for reproduction only
# ----------------------------------------------------------------------------
def authors_adjacent_pairs(df_rows: pd.DataFrame, max_gap: float = 6.0, lookahead: int = 4) -> np.ndarray:
    """Adjacent same-whale pairs exactly as the authors build them.

    df_rows must be in the CSV's original row order. For each row, look at the
    next `lookahead` rows and take the first one from the same tag and whale
    that starts within max_gap seconds and differs by fewer than 3 clicks.
    Returns an array of (i, k) row positions.
    """
    t, w = df_rows["TsTo"].to_numpy(), df_rows["Whale"].to_numpy()
    tag, n = df_rows["tag"].to_numpy(), df_rows["nClicks"].to_numpy()
    N, out = len(df_rows), []
    for i in range(N):
        for k in range(i + 1, min(i + lookahead + 1, N - 1)):   # their loop never reaches the last row
            if tag[k] == tag[i] and w[k] == w[i] and t[k] - t[i] < max_gap and abs(int(n[i]) - int(n[k])) < 3:
                out.append((i, k))
                break
    return np.array(out)


def same_whale_triples(df_rows: pd.DataFrame, max_span: float = 15.0) -> np.ndarray:
    """Triples (a, b, c) of one whale's successive codas spanning under max_span seconds."""
    t, w, tag = df_rows["TsTo"].to_numpy(), df_rows["Whale"].to_numpy(), df_rows["tag"].to_numpy()
    N = len(df_rows)

    def nxt(i):
        k = i + 1
        while k < N and tag[k] == tag[i]:
            if w[k] == w[i]:
                return k
            k += 1
        return -1

    out = []
    for a in range(N):
        b = nxt(a)
        c = nxt(b) if b != -1 else -1
        if c != -1 and t[c] - t[a] < max_span:
            out.append((a, b, c))
    return np.array(out)
