"""Step 3 experiments: next-coda prediction, who's talking, turn-taking.

Rule for every train/test split in this file: codas are never split
individually. Splits are grouped by tag deployment (dialogues) or recording day
(catalogue), because codas from one recording are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

from threadpoolctl import threadpool_limits

from . import features as F
from . import nextcoda as N
from .load import ici_cols

SEED = 0

COUNT_MODELS = {
    "unigram (= most frequent)": [],
    "bigram": [["prev1"]],
    "trigram": [["prev1"], ["prev1", "prev2"]],
    "bigram + speaker": [["prev1"], ["prev1", "switch"], ["prev1", "switch", "own_prev"]],
    "trigram + speaker": [["prev1"], ["prev1", "switch"], ["prev1", "switch", "own_prev"],
                          ["prev1", "switch", "own_prev", "prev2"]],
}
USES_SPEAKER = {"bigram + speaker", "trigram + speaker", "copy own previous", "GRU + speaker"}


# ----------------------------------------------------------------------------
# (a) Next-coda prediction
# ----------------------------------------------------------------------------
def run_next_coda(seqs: list[dict], group_key: str = "tag", n_splits: int = 5, gru_seeds: tuple = (),
                  seed: int = SEED) -> pd.DataFrame:
    """Cross-validate every model. Returns one row per (model, test position).

    Columns: model, fold, group (the test position's tag), correct, logp
    (NaN for the copy baselines, which give no probabilities).
    For the GRUs, correct and logp are averaged over gru_seeds.
    """
    groups = np.array([s[group_key] for s in seqs])
    tags = np.array([s["tag"] for s in seqs])
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits).split(seqs, groups=groups)):
        train, test = [seqs[i] for i in tr], [seqs[i] for i in te]
        pos_tag = np.concatenate([[s["tag"]] * (len(s["tok"]) - 1) for s in test])

        def add(name, correct, logp=None):
            rows.append(pd.DataFrame({"model": name, "fold": fold, "group": pos_tag, "correct": correct,
                                      "logp": np.nan if logp is None else logp}))

        for name, chain in COUNT_MODELS.items():
            add(name, *N.BackoffLM(chain).fit(train).score(test))
        add("copy previous coda", N.copy_baseline(test, "prev1"))
        add("copy own previous", N.copy_baseline(test, "own_prev"))

        if gru_seeds:
            # Early stopping needs a validation set. It is carved out of the TRAINING
            # groups only, again by group, so the test fold never influences training.
            a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(train, groups=groups[tr]))
            fit, val = [train[i] for i in a], [train[i] for i in b]
            for use_spk, name in [(False, "GRU"), (True, "GRU + speaker")]:
                runs = [N.score_gru(*N.fit_gru(fit, val, use_spk, seed=s), test) for s in gru_seeds]
                add(name, np.mean([r[0] for r in runs], axis=0), np.mean([r[1] for r in runs], axis=0))
    return pd.concat(rows, ignore_index=True)


def summarize_next_coda(res: pd.DataFrame) -> pd.DataFrame:
    """Pooled accuracy and perplexity per model, with the spread across folds."""
    g = res.groupby("model", sort=False)
    per_fold = res.groupby(["model", "fold"], sort=False).agg(acc=("correct", "mean"), nll=("logp", lambda x: -x.mean()))
    out = pd.DataFrame({
        "accuracy": g["correct"].mean(),
        "accuracy_fold_sd": per_fold["acc"].groupby("model", sort=False).std(),
        "perplexity": np.exp(-g["logp"].mean()),
        "perplexity_fold_sd": np.exp(per_fold["nll"]).groupby("model", sort=False).std(),
        "n_positions": g.size(),
    })
    return out


def paired_group_bootstrap(res: pd.DataFrame, model_a: str, model_b: str, n_boot: int = 5000, seed: int = SEED) -> dict:
    """Is model_a better than model_b? Resample whole tags (not codas) with replacement.

    Returns the difference a - b in accuracy and in mean log probability with 95%
    intervals. Resampling tags respects the fact that codas in a tag are dependent.
    """
    a = res[res.model == model_a].reset_index(drop=True)
    b = res[res.model == model_b].reset_index(drop=True)
    d = pd.DataFrame({"group": a["group"], "acc": a["correct"] - b["correct"], "logp": a["logp"] - b["logp"]})
    per = d.groupby("group").agg(n=("acc", "size"), acc=("acc", "sum"), logp=("logp", "sum"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    n = per["n"].to_numpy()[idx].sum(1)
    acc = per["acc"].to_numpy()[idx].sum(1) / n
    lp = per["logp"].to_numpy()[idx].sum(1) / n
    return {"a": model_a, "b": model_b, "d_accuracy": d["acc"].mean(), "d_accuracy_lo": np.percentile(acc, 2.5),
            "d_accuracy_hi": np.percentile(acc, 97.5), "d_logp": d["logp"].mean(),
            "d_logp_lo": np.nanpercentile(lp, 2.5), "d_logp_hi": np.nanpercentile(lp, 97.5)}


# ----------------------------------------------------------------------------
# (b) Who's talking
# ----------------------------------------------------------------------------
def coda_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-coda features: click count, duration (tempo) and standardized ICIs (rhythm), NaN-padded."""
    ici = df[ici_cols(df)[:9]].to_numpy(dtype=float)
    std = np.where(ici > 0, ici / ici.sum(axis=1, keepdims=True).clip(min=1e-9), np.nan)
    X = pd.DataFrame(std, columns=[f"r{i}" for i in range(1, 10)], index=df.index)
    X.insert(0, "duration", df["Duration"].to_numpy())
    X.insert(0, "nClicks", df["nClicks"].to_numpy())
    return X


def _clf(seed: int = SEED):
    # Gradient-boosted trees: handle the NaN padding natively and need no feature scaling.
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, random_state=seed)


def grouped_cv_predict(X, y, groups, n_splits: int = 5, stratified: bool = True, seed: int = SEED):
    """Out-of-fold predictions with whole groups held out. Returns (pred, proba, classes)."""
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
    X = X[:, ~np.isnan(X).all(axis=0)]      # a column that is empty for every row breaks the tree binning
    classes = np.unique(y)
    pred = np.empty(len(y), dtype=object)
    proba = np.full((len(y), len(classes)), np.nan)
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed) if stratified else GroupKFold(n_splits)
    # One thread: on data this small the tree library spends more time coordinating
    # threads than working (about 10x slower with the default thread pool).
    with threadpool_limits(1):
        for tr, te in cv.split(X, y, groups):
            m = _clf(seed).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
            proba[np.ix_(te, np.searchsorted(classes, m.classes_))] = m.predict_proba(X[te])
    return pred, np.nan_to_num(proba), classes


def permute_labels_by_group(y, groups, rng) -> np.ndarray:
    """Control: give each group (day / tag) the label of a randomly chosen group.

    Only valid when a group has a single label. Keeps the grouped structure, so a
    classifier can still exploit "codas from one day look alike", but the link
    between features and the true label is broken.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    first = pd.Series(y).groupby(groups).first()
    mapping = dict(zip(first.index, rng.permutation(first.to_numpy())))
    return np.array([mapping[g] for g in groups])


def speaker_pairs(d: pd.DataFrame, max_gap: float = 30.0) -> pd.DataFrame:
    """All pairs of codas in the same REC, same click count, onsets within max_gap seconds.

    The label is whether both codas came from the same whale. Features compare the
    two codas: tempo, rhythm, ornament and (kept separate) timing.
    """
    out = []
    vec = pd.Series(F.standardized_icis(d), index=d.index)
    for rec, g in d.groupby("REC", sort=False):
        t, w, n = g["TsTo"].to_numpy(), g["Whale"].to_numpy(), g["nClicks"].to_numpy()
        dur, orn, end = g["Duration"].to_numpy(), g["orn"].to_numpy(), (g["TsTo"] + g["Duration"]).to_numpy()
        V = vec.loc[g.index].to_list()
        for i in range(len(g)):
            j = i + 1
            while j < len(g) and t[j] - t[i] <= max_gap:
                if n[i] == n[j]:
                    diff = np.abs(V[i] - V[j])
                    out.append((rec, g["tag"].iloc[0], int(w[i] == w[j]), abs(dur[i] - dur[j]),
                                abs(dur[i] - dur[j]) / ((dur[i] + dur[j]) / 2), float(np.sqrt((diff ** 2).sum())),
                                float(diff.max()), int(orn[i] + orn[j]), n[i], t[j] - t[i], int(t[j] < end[i]), w[i], w[j]))
                j += 1
    return pd.DataFrame(out, columns=["REC", "tag", "same", "d_dur", "d_dur_rel", "d_rhythm", "d_rhythm_max",
                                      "n_orn", "nClicks", "gap", "overlap", "w_i", "w_j"])


PAIR_FEATURES = {
    "tempo only": ["d_dur", "d_dur_rel"],
    "rhythm only": ["d_rhythm", "d_rhythm_max"],
    "tempo + rhythm + ornament": ["d_dur", "d_dur_rel", "d_rhythm", "d_rhythm_max", "n_orn", "nClicks"],
    "timing only": ["gap", "overlap"],
    "everything": ["d_dur", "d_dur_rel", "d_rhythm", "d_rhythm_max", "n_orn", "nClicks", "gap", "overlap"],
}


def pair_auc(pairs: pd.DataFrame, cols: list[str], label: str = "same", n_splits: int = 5, seed: int = SEED):
    """Tag-grouped cross-validated ROC AUC for 'same whale?' from pair features."""
    _, proba, classes = grouped_cv_predict(pairs[cols], pairs[label], pairs["tag"], n_splits, stratified=True, seed=seed)
    score = proba[:, list(classes).index(1)]
    per_tag = [roc_auc_score(g[label], score[g.index]) for _, g in pairs.reset_index(drop=True).groupby("tag")
               if g[label].nunique() == 2 and len(g) >= 50]
    return roc_auc_score(pairs[label], score), float(np.mean(per_tag)), float(np.std(per_tag)), len(per_tag)


def shuffle_whales_within_rec(d: pd.DataFrame, rng) -> pd.DataFrame:
    """Control: permute the Whale column inside each REC."""
    out = d.copy()
    out["Whale"] = d.groupby("REC")["Whale"].transform(lambda s: rng.permutation(s.to_numpy()))
    return out


# ----------------------------------------------------------------------------
# (c) Turn-taking
# ----------------------------------------------------------------------------
def transitions(d: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of consecutive codas in a REC (prompt -> reply)."""
    a = d.sort_values(["REC", "TsTo"], kind="stable").reset_index(drop=True)
    b = a.groupby("REC").shift(-1)
    ok = b["TsTo"].notna()
    t = pd.DataFrame({
        "REC": a["REC"], "tag": a["tag"], "i": a.index, "j": a.index + 1,
        "switch": (a["Whale"] != b["Whale"]), "whale_a": a["Whale"], "whale_b": b["Whale"],
        "onset_gap": b["TsTo"] - a["TsTo"], "silence": b["TsTo"] - (a["TsTo"] + a["Duration"]),
        "same_rhythm": a["rhythm"] == b["rhythm"], "same_tempo": a["tempo"] == b["tempo"],
        "same_rhythm_tempo": (a["rhythm"] == b["rhythm"]) & (a["tempo"] == b["tempo"]),
        "same_token": a["token"] == b["token"], "d_dur": (a["core_duration"] - b["core_duration"]).abs(),
    })[ok].reset_index(drop=True)
    t["overlap"] = t["silence"] < 0
    return t


def overlap_stats(d: pd.DataFrame) -> dict:
    """Timing statistics for one arrangement of codas in time."""
    a = d.sort_values(["REC", "TsTo"], kind="stable")
    nxt = a.groupby("REC").shift(-1)
    ok = nxt["TsTo"].notna()
    sw = ok & (nxt["Whale"] != a["Whale"])
    gap = (nxt["TsTo"] - a["TsTo"])[sw]
    sil = (nxt["TsTo"] - a["TsTo"] - a["Duration"])[sw]
    return {"switch_share": sw.sum() / ok.sum(), "overlap_rate_at_switch": (sil < 0).mean(),
            "overlap_rate_all_pairs": ((nxt["TsTo"] - a["TsTo"] - a["Duration"])[ok] < 0).mean(),
            "reply_within_1s": (gap < 1).mean(), "reply_within_2s": (gap < 2).mean(), "median_reply_gap": gap.median()}


def circular_shift(d: pd.DataFrame, rng) -> pd.DataFrame:
    """Control for timing: slide each whale's whole coda train by a random offset, wrapping at the REC edges.

    Every whale keeps its own rhythm of calling (its gaps, its codas, its order).
    Only the alignment BETWEEN whales is randomised. If whales did not time their
    codas to each other, real data would look like this.
    """
    out = d.copy()
    t0 = d.groupby("REC")["TsTo"].transform("min")
    span = (d.groupby("REC")["TsTo"].transform("max") - t0).clip(lower=1e-6) + 4.0   # +4 s: one typical call period of padding
    key = d["REC"].astype(str) + "_" + d["Whale"].astype(str)
    offs = key.map(dict(zip(key.unique(), rng.random(key.nunique()))))
    out["TsTo"] = t0 + ((d["TsTo"] - t0) + offs * span) % span
    return out


def imitation_null(d: pd.DataFrame, tr: pd.DataFrame, cols: list[str], window: float | None, n_perm: int = 2000,
                   seed: int = SEED) -> tuple[pd.DataFrame, np.ndarray]:
    """Match rates when the reply is swapped for another coda by the same replying whale.

    For every speaker-change transition (prompt from whale A, reply from whale B),
    the reply is replaced with a different coda that B produced in the same REC
    (window=None), or in the same REC within `window` seconds of the real reply.
    This keeps each whale's own repertoire and removes only the pairing.
    Transitions with no alternative coda are dropped.

    Returns (kept transitions, null[n_perm, len(cols)+1]) where the last column
    is the mean |duration difference|.
    """
    rng = np.random.default_rng(seed)
    a = d.sort_values(["REC", "TsTo"], kind="stable").reset_index(drop=True)
    by = {k: v.to_numpy() for k, v in a.groupby(["REC", "Whale"]).groups.items()}
    t_all = a["TsTo"].to_numpy()
    rhythm, tempo, token, dur = a["rhythm"].to_numpy(), a["tempo"].to_numpy(), a["token"].to_numpy(), a["core_duration"].to_numpy()
    keep, sums = [], np.zeros((n_perm, len(cols) + 1))
    for r in tr.itertuples():
        pool = by[(r.REC, r.whale_b)]
        pool = pool[pool != r.j]
        if window is not None:
            pool = pool[np.abs(t_all[pool] - t_all[r.j]) <= window]
        if len(pool) == 0:
            keep.append(False)
            continue
        keep.append(True)
        pick = rng.choice(pool, n_perm)
        m = {"same_rhythm": rhythm[pick] == rhythm[r.i], "same_tempo": tempo[pick] == tempo[r.i],
             "same_token": token[pick] == token[r.i]}
        m["same_rhythm_tempo"] = m["same_rhythm"] & m["same_tempo"]
        for c, name in enumerate(cols):
            sums[:, c] += m[name]
        sums[:, -1] += np.abs(dur[pick] - dur[r.i])
    keep = np.array(keep)
    return tr[keep], sums / keep.sum()
