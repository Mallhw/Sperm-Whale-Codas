"""Next-coda prediction: count-based baselines and a small GRU.

Every model is scored on the same thing: for each coda after the first in a
held-out REC, the probability it gave to the token that actually came next.
  accuracy    share of positions where the top guess was right
  perplexity  exp(mean negative log probability); lower is better, and a model
              that guesses uniformly over V tokens scores V
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn

UNK, BOS = "<unk>", "<bos>"


# ----------------------------------------------------------------------------
# Context features shared by the count models
# ----------------------------------------------------------------------------
def positions(seqs: list[dict]):
    """Yield (target, features) for every coda after the first in each REC."""
    for s in seqs:
        tok = s["tok"]
        for t in range(1, len(tok)):
            yield tok[t], {"prev1": tok[t - 1], "prev2": tok[t - 2] if t >= 2 else BOS,
                           "switch": s["switch"][t], "own_prev": s["own_prev"][t]}


class BackoffLM:
    """Count model with Dirichlet backoff along a chain of contexts.

    chain = [["prev1"], ["prev1", "prev2"]] is a trigram model that backs off to
    a bigram and then to a unigram:
        P_k(w | ctx_k) = (count(ctx_k, w) + kappa * P_{k-1}(w)) / (count(ctx_k) + kappa)
    The unigram level uses add-one smoothing over the training vocabulary plus
    an <unk> symbol, so unseen test tokens always get nonzero probability.
    """

    def __init__(self, chain: list[list[str]], kappa: float = 2.0):
        self.chain, self.kappa = chain, kappa

    def fit(self, seqs: list[dict]):
        self.uni = Counter(t for s in seqs for t in s["tok"])
        self.vocab = sorted(self.uni) + [UNK]
        self.total = sum(self.uni.values())
        self.counts = [defaultdict(Counter) for _ in self.chain]
        for w, f in positions(seqs):
            for k, keys in enumerate(self.chain):
                self.counts[k][tuple(f[x] for x in keys)][w] += 1
        return self

    def dist(self, f: dict) -> dict:
        p = {w: (self.uni.get(w, 0) + 1) / (self.total + len(self.vocab)) for w in self.vocab}
        for k, keys in enumerate(self.chain):
            c = self.counts[k].get(tuple(f[x] for x in keys))
            if not c:
                continue
            n = sum(c.values())
            p = {w: (c.get(w, 0) + self.kappa * p[w]) / (n + self.kappa) for w in self.vocab}
        return p

    def score(self, seqs: list[dict]):
        """Returns (correct [0/1 per position], log_prob per position)."""
        known = set(self.vocab)
        correct, logp = [], []
        for w, f in positions(seqs):
            w = w if w in known else UNK
            p = self.dist(f)
            correct.append(int(max(p, key=p.get) == w))
            logp.append(np.log(p[w]))
        return np.array(correct), np.array(logp)


def copy_baseline(seqs: list[dict], which: str = "prev1") -> np.ndarray:
    """Guess that the next coda repeats an earlier one. Accuracy only (no probabilities).

    which='prev1'    repeat the previous coda, whoever made it
    which='own_prev' repeat this whale's own last coda (falls back to prev1)
    """
    out = []
    for w, f in positions(seqs):
        guess = f[which] if f[which] != "<none>" else f["prev1"]
        out.append(int(guess == w))
    return np.array(out)


# ----------------------------------------------------------------------------
# GRU
# ----------------------------------------------------------------------------
class CodaGRU(nn.Module):
    """Embedding -> one GRU layer -> next-token logits.

    With use_speaker=True each step also sees: this coda's speaker slot, the
    NEXT coda's speaker slot, and whether the speaker changes. That is the
    "knowing which whale spoke" condition.
    """

    def __init__(self, n_tok: int, use_speaker: bool, emb: int = 32, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.use_speaker = use_speaker
        self.tok = nn.Embedding(n_tok, emb)
        extra = 0
        if use_speaker:
            self.spk, self.nxt = nn.Embedding(5, 4), nn.Embedding(5, 4)
            extra = 4 + 4 + 1
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(emb + extra, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_tok)

    def forward(self, tok, spk, nxt, switch):
        x = self.tok(tok)
        if self.use_speaker:
            x = torch.cat([x, self.spk(spk), self.nxt(nxt), switch.unsqueeze(-1)], dim=-1)
        h, _ = self.gru(self.drop(x))
        return self.out(self.drop(h))


def _encode(seqs: list[dict], stoi: dict):
    """Per REC with 2+ codas: inputs for positions 0..n-2 and targets 1..n-1."""
    out = []
    for s in seqs:
        if len(s["tok"]) < 2:
            continue
        ids = [stoi.get(t, stoi[UNK]) for t in s["tok"]]
        out.append((torch.tensor(ids[:-1]), torch.tensor(s["spk"][:-1]), torch.tensor(s["spk"][1:]),
                    torch.tensor(s["switch"][1:], dtype=torch.float32), torch.tensor(ids[1:])))
    return out


def _nll(model, data):
    """Per-position (correct, log_prob) over a list of encoded sequences."""
    model.eval()
    correct, logp = [], []
    with torch.no_grad():
        for tok, spk, nxt, sw, y in data:
            lp = torch.log_softmax(model(tok[None], spk[None], nxt[None], sw[None])[0], dim=-1)
            correct.append((lp.argmax(-1) == y).numpy().astype(int))
            logp.append(lp[torch.arange(len(y)), y].numpy())
    return np.concatenate(correct), np.concatenate(logp)


def fit_gru(train: list[dict], val: list[dict], use_speaker: bool, seed: int = 0, max_epochs: int = 80,
            patience: int = 8, lr: float = 3e-3):
    """Train on `train`, stop when validation loss stops improving. Returns (model, stoi)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab = sorted({t for s in train for t in s["tok"]}) + [UNK]
    stoi = {t: i for i, t in enumerate(vocab)}
    tr, va = _encode(train, stoi), _encode(val, stoi)
    model = CodaGRU(len(vocab), use_speaker)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    rng = np.random.default_rng(seed)
    for _ in range(max_epochs):
        model.train()
        for i in rng.permutation(len(tr)):
            tok, spk, nxt, sw, y = tr[i]
            loss = nn.functional.cross_entropy(model(tok[None], spk[None], nxt[None], sw[None])[0], y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = -_nll(model, va)[1].mean() if va else 0.0
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, stoi


def score_gru(model, stoi, seqs):
    return _nll(model, _encode(seqs, stoi))
