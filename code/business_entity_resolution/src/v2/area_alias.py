"""Learn address-area aliases per country from the unlabeled records themselves.

Addresses name the same region in different forms: "IL" / "Illinois", "MH" /
"Maharashtra", "Nord" / "Hauts-de-France", "Gironde" / "Nouvelle-Aquitaine". Hard-coding
such tables per country does not scale to countries never seen in training, so this
module learns them from co-occurrence (sparse matrix algebra, no labels, no external
data):

  two comma-separated address components A and B are aliases when
    1. they rarely appear in the SAME address (they fill the same slot), and
    2. the other components they appear with (cities, districts) are nearly the same
       (cosine similarity of their co-occurrence rows).

Each alias group is mapped to its most frequent member; `addr_key` then rewrites the
aliases (see `normalize.set_area_aliases`).
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
from unidecode import unidecode

_NON = re.compile(r"[^a-z0-9]+")


def _components(addr: str) -> list[str]:
    out = []
    for part in addr.split(","):
        c = _NON.sub(" ", unidecode(part).lower()).strip()
        if c and not any(ch.isdigit() for ch in c):
            out.append(c)
    return out


def learn_area_aliases(addresses, top_k: int = 3000, min_share: float = 0.002, max_cooc: float = 0.10,
                       min_cos: float = 0.6, min_shared: int = 5) -> dict[str, str]:
    comps = [set(_components(a)) for a in addresses]
    n = len(comps)
    cnt = Counter(c for cs in comps for c in cs)
    vocab = [c for c, k in cnt.most_common(top_k)]
    idx = {c: i for i, c in enumerate(vocab)}
    rows, cols = [], []
    for r, cs in enumerate(comps):
        for c in cs:
            j = idx.get(c)
            if j is not None:
                rows.append(r)
                cols.append(j)
    if not cols:
        return {}
    M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(vocab)))
    C = (M.T @ M).tocsr()  # component co-occurrence counts (sparse)
    freq = np.asarray(C.diagonal()).ravel()
    ctx = C.copy()
    ctx.setdiag(0)
    ctx.eliminate_zeros()
    # Weight contexts by rarity: sibling cities share only a common region (low weight);
    # true aliases ("il" / "illinois") share many specific cities (high weight).
    idf = np.log(n / (freq + 1.0)).astype(np.float32)
    W = ctx.multiply(idf[None, :]).tocsr()
    B = (ctx > 0).astype(np.float32)
    norms = np.sqrt(np.asarray(W.multiply(W).sum(axis=1)).ravel()) + 1e-9
    sim = (W @ W.T).tocoo()
    shared = (B @ B.T).tocsr()
    big = freq >= min_share * n  # only frequent components can be area names
    parent = list(range(len(vocab)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, v in zip(sim.row, sim.col, sim.data):
        if a >= b or not (big[a] and big[b]):
            continue
        if C[a, b] > max_cooc * min(freq[a], freq[b]) or shared[a, b] < min_shared:
            continue
        if v / (norms[a] * norms[b]) >= min_cos:
            ra, rb = find(a), find(b)
            if ra != rb:
                if freq[ra] >= freq[rb]:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i in range(len(vocab)):
        groups.setdefault(find(i), []).append(i)
    alias = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        canon = vocab[max(members, key=lambda i: freq[i])]
        for i in members:
            if vocab[i] != canon:
                alias[vocab[i]] = canon
    return alias
