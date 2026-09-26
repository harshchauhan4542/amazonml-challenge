"""Stage-2 context features: similarity of each candidate to the group's most probable
candidates (by stage-1 probability p1).

The true matches of an S1 entity are perturbed copies of one business; a copy that is
very similar to a confidently-matched copy is likely a match too, even when it looks
unlike the S1 record itself (other script, truncated address).
"""

from __future__ import annotations

import numpy as np

from src.v2.candgen import FIELD_NAMES

CONTEXT_FEATURES = [
    "top1_name", "top1_skel", "top1_addr", "top1_comb",
    "top2_comb", "top3_comb", "best_top_comb_x_p", "is_top1",
]
TEXT_BLOB = {"name": "name_key", "skel": "skel", "addr": "addr_key"}


def context_features(ix, pq_ptr, rows, p1) -> np.ndarray:
    nq = len(pq_ptr) - 1
    P = len(rows)
    out = np.zeros((P, len(CONTEXT_FEATURES)), np.float32)
    if P == 0:
        return out
    # top-3 candidates by p1 in each group -> pseudo-queries over that group's rows
    tops, top_p = [], []
    for q in range(nq):
        a, b = pq_ptr[q], pq_ptr[q + 1]
        o = np.argsort(-p1[a:b], kind="stable")[:3]
        tops.append([int(rows[a + i]) for i in o] + [-1] * (3 - len(o)))
        top_p.append([float(p1[a + i]) for i in o] + [0.0] * (3 - len(o)))
    tops = np.array(tops, dtype=np.int64)
    top_p = np.array(top_p)
    sims = np.zeros((3, 3, P), np.float32)  # [top j, field, pair]
    for j in range(3):
        texts = {f: [ix.text(TEXT_BLOB[f], r) if r >= 0 else "" for r in tops[:, j].tolist()] for f in FIELD_NAMES}
        for fi, f in enumerate(FIELD_NAMES):
            q = ix.fields[f].query(texts[f])
            sims[j, fi] = ix.fields[f].score(q, pq_ptr, rows)
    comb = np.maximum(sims[:, 0], sims[:, 1]) + sims[:, 2]  # [3, P]
    grp = np.repeat(np.arange(nq), np.diff(pq_ptr))
    out[:, 0:3] = sims[0].T
    out[:, 3] = comb[0]
    out[:, 4] = comb[1]
    out[:, 5] = comb[2]
    is_self = np.stack([rows == tops[grp, j] for j in range(3)])  # [3, P]
    wp = np.where(is_self, 0.0, comb * top_p[grp].T)
    out[:, 6] = wp.max(axis=0)
    out[:, 7] = is_self[0]
    return out
