"""Stage-2 (stacked) matcher + extended decision rule.

Matches of one S1 entity are several perturbed copies of the same business, so a
candidate's probability should depend on the rest of its group. Stage 2 adds per-group
aggregates of the stage-1 out-of-fold probability p1 (max, second max, ratio to max, rank,
counts above 0.5/0.9, sum) to the pair features.

Decision rule: p >= t and p >= alpha * max(group); additionally, if nothing in a group
passes, predict the top candidate when its p >= t_low (entities with matches that
receive no prediction score 0, and only ~5.6% of entities are true singletons).
"""

from __future__ import annotations

import numpy as np

GROUP_FEATURES = ["p1", "p1_max", "p1_ratio", "p1_rank", "p1_second", "p1_gap_second", "p1_n05", "p1_n09", "p1_sum"]


def group_features(p1: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    order = np.lexsort((-p1, group))
    g_sorted = group[order]
    start = np.r_[0, np.nonzero(np.diff(g_sorted))[0] + 1]
    rank = np.empty(len(p1), np.float32)
    pos = np.arange(len(p1)) - np.repeat(start, np.diff(np.r_[start, len(p1)]))
    rank[order] = pos
    gmax = np.zeros(n_groups)
    np.maximum.at(gmax, group, p1)
    second = np.zeros(n_groups)
    is_second = pos == 1
    second[g_sorted[is_second]] = p1[order][is_second]
    n05 = np.bincount(group, weights=p1 >= 0.5, minlength=n_groups)
    n09 = np.bincount(group, weights=p1 >= 0.9, minlength=n_groups)
    psum = np.bincount(group, weights=p1, minlength=n_groups)
    mx = gmax[group]
    return np.column_stack([
        p1, mx, p1 / np.maximum(mx, 1e-9), rank, second[group], mx - second[group], n05[group], n09[group], psum[group],
    ]).astype(np.float32)


def decide(prob, group, n_groups, t, alpha, t_low):
    gmax = np.zeros(n_groups)
    np.maximum.at(gmax, group, prob)
    pred = (prob >= t) & (prob >= alpha * gmax[group])
    if t_low < t:
        has = np.bincount(group, weights=pred, minlength=n_groups) > 0
        top = (prob == gmax[group]) & (prob >= t_low) & ~has[group]
        # one top candidate per group even on exact ties
        first = np.zeros(n_groups, bool)
        idx = np.nonzero(top)[0]
        keep = np.zeros(len(prob), bool)
        for i in idx:
            if not first[group[i]]:
                first[group[i]] = True
                keep[i] = True
        pred |= keep
    return pred


def macro_f05_pred(pred, y, group, ntrue):
    G = len(ntrue)
    npred = np.bincount(group, weights=pred, minlength=G)
    tp = np.bincount(group, weights=pred & (y == 1), minlength=G)
    f = np.zeros(G)
    single = ntrue == 0
    f[single] = npred[single] == 0
    m = (~single) & (tp > 0)
    p, r = tp[m] / npred[m], tp[m] / ntrue[m]
    f[m] = 1.25 * p * r / (0.25 * p + r)
    return f.mean()


def tune(prob, y, group, ntrue, lows=(1.0, 0.5, 0.3, 0.2, 0.1, 0.05)):
    G = len(ntrue)
    best = (-1.0, None)
    for t in np.concatenate([np.arange(0.1, 0.9, 0.05), np.arange(0.9, 0.995, 0.01)]):
        for alpha in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
            for tl in lows:
                f = macro_f05_pred(decide(prob, group, G, t, alpha, min(tl, t)), y, group, ntrue)
                if f > best[0]:
                    best = (f, (float(t), alpha, float(min(tl, t))))
    return best
