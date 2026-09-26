"""v2 pair features for the union candidates produced by `src.v2.candgen.generate`.

String features reuse the Phase 15 numba kernel (`features_kernel`), run twice:
  A) on (name_key, addr_key)  — v2-normalized name/address similarity,
  B) on (skeleton, addr_key)  — phonetic name similarity (transliterated names),
plus retrieval similarities (to the query and to its best seed), channel flags and
per-query context (rank, gap to the best candidate, how many strong candidates).
"""

from __future__ import annotations

import numpy as np

from src.inference.fastcore import stable_hash
from src.inference.fastfeat import features_kernel
from src.v2.normalize import addr_digits, addr_key, name_key, name_skel

_A_COLS = {
    "name_exact_raw": 0, "name_exact": 1, "name_tok_jac": 2, "name_g24_jac": 3, "name_g35_jac": 4,
    "name_first_tok": 5, "name_prefix4": 6, "name_len_diff": 7, "name_len_ratio": 8, "name_ntok_diff": 9,
    "amp_both": 10, "addr_exact": 11, "addr_tok_jac": 12, "addr_g24_jac": 13, "addr_digit_jac": 14,
    "addr_share_digit": 15, "addr_len_diff": 16, "addr_len_ratio": 17, "addr_both_empty": 18,
    "addr_one_empty": 19, "q_name_len": 25, "c_name_len": 26,
}
_B_COLS = {
    "skel_exact": 1, "skel_tok_jac": 2, "skel_g24_jac": 3, "skel_g35_jac": 4, "skel_first_tok": 5,
    "skel_prefix4": 6, "skel_len_diff": 7, "skel_len_ratio": 8,
}
_OTHER = [
    "sim_name", "sim_skel", "sim_addr", "seed_name", "seed_skel", "seed_addr", "comb", "comb_seed",
    "ch_name", "ch_skel", "ch_addr", "ch_exact", "ch_expand",
    "rank", "gap_to_best", "n_strong", "n_cands", "gap_seed_to_best",
]
FEATURE_NAMES = list(_A_COLS) + list(_B_COLS) + _OTHER


def _cp_pack(strings):
    arrs = [np.frombuffer(x.encode("utf-32-le"), dtype=np.uint32) for x in strings]
    off = np.zeros(len(arrs) + 1, dtype=np.int64)
    np.cumsum([len(a) for a in arrs], out=off[1:])
    return (np.concatenate(arrs) if arrs else np.zeros(0, np.uint32)), off


def _extras(ix):
    ex = getattr(ix, "_extras", None)
    if ex is None:
        ld = lambda n: np.load(ix.cdir / f"{n}.npy", mmap_mode="r")  # noqa: E731
        ex = ix._extras = (ld("raw_h"), ld("amp"), ld("dgt_ptr"), ld("dgt_h"))
    return ex


def build_features(ix, pq_ptr, rows, sims, chan, names: list[str], addrs: list[str]) -> np.ndarray:
    P = len(rows)
    X = np.zeros((P, len(FEATURE_NAMES)), dtype=np.float32)
    if P == 0:
        return X
    raw_h, amp, dgt_ptr, dgt_h = _extras(ix)
    nk = [name_key(x) for x in names]
    sk = [name_skel(x) for x in nk]
    ak = [addr_key(x) for x in addrs]
    s1n, s1no = _cp_pack(nk)
    s1s, s1so = _cp_pack(sk)
    s1a, s1ao = _cp_pack(ak)
    s1_rawh = np.array([stable_hash(x.strip().lower()) for x in names], dtype=np.uint64)
    s1_amp = np.array(["&" in x for x in names], dtype=np.uint8)
    dg = [[stable_hash(t) for t in addr_digits(a)] for a in ak]
    dgp = np.zeros(len(names) + 1, dtype=np.int64)
    np.cumsum([len(x) for x in dg], out=dgp[1:])
    dgh = np.array([h for x in dg for h in x], dtype=np.uint64)
    zeros = np.zeros(P, np.float32)
    sc = sims[0].astype(np.float64)
    blob = ix.blobs
    fa = np.zeros((P, 27), dtype=np.float32)
    features_kernel(pq_ptr, rows, sc, zeros, zeros, zeros, s1n, s1no, s1a, s1ao, s1_rawh, s1_amp, dgp, dgh,
                    blob["name_key"][0], blob["name_key"][1], blob["addr_key"][0], blob["addr_key"][1],
                    raw_h, amp, dgt_ptr, dgt_h, fa)
    fb = np.zeros((P, 27), dtype=np.float32)
    features_kernel(pq_ptr, rows, sc, zeros, zeros, zeros, s1s, s1so, s1a, s1ao, s1_rawh, s1_amp, dgp, dgh,
                    blob["skel"][0], blob["skel"][1], blob["addr_key"][0], blob["addr_key"][1],
                    raw_h, amp, dgt_ptr, dgt_h, fb)
    j = 0
    for c in _A_COLS.values():
        X[:, j] = fa[:, c]
        j += 1
    for c in _B_COLS.values():
        X[:, j] = fb[:, c]
        j += 1
    comb = np.maximum(sims[0], sims[1]) + sims[2]
    comb_seed = np.maximum(sims[3], sims[4]) + sims[5]
    for v in (sims[0], sims[1], sims[2], sims[3], sims[4], sims[5], comb, comb_seed):
        X[:, j] = v
        j += 1
    for bit in range(5):
        X[:, j] = (chan >> bit) & 1
        j += 1
    rank = np.zeros(P, np.float32)
    gap = np.zeros(P, np.float32)
    nstrong = np.zeros(P, np.float32)
    ncand = np.zeros(P, np.float32)
    gap_s = np.zeros(P, np.float32)
    for q in range(len(pq_ptr) - 1):
        a, b = pq_ptr[q], pq_ptr[q + 1]
        if a == b:
            continue
        c = comb[a:b]
        order = np.argsort(-c, kind="stable")
        r = np.empty(b - a, np.float32)
        r[order] = np.arange(b - a)
        rank[a:b] = r
        best = c.max()
        gap[a:b] = best - c
        nstrong[a:b] = (c >= 1.5).sum()
        ncand[a:b] = b - a
        gap_s[a:b] = comb_seed[a:b].max() - comb_seed[a:b]
    for v in (rank, gap, nstrong, ncand, gap_s):
        X[:, j] = v
        j += 1
    assert j == len(FEATURE_NAMES)
    return X
