"""Numba pair-feature kernel + id formatter (see fastcore.py for the design notes).

Whole-pair feature computation directly from the mmap'd UTF-8 blobs (no per-pair Python).
Set semantics (grams / tokens) are reproduced with 64-bit FNV hashes over code points;
gram sets follow `char_ngrams` exactly (spaces removed; if len(s) < n the whole string is
the single gram). Digit tokens and raw-name equality use hashes precomputed at build time.
Feature values/order are identical to `src/features/pair_features.py`.
"""

from __future__ import annotations

import numpy as np
from numba import njit

_FNV0 = np.uint64(0xCBF29CE484222325)
_FNVP = np.uint64(0x100000001B3)
_CPBUF = 1 << 16


@njit(cache=True)
def _decode(blob, start, end, out):
    i = start
    m = 0
    while i < end:
        b = np.uint32(blob[i])
        if b < 0x80:
            out[m] = b
            i += 1
        elif b < 0xE0:
            out[m] = ((b & 0x1F) << 6) | (np.uint32(blob[i + 1]) & 0x3F)
            i += 2
        elif b < 0xF0:
            out[m] = ((b & 0x0F) << 12) | ((np.uint32(blob[i + 1]) & 0x3F) << 6) | (np.uint32(blob[i + 2]) & 0x3F)
            i += 3
        else:
            out[m] = (
                ((b & 0x07) << 18) | ((np.uint32(blob[i + 1]) & 0x3F) << 12)
                | ((np.uint32(blob[i + 2]) & 0x3F) << 6) | (np.uint32(blob[i + 3]) & 0x3F)
            )
            i += 4
        m += 1
    return m


@njit(cache=True)
def _hrange(cp, a, b):
    h = _FNV0
    for i in range(a, b):
        h = (h ^ np.uint64(cp[i] + np.uint32(1))) * _FNVP
    if h == 0:
        h = np.uint64(1)
    return h


@njit(cache=True)
def _strip_spaces(cp, n, out):
    m = 0
    for i in range(n):
        if cp[i] != 32:
            out[m] = cp[i]
            m += 1
    return m


@njit(cache=True)
def _grams(cp, n, nmin, nmax, out):
    m = 0
    for g in range(nmin, nmax + 1):
        if n < g:
            if n > 0:
                out[m] = _hrange(cp, 0, n)
                m += 1
        else:
            for i in range(n - g + 1):
                out[m] = _hrange(cp, i, i + g)
                m += 1
    return m


@njit(cache=True)
def _tokens(cp, n, out):
    m = 0
    i = 0
    while i < n:
        while i < n and cp[i] == 32:
            i += 1
        j = i
        while j < n and cp[j] != 32:
            j += 1
        if j > i:
            out[m] = _hrange(cp, i, j)
            m += 1
        i = j
    return m


@njit(cache=True)
def _mask_for(n):
    cap = 16
    while cap < 2 * n:
        cap <<= 1
    return cap - 1


@njit(cache=True)
def _table_build(h, n, keys, mask):
    """Insert hashes into open-addressing table `keys` (0 = empty); returns unique count."""
    for i in range(mask + 1):
        keys[i] = 0
    cnt = 0
    for i in range(n):
        x = h[i]
        j = np.int64((x ^ (x >> np.uint64(29))) & np.uint64(mask))
        while True:
            if keys[j] == 0:
                keys[j] = x
                cnt += 1
                break
            if keys[j] == x:
                break
            j = (j + 1) & mask
    return cnt


@njit(cache=True)
def _jac_probe(hb, nb, akeys, amask, na, tkeys, tstamp, stamp):
    """Jaccard of set A (table) and set B (list `hb`, may contain duplicates)."""
    tmask = _mask_for(nb)
    ub = 0
    inter = 0
    for t in range(nb):
        x = hb[t]
        j = np.int64((x ^ (x >> np.uint64(29))) & np.uint64(tmask))
        dup = False
        while True:
            if tstamp[j] != stamp:
                tstamp[j] = stamp
                tkeys[j] = x
                break
            if tkeys[j] == x:
                dup = True
                break
            j = (j + 1) & tmask
        if dup:
            continue
        ub += 1
        k = np.int64((x ^ (x >> np.uint64(29))) & np.uint64(amask))
        while akeys[k] != 0:
            if akeys[k] == x:
                inter += 1
                break
            k = (k + 1) & amask
    if na == 0 and ub == 0:
        return 1.0, inter
    if na == 0 or ub == 0:
        return 0.0, inter
    union = na + ub - inter
    return (inter / union if union else 0.0), inter


@njit(cache=True)
def features_kernel(
    pq_ptr, cand_rows, scores, fa, fb, fc,
    s1_ncp, s1_noff, s1_acp, s1_aoff, s1_rawh, s1_amp, s1_dg_ptr, s1_dg_h,
    nn_blob, nn_off, na_blob, na_off, raw_h, amp, dgt_ptr, dgt_h,
    X,
):
    nq = pq_ptr.shape[0] - 1
    B = _CPBUF
    sb = np.empty(B, np.uint32)
    hb = np.empty(3 * B, np.uint64)
    tkeys = np.empty(1 << 18, np.uint64)
    tstamp = np.zeros(1 << 18, np.int32)
    stamp = 0
    # S1 tables per query: 0 name tokens, 1 name g2-4, 2 name g3-5, 3 addr tokens, 4 addr g2-4, 5 digit tokens
    akeys = np.zeros((6, 1 << 17), np.uint64)
    amask = np.zeros(6, np.int64)
    acnt = np.zeros(6, np.int64)
    n1 = np.empty(B, np.uint32)
    a1 = np.empty(B, np.uint32)
    n1s = np.empty(B, np.uint32)
    a1s = np.empty(B, np.uint32)
    tmp = np.empty(3 * B, np.uint64)
    n2 = np.empty(B, np.uint32)
    a2 = np.empty(B, np.uint32)

    for q in range(nq):
        p0 = pq_ptr[q]
        p1 = pq_ptr[q + 1]
        if p1 == p0:
            continue
        ln1 = s1_noff[q + 1] - s1_noff[q]
        for i in range(ln1):
            n1[i] = s1_ncp[s1_noff[q] + i]
        la1 = s1_aoff[q + 1] - s1_aoff[q]
        for i in range(la1):
            a1[i] = s1_acp[s1_aoff[q] + i]
        m = _tokens(n1, ln1, tmp)
        nt1 = m
        first1 = tmp[0] if m > 0 else np.uint64(0)
        amask[0] = _mask_for(m)
        acnt[0] = _table_build(tmp, m, akeys[0], amask[0])
        ns1 = _strip_spaces(n1, ln1, n1s)
        m = _grams(n1s, ns1, 2, 4, tmp)
        amask[1] = _mask_for(m)
        acnt[1] = _table_build(tmp, m, akeys[1], amask[1])
        m = _grams(n1s, ns1, 3, 5, tmp)
        amask[2] = _mask_for(m)
        acnt[2] = _table_build(tmp, m, akeys[2], amask[2])
        m = _tokens(a1, la1, tmp)
        amask[3] = _mask_for(m)
        acnt[3] = _table_build(tmp, m, akeys[3], amask[3])
        as1 = _strip_spaces(a1, la1, a1s)
        m = _grams(a1s, as1, 2, 4, tmp)
        amask[4] = _mask_for(m)
        acnt[4] = _table_build(tmp, m, akeys[4], amask[4])
        nd1 = s1_dg_ptr[q + 1] - s1_dg_ptr[q]
        for i in range(nd1):
            tmp[i] = s1_dg_h[s1_dg_ptr[q] + i]
        amask[5] = _mask_for(nd1)
        acnt[5] = _table_build(tmp, nd1, akeys[5], amask[5])
        prefix_ok = ln1 >= 4

        for p in range(p0, p1):
            c = cand_rows[p]
            ln2 = _decode(nn_blob, nn_off[c], nn_off[c + 1] - 1, n2)
            la2 = _decode(na_blob, na_off[c], na_off[c + 1] - 1, a2)
            x = X[p]
            x[0] = 1.0 if s1_rawh[q] == raw_h[c] else 0.0
            same_n = ln1 == ln2
            if same_n:
                for i in range(ln1):
                    if n1[i] != n2[i]:
                        same_n = False
                        break
            x[1] = 1.0 if (same_n and ln1 != 0) else 0.0
            m = _tokens(n2, ln2, hb)
            nt2 = m
            first2 = hb[0] if m > 0 else np.uint64(0)
            stamp += 1
            x[2], _i = _jac_probe(hb, m, akeys[0], amask[0], acnt[0], tkeys, tstamp, stamp)
            ns2 = _strip_spaces(n2, ln2, sb)
            m = _grams(sb, ns2, 2, 4, hb)
            stamp += 1
            x[3], _i = _jac_probe(hb, m, akeys[1], amask[1], acnt[1], tkeys, tstamp, stamp)
            m = _grams(sb, ns2, 3, 5, hb)
            stamp += 1
            x[4], _i = _jac_probe(hb, m, akeys[2], amask[2], acnt[2], tkeys, tstamp, stamp)
            x[5] = 1.0 if (nt1 > 0 and nt2 > 0 and first1 == first2) else 0.0
            pf = 0
            if prefix_ok:
                pf = 1
                for i in range(4):
                    if i >= ln2 or n1[i] != n2[i]:
                        pf = 0
                        break
            x[6] = pf
            x[7] = abs(ln1 - ln2)
            lo = min(ln1, ln2)
            hi = max(ln1, ln2)
            x[8] = lo / hi if hi else 1.0
            x[9] = abs(nt1 - nt2)
            x[10] = 1.0 if (s1_amp[q] != 0 and amp[c] != 0) else 0.0
            same_a = la1 == la2
            if same_a:
                for i in range(la1):
                    if a1[i] != a2[i]:
                        same_a = False
                        break
            x[11] = 1.0 if (same_a and la1 != 0) else 0.0
            m = _tokens(a2, la2, hb)
            stamp += 1
            x[12], _i = _jac_probe(hb, m, akeys[3], amask[3], acnt[3], tkeys, tstamp, stamp)
            as2 = _strip_spaces(a2, la2, sb)
            m = _grams(sb, as2, 2, 4, hb)
            stamp += 1
            x[13], _i = _jac_probe(hb, m, akeys[4], amask[4], acnt[4], tkeys, tstamp, stamp)
            nd2 = dgt_ptr[c + 1] - dgt_ptr[c]
            for i in range(nd2):
                hb[i] = dgt_h[dgt_ptr[c] + i]
            stamp += 1
            x[14], inter = _jac_probe(hb, nd2, akeys[5], amask[5], acnt[5], tkeys, tstamp, stamp)
            x[15] = 1.0 if inter > 0 else 0.0
            x[16] = abs(la1 - la2)
            lo = min(la1, la2)
            hi = max(la1, la2)
            x[17] = lo / hi if hi else 1.0
            x[18] = 1.0 if (la1 == 0 and la2 == 0) else 0.0
            x[19] = 1.0 if ((la1 == 0) != (la2 == 0)) else 0.0
            x[20] = 1.0
            x[21] = scores[p]
            x[22] = fa[p]
            x[23] = fb[p]
            x[24] = fc[p]
            x[25] = ln1
            x[26] = ln2


@njit(cache=True)
def format_ids(pq_ptr, cand_rows, keep, ids_blob, ids_off, out, out_ptr):
    """Comma-joined candidate ids per query into `out`; out_ptr[q]..out_ptr[q+1] is query q."""
    nq = pq_ptr.shape[0] - 1
    w = 0
    out_ptr[0] = 0
    for q in range(nq):
        first = True
        for p in range(pq_ptr[q], pq_ptr[q + 1]):
            if not keep[p]:
                continue
            if not first:
                out[w] = 44
                w += 1
            first = False
            c = cand_rows[p]
            for t in range(ids_off[c], ids_off[c + 1] - 1):
                out[w] = ids_blob[t]
                w += 1
        out_ptr[q + 1] = w
    return w


# ============================================================================ LightGBM scoring
def load_gbm(path) -> tuple:
    """Flatten a LightGBM text model into arrays for `gbm_predict`. Only the model shape
    this pipeline trains is supported (numerical `<=` splits, no missing handling, no
    categorical / linear trees); anything else raises rather than mispredicting."""
    text = open(path, encoding="utf-8").read()
    if "objective=binary sigmoid:1" not in text:
        raise ValueError("unsupported objective")
    blocks = text.split("\nTree=")[1:]
    feat, thr, left, right, leafv = [], [], [], [], []
    n_off, l_off = [0], [0]
    for b in blocks:
        kv = dict(line.split("=", 1) for line in b.split("\n")[1:] if "=" in line and not line.startswith("end"))
        if kv.get("is_linear", "0") != "0" or kv.get("num_cat", "0") != "0":
            raise ValueError("unsupported tree type")
        nl = int(kv["num_leaves"])
        leafv += [float(x) for x in kv["leaf_value"].split()]
        if nl > 1:
            if set(kv["decision_type"].split()) - {"0", "2"}:
                raise ValueError("unsupported decision_type")
            feat += [int(x) for x in kv["split_feature"].split()]
            thr += [float(x) for x in kv["threshold"].split()]
            left += [int(x) for x in kv["left_child"].split()]
            right += [int(x) for x in kv["right_child"].split()]
        n_off.append(len(feat))
        l_off.append(len(leafv))
        if "end of trees" in b:
            break
    return (np.array(n_off, np.int64), np.array(feat, np.int64), np.array(thr, np.float64),
            np.array(left, np.int64), np.array(right, np.int64), np.array(l_off, np.int64), np.array(leafv, np.float64))


@njit(cache=True)
def gbm_predict(X, n_off, feat, thr, left, right, l_off, leafv, out):
    n_trees = n_off.shape[0] - 1
    for i in range(X.shape[0]):
        acc = 0.0
        for t in range(n_trees):
            base = n_off[t]
            if n_off[t + 1] == base:
                acc += leafv[l_off[t]]
                continue
            node = 0
            while node >= 0:
                j = base + node
                if np.float64(X[i, feat[j]]) <= thr[j]:
                    node = left[j]
                else:
                    node = right[j]
            acc += leafv[l_off[t] + (-node - 1)]
        out[i] = 1.0 / (1.0 + np.exp(-acc))


# Tree-major over blocks of rows, 4 rows walked in lockstep so their branch mispredicts
# overlap. Per-row sums still run in tree order, so results equal `gbm_predict` exactly.
@njit(cache=True)
def gbm_predict_fast(X, n_off, feat, thr, left, right, l_off, leafv, out, BS):
    n = X.shape[0]; nt = n_off.shape[0]-1
    acc = np.zeros(BS)
    for b0 in range(0, n, BS):
        b1 = min(n, b0+BS); nb = b1-b0
        acc[:nb] = 0.0
        for t in range(nt):
            base = n_off[t]; lb = l_off[t]
            if n_off[t+1] == base:
                for r in range(nb): acc[r] += leafv[lb]
                continue
            r = 0
            while r + 4 <= nb:
                x0=b0+r; n0=0; n1=0; n2=0; n3=0
                while n0 >= 0 or n1 >= 0 or n2 >= 0 or n3 >= 0:
                    if n0 >= 0:
                        j=base+n0; n0 = left[j] if np.float64(X[x0, feat[j]]) <= thr[j] else right[j]
                    if n1 >= 0:
                        j=base+n1; n1 = left[j] if np.float64(X[x0+1, feat[j]]) <= thr[j] else right[j]
                    if n2 >= 0:
                        j=base+n2; n2 = left[j] if np.float64(X[x0+2, feat[j]]) <= thr[j] else right[j]
                    if n3 >= 0:
                        j=base+n3; n3 = left[j] if np.float64(X[x0+3, feat[j]]) <= thr[j] else right[j]
                acc[r] += leafv[lb-n0-1]; acc[r+1] += leafv[lb-n1-1]; acc[r+2] += leafv[lb-n2-1]; acc[r+3] += leafv[lb-n3-1]
                r += 4
            while r < nb:
                node=0; xi=b0+r
                while node >= 0:
                    j=base+node; node = left[j] if np.float64(X[xi, feat[j]]) <= thr[j] else right[j]
                acc[r] += leafv[lb-node-1]; r += 1
        for r in range(nb): out[b0+r] = 1.0/(1.0+np.exp(-acc[r]))
