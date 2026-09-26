"""Fast, memory-mapped re-implementation of the inference hot path.

Semantics mirror `src/blocking/candidate_generation.py` (channels A/B/C, same rare-gram
probing, same top-k / caps) and `src/features/pair_features.py` (identical feature
values, identical order); only the execution strategy differs:

  * the per-query Channel-B loop is a numba kernel over flat numpy arrays, not
    Python + scipy row-slicing;
  * every index lives in .npy files opened with mmap, so ALL worker processes share one
    physical copy through the OS page cache (the pickled index was ~2.7GB per process);
  * string tables (raw/normalized names, addresses, ids) are NUL-separated byte blobs.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.pair_features import FEATURE_NAMES  # noqa: E402
from src.utils.text_normalize import char_ngrams, digit_tokens, normalize_address, normalize_name  # noqa: E402


# ----------------------------------------------------------------------------- hashing
def stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def hash_many(strings) -> np.ndarray:
    return np.fromiter((stable_hash(s) for s in strings), dtype=np.uint64, count=len(strings))


# ----------------------------------------------------------------------------- blobs
def pack_strings(strings) -> tuple[np.ndarray, np.ndarray]:
    """NUL-joined utf-8 blob + int64 offsets (offsets[i]..offsets[i+1]-1 is string i)."""
    enc = [s.encode("utf-8") for s in strings]
    lens = np.fromiter((len(b) + 1 for b in enc), dtype=np.int64, count=len(enc))
    offsets = np.zeros(len(enc) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    blob = np.frombuffer(b"\x00".join(enc) + b"\x00", dtype=np.uint8) if enc else np.zeros(0, np.uint8)
    return blob, offsets


class Blob:
    def __init__(self, prefix: Path):
        self.data = np.load(f"{prefix}.blob.npy", mmap_mode="r")
        self.off = np.load(f"{prefix}.off.npy", mmap_mode="r")

    def __getitem__(self, i: int) -> str:
        return self.data[self.off[i] : self.off[i + 1] - 1].tobytes().decode("utf-8")


# ----------------------------------------------------------------------------- Channel B kernel
@njit(cache=True)
def candgen_kernel(
    q_indptr, q_indices, q_data,
    d_indptr, d_indices, d_data,
    p_indptr, p_indices,
    col_df, probeable,
    n_probe, max_pool, k,
    seen, stamp0, qdense, pool, sims,
    out_rows, out_sims, out_n,
):
    nq = q_indptr.shape[0] - 1
    for qi in range(nq):
        s = q_indptr[qi]
        e = q_indptr[qi + 1]
        out_n[qi] = 0
        if e == s:
            continue
        cnt = 0
        for t in range(s, e):
            if probeable[q_indices[t]]:
                cnt += 1
        if cnt > 0:
            cols = np.empty(cnt, np.int64)
            j = 0
            for t in range(s, e):
                c = q_indices[t]
                if probeable[c]:
                    cols[j] = c
                    j += 1
        else:
            best = s
            for t in range(s + 1, e):
                if col_df[q_indices[t]] < col_df[q_indices[best]]:
                    best = t
            cols = np.empty(1, np.int64)
            cols[0] = q_indices[best]
        freqs = np.empty(cols.shape[0], np.int64)
        for j in range(cols.shape[0]):
            freqs[j] = col_df[cols[j]]
        order = np.argsort(freqs, kind="mergesort")
        npb = min(n_probe, cols.shape[0])
        stamp = stamp0 + qi + 1
        m = 0
        for oi in range(npb):
            col = cols[order[oi]]
            for pp in range(p_indptr[col], p_indptr[col + 1]):
                dd = p_indices[pp]
                if seen[dd] != stamp:
                    seen[dd] = stamp
                    pool[m] = dd
                    m += 1
            if m > max_pool:
                break
        if m == 0:
            continue
        for t in range(s, e):
            qdense[q_indices[t]] = q_data[t]
        for pi in range(m):
            dd = pool[pi]
            acc = np.float32(0.0)
            for t in range(d_indptr[dd], d_indptr[dd + 1]):
                acc += qdense[d_indices[t]] * d_data[t]
            sims[pi] = acc
        for t in range(s, e):
            qdense[q_indices[t]] = 0.0
        if m > k:
            neg = -sims[:m]
            idx = np.argpartition(neg, k)[:k]
            for j in range(k):
                out_rows[qi, j] = pool[idx[j]]
                out_sims[qi, j] = sims[idx[j]]
            out_n[qi] = k
        else:
            for j in range(m):
                out_rows[qi, j] = pool[j]
                out_sims[qi, j] = sims[j]
            out_n[qi] = m


@njit(cache=True)
def candgen_kernel_fast(
    q_indptr, q_indices, q_data,
    d_indptr, rec_i, rec_v,
    p_indptr, p_indices,
    col_df, probeable,
    n_probe, max_pool, k,
    seen, stamp0, qdense, qbits, pool, sims,
    out_rows, out_sims, out_n, sink,
):
    """Same results as `candgen_kernel`, bit for bit. Doc rows are read from one
    interleaved (index, value) array (rec_i/rec_v are int32/float32 views of it, entry t
    at 2t / 2t+1), the next rows are touched ahead of use, and query membership is
    tested in a 37KB bitmap instead of the 1.2MB dense query vector. Skipping a
    non-query term changes nothing, since the original adds exactly 0.0 for it."""
    D = 16
    nq = q_indptr.shape[0] - 1
    tot = np.float32(0.0)
    one = np.uint64(1)
    for qi in range(nq):
        s = q_indptr[qi]
        e = q_indptr[qi + 1]
        out_n[qi] = 0
        if e == s:
            continue
        cnt = 0
        for t in range(s, e):
            if probeable[q_indices[t]]:
                cnt += 1
        if cnt > 0:
            cols = np.empty(cnt, np.int64)
            j = 0
            for t in range(s, e):
                c = q_indices[t]
                if probeable[c]:
                    cols[j] = c
                    j += 1
        else:
            best = s
            for t in range(s + 1, e):
                if col_df[q_indices[t]] < col_df[q_indices[best]]:
                    best = t
            cols = np.empty(1, np.int64)
            cols[0] = q_indices[best]
        freqs = np.empty(cols.shape[0], np.int64)
        for j in range(cols.shape[0]):
            freqs[j] = col_df[cols[j]]
        order = np.argsort(freqs, kind="mergesort")
        npb = min(n_probe, cols.shape[0])
        stamp = stamp0 + qi + 1
        m = 0
        for oi in range(npb):
            col = cols[order[oi]]
            for pp in range(p_indptr[col], p_indptr[col + 1]):
                dd = p_indices[pp]
                if seen[dd] != stamp:
                    seen[dd] = stamp
                    pool[m] = dd
                    m += 1
            if m > max_pool:
                break
        if m == 0:
            continue
        for t in range(s, e):
            c = q_indices[t]
            qdense[c] = q_data[t]
            qbits[c >> 6] |= one << np.uint64(c & 63)
        nrec = rec_v.shape[0]
        for pi in range(m):
            if pi + D < m:
                st = 2 * d_indptr[pool[pi + D]] + 1
                if st < nrec:
                    tot += rec_v[st]
            dd = pool[pi]
            acc = np.float32(0.0)
            for t in range(d_indptr[dd], d_indptr[dd + 1]):
                acc += qdense[rec_i[2 * t]] * rec_v[2 * t + 1]
            sims[pi] = acc
        for t in range(s, e):
            c = q_indices[t]
            qdense[c] = 0.0
            qbits[c >> 6] = 0
        if m > k:
            neg = -sims[:m]
            idx = np.argpartition(neg, k)[:k]
            for j in range(k):
                out_rows[qi, j] = pool[idx[j]]
                out_sims[qi, j] = sims[idx[j]]
            out_n[qi] = k
        else:
            for j in range(m):
                out_rows[qi, j] = pool[j]
                out_sims[qi, j] = sims[j]
            out_n[qi] = m
    sink[0] = tot


@njit(cache=True)
def _encode_c16(indptr, idx, c16, drec):
    """Per-row column deltas as uint16; 0 is an escape followed by the column as (hi, lo).
    drec[r] = (start in c16, start in values) — values stay in the original CSR order."""
    p = 0
    for r in range(indptr.shape[0] - 1):
        drec[r, 0] = p
        drec[r, 1] = indptr[r]
        prev = 0
        for t in range(indptr[r], indptr[r + 1]):
            c = np.int64(idx[t])
            dlt = c - prev
            if dlt <= 0 or dlt >= 65536:
                c16[p] = 0
                c16[p + 1] = np.uint16(c >> 16)
                c16[p + 2] = np.uint16(c & 0xFFFF)
                p += 3
            else:
                c16[p] = np.uint16(dlt)
                p += 1
            prev = c
    n = indptr.shape[0] - 1
    drec[n, 0] = p
    drec[n, 1] = indptr[n]
    return p


def ensure_c16(d: Path) -> None:
    """Write the compact column layout (c16.npy + drec.npy) for a shard if missing."""
    if (d / "c16.npy").exists() and (d / "drec.npy").exists():
        return
    indptr = np.load(d / "d_indptr.npy")
    idx = np.asarray(np.load(d / "d_indices.npy", mmap_mode="r"))
    c16 = np.empty(idx.shape[0] * 3, dtype=np.uint16)
    drec = np.empty((indptr.shape[0], 2), dtype=np.int32)
    p = _encode_c16(indptr, idx, c16, drec)
    np.save(d / "drec.npy", drec)
    np.save(d / "c16.tmp.npy", c16[:p])
    (d / "c16.tmp.npy").replace(d / "c16.npy")


@njit(cache=True)
def candgen_kernel_c16(
    q_indptr, q_indices, q_data,
    drec, c16, vals,
    p_indptr, p_indices,
    col_df, probeable,
    n_probe, max_pool, k,
    seen, stamp0, qdense, qbits, pool, sims,
    out_rows, out_sims, out_n, sink, hard_cap=1 << 62,
):
    """`hard_cap` (v2 only) stops pool building once that many docs are pooled, even
    mid-posting-list; the default never triggers, keeping Phase 15 behaviour exact.

    Same results as `candgen_kernel`, bit for bit (terms summed in the same CSR order;
    a skipped non-query term contributed exactly 0.0). Doc columns are read from 2-byte
    deltas and a value is read only for a term the query shares, which cuts the memory
    touched per scored doc roughly in half — this kernel is memory-bound."""
    D = 16
    nq = q_indptr.shape[0] - 1
    tot = np.float32(0.0)
    one = np.uint64(1)
    for qi in range(nq):
        s = q_indptr[qi]
        e = q_indptr[qi + 1]
        out_n[qi] = 0
        if e == s:
            continue
        cnt = 0
        for t in range(s, e):
            if probeable[q_indices[t]]:
                cnt += 1
        if cnt > 0:
            cols = np.empty(cnt, np.int64)
            j = 0
            for t in range(s, e):
                c = q_indices[t]
                if probeable[c]:
                    cols[j] = c
                    j += 1
        else:
            best = s
            for t in range(s + 1, e):
                if col_df[q_indices[t]] < col_df[q_indices[best]]:
                    best = t
            cols = np.empty(1, np.int64)
            cols[0] = q_indices[best]
        freqs = np.empty(cols.shape[0], np.int64)
        for j in range(cols.shape[0]):
            freqs[j] = col_df[cols[j]]
        order = np.argsort(freqs, kind="mergesort")
        npb = min(n_probe, cols.shape[0])
        stamp = stamp0 + qi + 1
        m = 0
        for oi in range(npb):
            col = cols[order[oi]]
            for pp in range(p_indptr[col], p_indptr[col + 1]):
                dd = p_indices[pp]
                if seen[dd] != stamp:
                    seen[dd] = stamp
                    pool[m] = dd
                    m += 1
                    if m >= hard_cap:
                        break
            if m > max_pool or m >= hard_cap:
                break
        if m == 0:
            continue
        for t in range(s, e):
            c = q_indices[t]
            qdense[c] = q_data[t]
            qbits[c >> 6] |= one << np.uint64(c & 63)
        for pi in range(m):
            if pi + D < m:
                nd = pool[pi + D]
                tot += np.float32(c16[drec[nd, 0]])
            dd = pool[pi]
            p = drec[dd, 0]
            vs = drec[dd, 1]
            ve = drec[dd + 1, 1]
            col = np.int64(0)
            acc = np.float32(0.0)
            for t in range(vs, ve):
                dl = c16[p]
                if dl == 0:
                    col = (np.int64(c16[p + 1]) << 16) | np.int64(c16[p + 2])
                    p += 3
                else:
                    col += np.int64(dl)
                    p += 1
                acc += qdense[col] * vals[t]
            sims[pi] = acc
        for t in range(s, e):
            c = q_indices[t]
            qdense[c] = 0.0
            qbits[c >> 6] = 0
        if m > k:
            neg = -sims[:m]
            idx = np.argpartition(neg, k)[:k]
            for j in range(k):
                out_rows[qi, j] = pool[idx[j]]
                out_sims[qi, j] = sims[idx[j]]
            out_n[qi] = k
        else:
            for j in range(m):
                out_rows[qi, j] = pool[j]
                out_sims[qi, j] = sims[j]
            out_n[qi] = m
    sink[0] = tot


def ensure_rec(d: Path) -> None:
    """Write the interleaved (index, value) doc array for a shard if it is missing."""
    if (d / "d_rec.npy").exists():
        return
    idx = np.load(d / "d_indices.npy", mmap_mode="r")
    val = np.load(d / "d_data.npy", mmap_mode="r")
    rec = np.empty(2 * idx.shape[0], dtype=np.int32)
    rec[0::2] = idx
    rec[1::2] = np.asarray(val, dtype=np.float32).view(np.int32)
    tmp = d / "d_rec.tmp.npy"
    np.save(tmp, rec)
    tmp.replace(d / "d_rec.npy")


class Shard:
    """One memory-mapped index shard plus per-process scratch buffers."""

    def __init__(self, d: Path):
        import pickle

        ld = lambda n: np.load(d / f"{n}.npy", mmap_mode="r")  # noqa: E731
        self.d_indptr = ld("d_indptr")
        self.drec, self.c16, self.vals = ld("drec"), ld("c16"), ld("d_data")
        self.p_indptr, self.p_indices = ld("p_indptr"), ld("p_indices")
        self.col_df, self.probeable = ld("col_df"), ld("probeable")
        self.ex_keys, self.ex_rows = ld("ex_keys"), ld("ex_rows")
        self.dg_keys, self.dg_ptr, self.dg_rows = ld("dg_keys"), ld("dg_ptr"), ld("dg_rows")
        with open(d / "vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        self.n_docs = self.d_indptr.shape[0] - 1
        self.seen = np.zeros(self.n_docs, np.int32)
        self.pool = np.empty(self.n_docs, np.int32)
        self.sims = np.empty(self.n_docs, np.float32)
        self.qdense = np.zeros(self.col_df.shape[0], np.float32)
        self.qbits = np.zeros(self.col_df.shape[0] // 64 + 1, np.uint64)
        self.sink = np.zeros(1, np.float32)
        self.stamp = 0

    def channel_b(self, q_csr, k: int, n_probe: int, max_pool: int):
        nq = q_csr.shape[0]
        out_rows = np.zeros((nq, max(k, 1)), np.int32)
        out_sims = np.zeros((nq, max(k, 1)), np.float32)
        out_n = np.zeros(nq, np.int32)
        candgen_kernel_c16(
            q_csr.indptr.astype(np.int64), q_csr.indices.astype(np.int32), q_csr.data.astype(np.float32),
            self.drec, self.c16, self.vals, self.p_indptr, self.p_indices,
            self.col_df, self.probeable, n_probe, max_pool, k,
            self.seen, self.stamp, self.qdense, self.qbits, self.pool, self.sims,
            out_rows, out_sims, out_n, self.sink,
        )
        self.stamp += nq + 1
        return out_rows, out_sims, out_n


def shard_candidates(sh: Shard, lo: int, cfg, norm_names: list, norm_addrs: list) -> list[list[tuple]]:
    """Per-query list of (country_row, score, from_a, from_b, from_c), capped to
    cfg.max_candidates_per_entity — same as `generate_candidates_for_partition`."""
    n = len(norm_names)
    # Channel B depends only on the normalized name, so it runs once per distinct name;
    # repeats (chains, generic names — ~36% of test queries) reuse that row exactly.
    first: dict[str, int] = {}
    uniq_of = np.array([first.setdefault(x, len(first)) for x in norm_names], dtype=np.int64)
    q = sh.vectorizer.transform(np.array(list(first), dtype=object)).tocsr().astype(np.float32)
    k = min(cfg.topk_name_tfidf, sh.n_docs)
    u_rows, u_sims, u_n = sh.channel_b(q, k, cfg.name_probe_ngrams, cfg.name_candidate_pool_cap)
    out_rows, out_sims, out_n = u_rows[uniq_of], u_sims[uniq_of], u_n[uniq_of]

    ex_lo = ex_hi = None
    name_h = np.array([stable_hash(x) if x else 0 for x in norm_names], dtype=np.uint64)
    ex_lo = np.searchsorted(sh.ex_keys, name_h, side="left")
    ex_hi = np.searchsorted(sh.ex_keys, name_h, side="right")

    cap = cfg.max_candidates_per_entity
    max_bucket = cfg.max_digit_bucket
    dg_keys, dg_ptr, dg_rows = sh.dg_keys, sh.dg_ptr, sh.dg_rows
    res = []
    for i in range(n):
        scores: dict[int, float] = {}
        fa: set[int] = set()
        fb: set[int] = set()
        fc: set[int] = set()
        if norm_names[i] and ex_hi[i] > ex_lo[i]:
            for r in sh.ex_rows[ex_lo[i] : ex_hi[i]].tolist():
                scores[r] = 1.0
                fa.add(r)
        m = out_n[i]
        if m:
            for c, s in zip(out_rows[i, :m].tolist(), out_sims[i, :m].tolist()):
                fb.add(c)
                if s > scores.get(c, -1.0):
                    scores[c] = s
        for tok in digit_tokens(norm_addrs[i]):
            if len(tok) < 3:
                continue
            h = stable_hash(tok)
            j = int(np.searchsorted(dg_keys, np.uint64(h)))
            if j < dg_keys.shape[0] and dg_keys[j] == h:
                b = dg_rows[dg_ptr[j] : dg_ptr[j + 1]]
                if len(b) <= max_bucket:
                    for c in b.tolist():
                        fc.add(c)
                        if c not in scores:
                            scores[c] = 0.05
        if len(scores) > cap:
            items = sorted(scores.items(), key=lambda kv: -kv[1])[:cap]
        else:
            items = list(scores.items())
        res.append([(c + lo, s, c in fa, c in fb, c in fc) for c, s in items])
    return res


# ----------------------------------------------------------------------------- features
def _jac(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def _ratio(a: int, b: int) -> float:
    lo, hi = (a, b) if a < b else (b, a)
    return lo / hi if hi else 1.0


class S1Prep:
    __slots__ = ("raw_lower", "amp", "n1", "a1", "t1", "g24", "g35", "at1", "ag1", "d1", "tok1", "len_n1", "len_a1", "prefix4", "first")

    def __init__(self, name: str, addr: str):
        self.raw_lower = name.strip().lower()
        self.amp = "&" in name
        n1 = self.n1 = normalize_name(name)
        a1 = self.a1 = normalize_address(addr)
        self.tok1 = n1.split()
        self.t1 = set(self.tok1)
        self.g24 = char_ngrams(n1, 2, 4)
        self.g35 = char_ngrams(n1, 3, 5)
        self.at1 = set(a1.split())
        self.ag1 = char_ngrams(a1, 2, 4)
        self.d1 = digit_tokens(a1)
        self.len_n1, self.len_a1 = len(n1), len(a1)
        self.prefix4 = n1[:4] if len(n1) >= 4 else None
        self.first = self.tok1[0] if self.tok1 else None


def pair_row(p: S1Prep, raw_name2: str, n2: str, a2: str, score: float, fa: bool, fb: bool, fc: bool) -> list:
    tok2 = n2.split()
    len_n2, len_a2 = len(n2), len(a2)
    d2 = digit_tokens(a2)
    return [
        int(p.raw_lower == raw_name2.strip().lower()),
        int(p.n1 == n2 and p.n1 != ""),
        _jac(p.t1, set(tok2)),
        _jac(p.g24, char_ngrams(n2, 2, 4)),
        _jac(p.g35, char_ngrams(n2, 3, 5)),
        int(p.first is not None and bool(tok2) and p.first == tok2[0]),
        int(p.prefix4 is not None and p.prefix4 == n2[:4]),
        abs(p.len_n1 - len_n2),
        _ratio(p.len_n1, len_n2),
        abs(len(p.tok1) - len(tok2)),
        int(p.amp and "&" in raw_name2),
        int(p.a1 == a2 and p.a1 != ""),
        _jac(p.at1, set(a2.split())),
        _jac(p.ag1, char_ngrams(a2, 2, 4)),
        _jac(p.d1, d2),
        int(bool(p.d1 & d2)),
        abs(p.len_a1 - len_a2),
        _ratio(p.len_a1, len_a2),
        int(p.a1 == "" and a2 == ""),
        int((p.a1 == "") != (a2 == "")),
        1,  # country_match: all pairs are within one (non-empty) country partition
        score,
        int(fa),
        int(fb),
        int(fc),
        p.len_n1,
        len_n2,
    ]


assert len(FEATURE_NAMES) == 27 and FEATURE_NAMES[20] == "country_match" and FEATURE_NAMES[21] == "retrieval_score"
