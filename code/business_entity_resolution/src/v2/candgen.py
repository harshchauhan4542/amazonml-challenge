"""v2 candidate generation: three retrieval channels + exact name-key match, union scored
on all three fields.

Channels (per S1 query, over the whole country index):
  N  top-k by cosine on name-key char n-grams          (rarest-gram probing, Phase 15 kernel)
  S  top-k by cosine on name-skeleton char n-grams     (transliterated / phonetic names)
  A  top-k by cosine on address-key words              (junk / heavily perturbed names)
  X  exact name-key match
The union is then re-scored on all three fields so ranking can use name AND address.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

from src.inference.fastcore import candgen_kernel_c16, stable_hash  # noqa: E402
from src.v2.normalize import addr_key, name_key, name_skel  # noqa: E402

FIELD_NAMES = ("name", "skel", "addr")
DEFAULT_K = {"name": 30, "skel": 20, "addr": 30}
N_PROBE = 25
POOL_CAP = 4000
HARD_CAP = 1 << 62  # disabled: a 4000-doc cap cost 0.004 ceiling F0.5 (truncation drops true matches)
EXACT_CAP = 200


@njit(cache=True)
def score_rows(q_indptr, q_indices, q_data, pq_ptr, rows, drec, c16, vals, qdense, out):
    """out[p] = cosine(query q, doc rows[p]) for p in pq_ptr[q]..pq_ptr[q+1]."""
    nq = q_indptr.shape[0] - 1
    for q in range(nq):
        s = q_indptr[q]
        e = q_indptr[q + 1]
        for t in range(s, e):
            qdense[q_indices[t]] = q_data[t]
        for p in range(pq_ptr[q], pq_ptr[q + 1]):
            dd = rows[p]
            ptr = drec[dd, 0]
            col = np.int64(0)
            acc = np.float32(0.0)
            for t in range(drec[dd, 1], drec[dd + 1, 1]):
                dl = c16[ptr]
                if dl == 0:
                    col = (np.int64(c16[ptr + 1]) << 16) | np.int64(c16[ptr + 2])
                    ptr += 3
                else:
                    col += np.int64(dl)
                    ptr += 1
                acc += qdense[col] * vals[t]
            out[p] = acc
        for t in range(s, e):
            qdense[q_indices[t]] = 0.0


class Field:
    def __init__(self, d: Path):
        ld = lambda n: np.load(d / f"{n}.npy", mmap_mode="r")  # noqa: E731
        self.drec, self.c16, self.vals = ld("drec"), ld("c16"), ld("vals")
        self.p_indptr, self.p_indices = ld("p_indptr"), ld("p_indices")
        self.col_df, self.probeable = ld("col_df"), ld("probeable")
        with open(d / "vectorizer.pkl", "rb") as f:
            self.vec = pickle.load(f)
        self.n_docs = self.drec.shape[0] - 1
        self.seen = np.zeros(self.n_docs, np.int32)
        self.pool = np.empty(self.n_docs, np.int32)
        self.sims = np.empty(self.n_docs, np.float32)
        self.qdense = np.zeros(self.col_df.shape[0], np.float32)
        self.qbits = np.zeros(self.col_df.shape[0] // 64 + 1, np.uint64)
        self.sink = np.zeros(1, np.float32)
        self.stamp = 0

    def query(self, texts):
        q = self.vec.transform(texts).tocsr().astype(np.float32)
        q.sort_indices()
        return q

    def topk(self, q, k: int):
        nq = q.shape[0]
        k = min(k, self.n_docs)
        rows = np.zeros((nq, max(k, 1)), np.int32)
        sims = np.zeros((nq, max(k, 1)), np.float32)
        n = np.zeros(nq, np.int32)
        if self.stamp > 2_000_000_000:
            self.seen[:] = 0
            self.stamp = 0
        candgen_kernel_c16(
            q.indptr.astype(np.int64), q.indices.astype(np.int32), q.data.astype(np.float32),
            self.drec, self.c16, self.vals, self.p_indptr, self.p_indices,
            self.col_df, self.probeable, N_PROBE, POOL_CAP, k,
            self.seen, self.stamp, self.qdense, self.qbits, self.pool, self.sims, rows, sims, n, self.sink, HARD_CAP,
        )
        self.stamp += nq + 1
        return rows, sims, n

    def score(self, q, pq_ptr, rows):
        out = np.zeros(rows.shape[0], np.float32)
        score_rows(q.indptr.astype(np.int64), q.indices.astype(np.int32), q.data.astype(np.float32),
                   pq_ptr, rows, self.drec, self.c16, self.vals, self.qdense, out)
        return out


class CountryIndex:
    def __init__(self, cdir: Path):
        from src.v2.index import load_profile
        from src.v2.normalize import set_country_profile

        self.cdir = cdir
        # Per-process normalization profile of this country (learned legal forms for a
        # country without training labels; empty for training countries).
        self.profile = load_profile(Path(cdir))
        set_country_profile(self.profile)
        self.fields = {f: Field(cdir / f) for f in FIELD_NAMES}
        self.ex_keys = np.load(cdir / "ex_keys.npy", mmap_mode="r")
        self.ex_rows = np.load(cdir / "ex_rows.npy", mmap_mode="r")
        self.blobs = {
            p: (np.load(cdir / f"{p}.blob.npy", mmap_mode="r"), np.load(cdir / f"{p}.off.npy", mmap_mode="r"))
            for p in ("ids", "raw_names", "raw_addrs", "name_key", "skel", "addr_key", "nums")
            if (cdir / f"{p}.off.npy").exists()
        }

    def text(self, blob: str, r: int) -> str:
        b, off = self.blobs[blob]
        return b[off[r] : off[r + 1] - 1].tobytes().decode("utf-8")

    def entity_id(self, r: int) -> str:
        return self.text("ids", r)


def _retrieve(ix: CountryIndex, texts: dict, k: dict, cache: dict | None = None):
    """Top-k per field for each position of `texts[field]` (identical texts computed once).

    `cache` maps (field, text) -> (rows, sims) sorted by descending sim; a text already
    retrieved with k >= the requested k (round 1 before round-2 seed expansion, whose
    seeds often share the query's exact text) is served from it instead of re-searched."""
    queries, hits = {}, {}
    for f in FIELD_NAMES:
        uniq: dict[str, int] = {}
        inv = np.array([uniq.setdefault(t, len(uniq)) for t in texts[f]], dtype=np.int64)
        fld = ix.fields[f]
        ulist = list(uniq)
        q_u = fld.query(ulist)
        queries[f] = q_u[inv]
        kf = k.get(f, 0)
        nq = len(texts[f])
        if kf <= 0:
            hits[f] = (np.zeros((nq, 1), np.int32), np.zeros(nq, np.int32))
            continue
        rows_u = np.zeros((len(ulist), kf), np.int32)
        n_u = np.zeros(len(ulist), np.int32)
        todo = [i for i, t in enumerate(ulist) if cache is None or (f, t) not in cache]
        if todo:
            r, s, n = fld.topk(q_u[todo], kf)
            for j, i in enumerate(todo):
                o = np.argsort(-s[j, : n[j]], kind="stable")
                rr, ss = r[j, o], s[j, o]
                rows_u[i, : n[j]] = rr
                n_u[i] = n[j]
                if cache is not None:
                    cache[(f, ulist[i])] = (rr, ss)
        if cache is not None:
            for i, t in enumerate(ulist):
                if n_u[i] == 0 and (f, t) in cache:
                    rr = cache[(f, t)][0][:kf]
                    rows_u[i, : len(rr)] = rr
                    n_u[i] = len(rr)
        hits[f] = (rows_u[inv], n_u[inv])
    return queries, hits


def _flatten(cands: list[dict]):
    ptr = np.zeros(len(cands) + 1, dtype=np.int64)
    np.cumsum([len(c) for c in cands], out=ptr[1:])
    rows = np.fromiter((r for c in cands for r in c), dtype=np.int64, count=int(ptr[-1]))
    chan = np.fromiter((b for c in cands for b in c.values()), dtype=np.uint8, count=int(ptr[-1]))
    return ptr, rows, chan


def _score(ix: CountryIndex, queries: dict, ptr, rows):
    if not len(rows):
        return np.zeros((3, 0), np.float32)
    return np.stack([ix.fields[f].score(queries[f], ptr, rows) for f in FIELD_NAMES])


DEFAULT_EXPAND = {"seeds": 2, "min_score": 1.2, "k": {"name": 20, "skel": 10, "addr": 20}}


def generate(ix: CountryIndex, names: list[str], addrs: list[str], k: dict | None = None, expand: dict | None = None):
    """Returns (pq_ptr, rows, sims[6, P], chan[P]) — union candidates per query.

    sims[0:3] = (name, skel, addr) cosine to the S1 query; sims[3:6] = the same against
    the query's best "seed" (its top round-1 candidate by max(name,skel)+addr, if that
    score >= min_score; zeros otherwise).
    chan bit0 = N, bit1 = S, bit2 = A, bit3 = X(exact), bit4 = found by seed expansion.

    Expansion exists because S2/S3 hold several perturbed copies of each business and
    94% of true matches missed by round 1 belong to an entity where another copy WAS
    found: a copy is usually far closer to another copy (same script, same address
    format) than to the S1 record.
    """
    k = k or DEFAULT_K
    nq = len(names)
    nk = [name_key(x) for x in names]
    texts = {"name": nk, "skel": [name_skel(x) for x in nk], "addr": [addr_key(x) for x in addrs]}
    cache: dict = {}
    queries, hits = _retrieve(ix, texts, k, cache)
    h = np.array([stable_hash(x) if x else 0 for x in nk], dtype=np.uint64)
    lo = np.searchsorted(ix.ex_keys, h, side="left")
    hi = np.minimum(np.searchsorted(ix.ex_keys, h, side="right"), lo + EXACT_CAP)

    cands: list[dict] = []
    for i in range(nq):
        cand: dict[int, int] = {}
        for bit, f in enumerate(FIELD_NAMES):
            r, n = hits[f]
            for c in r[i, : n[i]].tolist():
                cand[c] = cand.get(c, 0) | (1 << bit)
        if h[i] and hi[i] > lo[i]:
            for c in ix.ex_rows[lo[i] : hi[i]].tolist():
                cand[c] = cand.get(c, 0) | 8
        cands.append(cand)

    seed1 = np.full(nq, -1, dtype=np.int64)
    if expand:
        ptr, rows, _ = _flatten(cands)
        s = _score(ix, queries, ptr, rows)
        comb = np.maximum(s[0], s[1]) + s[2]
        seed_q, seed_rows = [], []
        for i in range(nq):
            a, b = ptr[i], ptr[i + 1]
            if b == a:
                continue
            order = np.argsort(-comb[a:b], kind="stable")[: expand["seeds"]]
            for j, o in enumerate(order.tolist()):
                if comb[a + o] < expand["min_score"]:
                    break
                seed_q.append(i)
                seed_rows.append(int(rows[a + o]))
                if j == 0:
                    seed1[i] = rows[a + o]
        if seed_rows:
            st = {"name": [ix.text("name_key", r) for r in seed_rows], "skel": [ix.text("skel", r) for r in seed_rows],
                  "addr": [ix.text("addr_key", r) for r in seed_rows]}
            _q2, hits2 = _retrieve(ix, st, expand["k"], cache)
            for j, i in enumerate(seed_q):
                cand = cands[i]
                for f in FIELD_NAMES:
                    r, n = hits2[f]
                    for c in r[j, : n[j]].tolist():
                        cand[c] = cand.get(c, 0) | 16

    pq_ptr, rows, chan = _flatten(cands)
    sims = np.zeros((6, len(rows)), np.float32)
    sims[0:3] = _score(ix, queries, pq_ptr, rows)
    if (seed1 >= 0).any():
        st = {"name": [ix.text("name_key", r) if r >= 0 else "" for r in seed1.tolist()],
              "skel": [ix.text("skel", r) if r >= 0 else "" for r in seed1.tolist()],
              "addr": [ix.text("addr_key", r) if r >= 0 else "" for r in seed1.tolist()]}
        sq = {f: ix.fields[f].query(st[f]) for f in FIELD_NAMES}
        sims[3:6] = _score(ix, sq, pq_ptr, rows)
    return pq_ptr, rows, sims, chan
