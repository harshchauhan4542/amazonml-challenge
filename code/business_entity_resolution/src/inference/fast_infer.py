"""Fast end-to-end inference: parallel index build (cached to mmap-able .npy) +
parallel candidate-generation / feature / LightGBM scoring workers.

Same outputs contract as `generate_submission.py` (candidate_pairs.tsv +
matching_results.tsv, one row per S1 entity), same model, threshold, blocking config
and features. Usage (from code/business_entity_resolution):

    python src/inference/fast_infer.py --source-dir ../../dataset/test --out-dir ../../output
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Must precede the numpy/scipy imports. Each process is single-threaded by design, but
# SciPy's bundled OpenBLAS otherwise commits buffers for every hardware thread on load
# (~580MB per process here) — with 14 workers that alone exceeded physical RAM and the
# run stalled in paging at ~57% CPU.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.inference.fastcore import Shard, ensure_c16, pack_strings, shard_candidates, stable_hash  # noqa: E402
from src.inference.fastfeat import features_kernel, format_ids, gbm_predict_fast, load_gbm  # noqa: E402
from src.utils.config import ARTIFACTS_DIR, OUTPUT_DIR, BlockingConfig  # noqa: E402
from src.utils.text_normalize import digit_tokens, normalize_address, normalize_name  # noqa: E402

CFG = BlockingConfig()
TASK_QUERIES = 2000
BUILD_CHUNK = 100_000
TAB, NL = b"\t", b"\n"


def log(msg: str, t0: float) -> None:
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)


def shard_bounds(n: int) -> list[tuple[int, int]]:
    n_shards = max(1, -(-n // CFG.max_shard_docs))
    edges = np.linspace(0, n, n_shards + 1, dtype=int)  # identical to the original pipeline
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_shards)]


# ============================================================================ build (worker side)
def _norm_chunk(args):
    names, addrs, row0 = args
    nn = [normalize_name(x) for x in names]
    na = [normalize_address(x) for x in addrs]
    name_h = np.array([stable_hash(x) if x else 0 for x in nn], dtype=np.uint64)
    raw_h = np.array([stable_hash(x.strip().lower()) for x in names], dtype=np.uint64)
    amp = np.array(["&" in x for x in names], dtype=np.uint8)
    dg_h, dg_r = [], []
    dgt_cnt, dgt_h = [], []
    for i, a in enumerate(na):
        toks = digit_tokens(a)
        dgt_cnt.append(len(toks))
        for tok in toks:
            h = stable_hash(tok)
            dgt_h.append(h)
            if len(tok) >= 3:
                dg_h.append(h)
                dg_r.append(row0 + i)
    return (nn, na, name_h, np.array(dg_h, dtype=np.uint64), np.array(dg_r, dtype=np.int64),
            raw_h, amp, np.array(dgt_cnt, dtype=np.int64), np.array(dgt_h, dtype=np.uint64))


def _normalize_names(names):
    return [normalize_name(x) for x in names]


_RUNTIME_SKIP = {"d_indices.npy", "d_rec.npy", "d_indptr.npy"}  # not read at inference time


def _prewarm(cdir: Path) -> None:
    """Read a country's index files once, sequentially, so the OS page cache holds them
    before workers start. Otherwise workers fault the mmapped pages in one random 4KB
    read at a time, which left them waiting on disk for the first minutes of a country."""
    buf = bytearray(64 << 20)
    for f in sorted(cdir.rglob("*.npy")):
        if f.name in _RUNTIME_SKIP:
            continue
        with open(f, "rb", buffering=0) as fh:
            while fh.readinto(buf):
                pass


def _fit_vectorizer(norm_names_sample):
    from sklearn.feature_extraction.text import TfidfVectorizer

    v = TfidfVectorizer(
        analyzer="char_wb", ngram_range=CFG.name_ngram_range, max_features=CFG.name_max_features,
        sublinear_tf=True, min_df=CFG.name_min_df, max_df=CFG.max_df, dtype=np.float32,
    )
    v.fit(norm_names_sample)
    return v


def _transform_chunk(args):
    vec, names = args
    m = vec.transform(np.array(names, dtype=object)).tocsr()
    return m.data, m.indices, m.indptr


# ============================================================================ build (main side)
def build_country(country: str, ids, names, addrs, cdir: Path, pool: ProcessPoolExecutor, t0: float) -> None:
    import scipy.sparse as sp

    cdir.mkdir(parents=True, exist_ok=True)
    n = len(ids)
    log(f"[build {country}] {n} S2/S3 records", t0)

    chunks = [(names[i : i + BUILD_CHUNK].tolist(), addrs[i : i + BUILD_CHUNK].tolist(), i) for i in range(0, n, BUILD_CHUNK)]
    parts = list(pool.map(_norm_chunk, chunks))
    norm_names = [x for p in parts for x in p[0]]
    norm_addrs = [x for p in parts for x in p[1]]
    name_h = np.concatenate([p[2] for p in parts])
    dg_h = np.concatenate([p[3] for p in parts])
    dg_r = np.concatenate([p[4] for p in parts])
    np.save(cdir / "raw_h.npy", np.concatenate([p[5] for p in parts]))
    np.save(cdir / "amp.npy", np.concatenate([p[6] for p in parts]))
    dgt_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.concatenate([p[7] for p in parts]), out=dgt_ptr[1:])
    np.save(cdir / "dgt_ptr.npy", dgt_ptr)
    np.save(cdir / "dgt_h.npy", np.concatenate([p[8] for p in parts]))
    del parts, chunks
    log(f"[build {country}] normalized + hashed", t0)

    for prefix, strings in (("ids", ids.tolist()), ("raw_names", names.tolist()), ("norm_names", norm_names), ("norm_addrs", norm_addrs)):
        blob, off = pack_strings(strings)
        np.save(cdir / f"{prefix}.blob.npy", blob)
        np.save(cdir / f"{prefix}.off.npy", off)
    log(f"[build {country}] wrote text blobs", t0)

    bounds = shard_bounds(n)
    norm_arr = np.array(norm_names, dtype=object)
    # fit every shard's vocabulary concurrently (same sample rule as the original index)
    fit_futs = []
    for lo, hi in bounds:
        m = hi - lo
        fit_idx = np.random.default_rng(0).choice(m, size=min(CFG.tfidf_fit_sample_size, m), replace=False)
        fit_futs.append(pool.submit(_fit_vectorizer, norm_arr[lo:hi][fit_idx]))
    vecs = [f.result() for f in fit_futs]
    log(f"[build {country}] fitted {len(vecs)} vocabularies", t0)

    for si, ((lo, hi), vec) in enumerate(zip(bounds, vecs)):
        sd = cdir / f"shard{si}"
        sd.mkdir(exist_ok=True)
        m = hi - lo
        tr = list(pool.map(_transform_chunk, [(vec, norm_names[a : min(a + BUILD_CHUNK, hi)]) for a in range(lo, hi, BUILD_CHUNK)]))
        data = np.concatenate([t[0] for t in tr])
        indices = np.concatenate([t[1] for t in tr])
        counts = np.concatenate([np.diff(t[2]) for t in tr])
        indptr = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        del tr
        V = len(vec.vocabulary_)
        csr = sp.csr_matrix((data, indices, indptr), shape=(m, V))
        csc = csr.tocsc()
        col_df = np.diff(csc.indptr).astype(np.int64)
        np.save(sd / "d_data.npy", data.astype(np.float32))
        np.save(sd / "d_indices.npy", indices.astype(np.int32))
        np.save(sd / "d_indptr.npy", indptr)
        np.save(sd / "p_indices.npy", csc.indices.astype(np.int32))
        np.save(sd / "p_indptr.npy", csc.indptr.astype(np.int64))
        np.save(sd / "col_df.npy", col_df)
        np.save(sd / "probeable.npy", col_df <= CFG.max_posting_list_len)
        del csr, csc, data, indices

        # Channel A: exact normalized-name table sorted by (hash,row)
        valid = np.nonzero(name_h[lo:hi] != 0)[0]
        keys = name_h[lo:hi][valid]
        order = np.lexsort((valid, keys))
        np.save(sd / "ex_keys.npy", keys[order])
        np.save(sd / "ex_rows.npy", valid[order].astype(np.int32))

        # Channel C: digit-token buckets (<= max_digit_bucket only, as in the original)
        sel = (dg_r >= lo) & (dg_r < hi)
        h, r = dg_h[sel], (dg_r[sel] - lo)
        order = np.lexsort((r, h))
        h, r = h[order], r[order]
        uk, start, cnt = np.unique(h, return_index=True, return_counts=True)
        keep = cnt <= CFG.max_digit_bucket
        uk, start, cnt = uk[keep], start[keep], cnt[keep]
        rows = np.concatenate([r[s : s + c] for s, c in zip(start.tolist(), cnt.tolist())]) if len(uk) else np.zeros(0, np.int64)
        ptr = np.zeros(len(uk) + 1, dtype=np.int64)
        np.cumsum(cnt, out=ptr[1:])
        np.save(sd / "dg_keys.npy", uk)
        np.save(sd / "dg_ptr.npy", ptr)
        np.save(sd / "dg_rows.npy", rows.astype(np.int32))
        with open(sd / "vectorizer.pkl", "wb") as f:
            pickle.dump(vec, f, protocol=pickle.HIGHEST_PROTOCOL)
        log(f"[build {country}] shard {si} ({m} docs) saved", t0)
    (cdir / "READY").write_text(f"{n}:v2")


# ============================================================================ inference workers
_W: dict = {}


def _worker_state(cdir: str, bounds):
    st = _W.get(cdir)
    if st is None:
        _W.clear()  # only one country's mmaps resident at a time
        d = Path(cdir)
        ld = lambda n: np.load(d / f"{n}.npy", mmap_mode="r")  # noqa: E731
        st = {
            "shards": [Shard(d / f"shard{i}") for i in range(len(bounds))],
            "ids": (ld("ids.blob"), ld("ids.off")), "nn": (ld("norm_names.blob"), ld("norm_names.off")),
            "na": (ld("norm_addrs.blob"), ld("norm_addrs.off")),
            "raw_h": ld("raw_h"), "amp": ld("amp"), "dgt_ptr": ld("dgt_ptr"), "dgt_h": ld("dgt_h"),
        }
        st["max_id"] = int(np.diff(st["ids"][1]).max())
        _W[cdir] = st
    if "model" not in _W:
        _W["model"] = load_gbm(ARTIFACTS_DIR / "models" / "matcher.txt")
    return st


def _cp_pack(strings):
    arrs = [np.frombuffer(x.encode("utf-32-le"), dtype=np.uint32) for x in strings]
    off = np.zeros(len(arrs) + 1, dtype=np.int64)
    np.cumsum([len(a) for a in arrs], out=off[1:])
    return (np.concatenate(arrs) if arrs else np.zeros(0, np.uint32)), off


def infer_task(args):
    cdir, bounds, s_ids, s_names, s_addrs, threshold = args
    st = _worker_state(cdir, bounds)
    nq = len(s_ids)
    q_nn = [normalize_name(x) for x in s_names]
    q_na = [normalize_address(x) for x in s_addrs]

    per_shard = [shard_candidates(sh, lo, CFG, q_nn, q_na) for sh, (lo, _hi) in zip(st["shards"], bounds)]
    cands = []
    for i in range(nq):
        items = per_shard[0][i] if len(per_shard) == 1 else [t for ps in per_shard for t in ps[i]]
        if len(items) > CFG.max_candidates_per_entity:
            items = sorted(items, key=lambda t: -t[1])[: CFG.max_candidates_per_entity]
        cands.append(items)

    pq_ptr = np.zeros(nq + 1, dtype=np.int64)
    np.cumsum([len(c) for c in cands], out=pq_ptr[1:])
    flat = [t for items in cands for t in items]
    npairs = len(flat)
    if npairs:
        rows = np.fromiter((t[0] for t in flat), np.int64, npairs)
        scores = np.fromiter((t[1] for t in flat), np.float64, npairs)
        fa = np.fromiter((t[2] for t in flat), np.float32, npairs)
        fb = np.fromiter((t[3] for t in flat), np.float32, npairs)
        fc = np.fromiter((t[4] for t in flat), np.float32, npairs)
        s1n, s1no = _cp_pack(q_nn)
        s1a, s1ao = _cp_pack(q_na)
        s1_rawh = np.array([stable_hash(x.strip().lower()) for x in s_names], dtype=np.uint64)
        s1_amp = np.array(["&" in x for x in s_names], dtype=np.uint8)
        dg = [[stable_hash(t) for t in digit_tokens(a)] for a in q_na]
        dgp = np.zeros(nq + 1, dtype=np.int64)
        np.cumsum([len(x) for x in dg], out=dgp[1:])
        dgh = np.array([h for x in dg for h in x], dtype=np.uint64)
        X = np.empty((npairs, 27), dtype=np.float32)
        features_kernel(
            pq_ptr, rows, scores, fa, fb, fc, s1n, s1no, s1a, s1ao, s1_rawh, s1_amp, dgp, dgh,
            st["nn"][0], st["nn"][1], st["na"][0], st["na"][1], st["raw_h"], st["amp"], st["dgt_ptr"], st["dgt_h"], X,
        )
        probs = np.empty(npairs, dtype=np.float64)
        gbm_predict_fast(X, *_W["model"], probs, 512)
        keep_all = np.ones(npairs, dtype=np.uint8)
        keep_match = (probs >= threshold).astype(np.uint8)
        cap = npairs * (st["max_id"] + 1) + 16
        ob, op = np.empty(cap, np.uint8), np.zeros(nq + 1, np.int64)
        oc = np.empty(cap, np.uint8)
        opc = np.zeros(nq + 1, np.int64)
        format_ids(pq_ptr, rows, keep_all, st["ids"][0], st["ids"][1], oc, opc)
        format_ids(pq_ptr, rows, keep_match, st["ids"][0], st["ids"][1], ob, op)
        mc, mm = memoryview(oc), memoryview(ob)
    cand_lines, match_lines = [], []
    for i in range(nq):
        sid = s_ids[i].encode("utf-8")
        if npairs:
            cand_lines.append(sid + TAB + bytes(mc[opc[i] : opc[i + 1]]) + NL)
            match_lines.append(sid + TAB + bytes(mm[op[i] : op[i + 1]]) + NL)
        else:
            cand_lines.append(sid + TAB + NL)
            match_lines.append(sid + TAB + NL)
    return b"".join(cand_lines), b"".join(match_lines), npairs


# ============================================================================ main
def main() -> None:
    import polars as pl

    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=ARTIFACTS_DIR / "fast_cache")
    ap.add_argument("--threshold-file", type=Path, default=ARTIFACTS_DIR / "models" / "matcher.threshold.txt")
    ap.add_argument("--countries", type=str, default=None)
    ap.add_argument("--s1-limit-per-country", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    t0 = time.time()

    threshold = float(args.threshold_file.read_text().strip())
    rd = lambda f: pl.read_csv(args.source_dir / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    s1 = rd("test_source1.tsv")
    # S2/S3 stay lazy: once a country's index is cached only its row count is needed, and
    # holding all ~10M rows in this process (~3GB) pushed the machine into paging.
    sc = lambda f: pl.scan_csv(args.source_dir / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    s23 = pl.concat([sc("test_source2.tsv"), sc("test_source3.tsv")])
    n23_by_country = dict(s23.group_by("country").len().collect().iter_rows())
    if args.s1_limit_per_country:
        s1 = s1.filter(pl.int_range(pl.len()).over("country") < args.s1_limit_per_country)
    countries = s1["country"].unique().to_list()
    if args.countries:
        countries = [c for c in countries if c in set(args.countries.split(","))]
    log(f"loaded data; countries={countries}", t0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fc = open(args.out_dir / "candidate_pairs.tsv", "wb")
    fm = open(args.out_dir / "matching_results.tsv", "wb")
    fc.write(b"source1_entity_id\tcandidate_entity_ids\n")
    fm.write(b"source1_entity_id\tmatched_entity_ids\n")

    n_pairs = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for country in countries:
            s1c = s1.filter(pl.col("country") == country)
            n23 = n23_by_country[country]
            bounds = shard_bounds(n23)
            cdir = args.cache_dir / country
            if not (cdir / "READY").exists() or (cdir / "READY").read_text() != f"{n23}:v2":
                s23c = s23.filter(pl.col("country") == country).collect()
                build_country(country, s23c["entity_id"].to_numpy(), s23c["business_name"].to_numpy(),
                              s23c["business_address"].to_numpy(), cdir, pool, t0)
                del s23c
            for i in range(len(bounds)):
                ensure_c16(cdir / f"shard{i}")
            _prewarm(cdir)
            ids, names, addrs = (s1c[c].to_list() for c in ("entity_id", "business_name", "business_address"))
            # Group queries by normalized name so every repeat of a name lands in the same
            # task, where Channel B runs once per distinct name (see `shard_candidates`).
            # Output rows therefore follow this grouped order, not the input order.
            chunks = [names[a : a + BUILD_CHUNK] for a in range(0, len(names), BUILD_CHUNK)]
            norm = [x for part in pool.map(_normalize_names, chunks) for x in part]
            order = sorted(range(len(ids)), key=norm.__getitem__)
            tasks, start = [], 0
            for pos in range(1, len(order) + 1):
                if pos == len(order) or (pos - start >= TASK_QUERIES and norm[order[pos]] != norm[order[pos - 1]]):
                    sel = order[start:pos]
                    tasks.append((str(cdir), bounds, [ids[i] for i in sel], [names[i] for i in sel], [addrs[i] for i in sel], threshold))
                    start = pos
            del norm, order
            done = 0
            for ti, ((ct, mt, npairs), task) in enumerate(zip(pool.map(infer_task, tasks), tasks), 1):
                fc.write(ct)
                fm.write(mt)
                n_pairs += npairs
                done += len(task[2])
                if ti % 25 == 0:
                    log(f"[{country}] {done}/{len(ids)} queries, {n_pairs} pairs scored so far", t0)
            log(f"[{country}] done", t0)
    fc.close()
    fm.close()
    log(f"COMPLETE: {len(s1)} S1 entities, {n_pairs} pairs -> {args.out_dir}", t0)


if __name__ == "__main__":
    main()
