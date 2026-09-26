"""v2 per-country index: three TF-IDF fields (name key, name skeleton, address key), each
stored in the memory-mapped layout used by the Phase 15 kernels (uint16 column deltas +
float32 values per row, CSC posting lists), plus string blobs and an exact name-key table.

One index per country (no sharding): candidates are ranked across the whole country at
once instead of per-shard top-k.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from src.inference.fastcore import _encode_c16, pack_strings, stable_hash  # noqa: E402
from src.v2.normalize import addr_key, name_key, name_skel  # noqa: E402

FIELDS = {
    "name": dict(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_df=0.03, max_features=300_000),
    "skel": dict(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_df=0.05, max_features=200_000),
    "addr": dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_df=0.5, max_features=1_000_000),
}
MAX_POSTING = 3000
FIT_SAMPLE = 200_000
CHUNK = 100_000
VERSION = "v2.1"


def keys_chunk(args):
    names, addrs, profile = args if len(args) == 3 else (*args, None)
    from src.v2.normalize import set_country_profile

    set_country_profile(profile)
    nk = [name_key(x) for x in names]
    return nk, [name_skel(x) for x in nk], [addr_key(x) for x in addrs]


def _transform(args):
    vec, texts = args
    m = vec.transform(texts).tocsr()
    m.sort_indices()
    return m.data.astype(np.float32), m.indices.astype(np.int32), np.diff(m.indptr)


def _fit(params, texts):
    from sklearn.feature_extraction.text import TfidfVectorizer

    v = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, lowercase=False, **params)
    v.fit(texts)
    if hasattr(v, "stop_words_"):
        del v.stop_words_
    return v


def build_field(texts: list[str], params: dict, out: Path, pool: ProcessPoolExecutor) -> None:
    out.mkdir(parents=True, exist_ok=True)
    n = len(texts)
    idx = np.random.default_rng(0).choice(n, size=min(FIT_SAMPLE, n), replace=False)
    vec = pool.submit(_fit, params, [texts[i] for i in idx]).result()
    parts = list(pool.map(_transform, [(vec, texts[a : a + CHUNK]) for a in range(0, n, CHUNK)]))
    data = np.concatenate([p[0] for p in parts])
    indices = np.concatenate([p[1] for p in parts])
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.concatenate([p[2] for p in parts]), out=indptr[1:])
    del parts
    V = len(vec.vocabulary_)
    csc = sp.csr_matrix((data, indices, indptr), shape=(n, V)).tocsc()
    col_df = np.diff(csc.indptr).astype(np.int64)
    np.save(out / "p_indptr.npy", csc.indptr.astype(np.int64))
    np.save(out / "p_indices.npy", csc.indices.astype(np.int32))
    del csc
    np.save(out / "col_df.npy", col_df)
    np.save(out / "probeable.npy", col_df <= MAX_POSTING)
    c16 = np.empty(indices.shape[0] * 3, dtype=np.uint16)
    drec = np.empty((n + 1, 2), dtype=np.int32)
    m = _encode_c16(indptr, indices, c16, drec)
    np.save(out / "c16.npy", c16[:m])
    np.save(out / "drec.npy", drec)
    np.save(out / "vals.npy", data)
    with open(out / "vectorizer.pkl", "wb") as f:
        pickle.dump(vec, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_profile(cdir: Path):
    f = cdir / "profile.json"
    return json.loads(f.read_text()) if f.exists() else None


def build_country(cdir: Path, ids, names, addrs, pool: ProcessPoolExecutor, log=print, profile: dict | None = None) -> None:
    """`profile`: label-free per-country vocabulary (normalize.learn_country_profile) for
    countries without training labels; None for training countries."""
    t0 = time.time()
    cdir.mkdir(parents=True, exist_ok=True)
    if profile is not None:
        (cdir / "profile.json").write_text(json.dumps(profile))
    n = len(ids)
    chunks = [(names[a : a + CHUNK], addrs[a : a + CHUNK], profile) for a in range(0, n, CHUNK)]
    parts = list(pool.map(keys_chunk, chunks))
    nk = [x for p in parts for x in p[0]]
    sk = [x for p in parts for x in p[1]]
    ak = [x for p in parts for x in p[2]]
    del parts
    log(f"    keys for {n} records: {time.time()-t0:.0f}s")
    for prefix, strings in (("ids", ids), ("raw_names", names), ("raw_addrs", addrs), ("name_key", nk), ("skel", sk), ("addr_key", ak)):
        blob, off = pack_strings(strings)
        np.save(cdir / f"{prefix}.blob.npy", blob)
        np.save(cdir / f"{prefix}.off.npy", off)
    h = np.array([stable_hash(x) if x else 0 for x in nk], dtype=np.uint64)
    valid = np.nonzero(h != 0)[0]
    order = np.lexsort((valid, h[valid]))
    np.save(cdir / "ex_keys.npy", h[valid][order])
    np.save(cdir / "ex_rows.npy", valid[order].astype(np.int32))
    for field, texts in (("name", nk), ("skel", sk), ("addr", ak)):
        build_field(texts, FIELDS[field], cdir / field, pool)
        log(f"    field {field}: {time.time()-t0:.0f}s")
    (cdir / "READY").write_text(f"{n}:{VERSION}")


def _extras_chunk(args):
    raw_names, akeys = args
    from src.v2.normalize import addr_digits

    raw_h = np.array([stable_hash(x.strip().lower()) for x in raw_names], dtype=np.uint64)
    amp = np.array(["&" in x for x in raw_names], dtype=np.uint8)
    dg = [[stable_hash(t) for t in addr_digits(a)] for a in akeys]
    return raw_h, amp, np.array([len(x) for x in dg], dtype=np.int64), np.array([h for x in dg for h in x], dtype=np.uint64)


def _read_blob(cdir: Path, prefix: str) -> list[str]:
    blob = np.load(cdir / f"{prefix}.blob.npy")
    off = np.load(cdir / f"{prefix}.off.npy")
    raw = blob.tobytes()
    return [raw[off[i] : off[i + 1] - 1].decode("utf-8") for i in range(len(off) - 1)]


def ensure_extras(cdir: Path, pool: ProcessPoolExecutor) -> None:
    """Per-record arrays used by the pair-feature kernel: raw-name hash, '&' flag and the
    address digit-token hashes (addr_key digits, leading zeros stripped)."""
    if (cdir / "dgt_h.npy").exists():
        return
    names, akeys = _read_blob(cdir, "raw_names"), _read_blob(cdir, "addr_key")
    n = len(names)
    parts = list(pool.map(_extras_chunk, [(names[a : a + CHUNK], akeys[a : a + CHUNK]) for a in range(0, n, CHUNK)]))
    np.save(cdir / "raw_h.npy", np.concatenate([p[0] for p in parts]))
    np.save(cdir / "amp.npy", np.concatenate([p[1] for p in parts]))
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.concatenate([p[2] for p in parts]), out=ptr[1:])
    np.save(cdir / "dgt_ptr.npy", ptr)
    np.save(cdir / "dgt_h.tmp.npy", np.concatenate([p[3] for p in parts]))
    (cdir / "dgt_h.tmp.npy").replace(cdir / "dgt_h.npy")


def is_ready(cdir: Path, n: int) -> bool:
    f = cdir / "READY"
    return f.exists() and f.read_text() == f"{n}:{VERSION}"


def _diff_chunk(args):
    from src.v2.diff_features import record_arrays
    from src.v2.normalize import set_country_profile

    names, addrs, profile = args
    set_country_profile(profile)
    return record_arrays(names, addrs)


def ensure_diff_extras(cdir: Path, pool: ProcessPoolExecutor) -> None:
    """Per-record inputs of the difference features (legal form, URL flag, address numbers)."""
    if (cdir / "nums.off.npy").exists():
        return
    names, addrs = _read_blob(cdir, "raw_names"), _read_blob(cdir, "raw_addrs")
    prof = load_profile(cdir)
    parts = list(pool.map(_diff_chunk, [(names[a : a + CHUNK], addrs[a : a + CHUNK], prof) for a in range(0, len(names), CHUNK)]))
    np.save(cdir / "legal.npy", np.concatenate([p[0] for p in parts]))
    np.save(cdir / "url.npy", np.concatenate([p[1] for p in parts]))
    blob, off = pack_strings([x for p in parts for x in p[2]])
    np.save(cdir / "nums.blob.npy", blob)
    np.save(cdir / "nums.off.tmp.npy", off)
    (cdir / "nums.off.tmp.npy").replace(cdir / "nums.off.npy")
