"""v2 test inference: v2 blocking (+ seed expansion) -> similarity + difference features
-> stage-1 LightGBM -> group/context features -> stage-2 model(s) -> decision rule
-> candidate_pairs.tsv + matching_results.tsv.

    python -m src.v2.infer --source-dir ../../dataset/test --out-dir ../../output
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.utils.config import ARTIFACTS_DIR, OUTPUT_DIR  # noqa: E402
from src.v2 import index as v2index  # noqa: E402
from src.v2.build_pairs import EXPAND, K, cap_candidates  # noqa: E402
from src.v2.candgen import CountryIndex, generate  # noqa: E402
from src.v2.context import context_features  # noqa: E402
from src.v2.diff_features import DIFF_FEATURES, diff_row_fast, record_info  # noqa: E402
from src.v2.features import build_features  # noqa: E402
from src.v2.normalize import name_key  # noqa: E402
from src.v2.stack import decide, group_features  # noqa: E402

MODELS = ARTIFACTS_DIR / "v2_models"
TASK = 500
_W: dict = {}


class _Model:
    """LightGBM text model scored by the numba kernel (bit-identical probabilities, ~3x
    faster — see src/inference/fastfeat.py); falls back to LightGBM for model shapes the
    kernel does not support."""

    def __init__(self, path: Path):
        from src.inference.fastfeat import load_gbm

        try:
            self.arrays = load_gbm(path)
            self.booster = None
        except ValueError:
            import lightgbm as lgb

            self.arrays = None
            self.booster = lgb.Booster(model_file=str(path))

    def predict(self, X):
        if self.booster is not None:
            return self.booster.predict(X, num_threads=1)
        from src.inference.fastfeat import gbm_predict_fast

        out = np.empty(len(X), dtype=np.float64)
        gbm_predict_fast(np.ascontiguousarray(X, dtype=np.float32), *self.arrays, out, 512)
        return out


def _load_models():
    fin = json.loads((MODELS / "final.json").read_text())
    words = json.loads((ARTIFACTS_DIR / "v2_pairs" / "word_lists.json").read_text())
    s1 = _Model(MODELS / "stage1.txt")
    s2 = []
    for k in fin["members"]:
        iso = MODELS / f"stage2_{k}.iso.npz"
        s2.append((_Model(MODELS / f"stage2_{k}.txt"), np.load(iso) if fin["ensemble"] else None))
    cap = json.loads((ARTIFACTS_DIR / "v2_pairs" / "meta.json").read_text())["cap"]
    return {"s1": s1, "s2": s2, "rule": tuple(fin["rule"]), "decoy": set(words["decoy"]), "filler": set(words["filler"]), "cap": cap}


def _task(args):
    cdir, ids, names, addrs = args
    if "m" not in _W:
        _W["m"] = _load_models()
    M = _W["m"]
    ix = _W.get(cdir)
    if ix is None:
        for k in [k for k in _W if k != "m"]:
            del _W[k]  # also drops the previous country's legal/url arrays
        ix = _W[cdir] = CountryIndex(Path(cdir))
    nq = len(ids)
    pq_ptr, rows, sims, chan = cap_candidates(*generate(ix, names, addrs, K, EXPAND), M["cap"])
    P = len(rows)
    if P:
        X = build_features(ix, pq_ptr, rows, sims, chan, names, addrs)
        grp = np.repeat(np.arange(nq), np.diff(pq_ptr))
        rl = rows.tolist()
        qinfo = [record_info(n, a, name_key(n)) for n, a in zip(names, addrs)]
        if "legal" not in _W:
            _W["legal"] = np.load(Path(cdir) / "legal.npy", mmap_mode="r")
            _W["url"] = np.load(Path(cdir) / "url.npy", mmap_mode="r")
        legal, url = _W["legal"], _W["url"]
        cinfo: dict = {}
        D = np.empty((P, len(DIFF_FEATURES)), np.float32)
        dec, fil = M["decoy"], M["filler"]
        for p, (q, r) in enumerate(zip(grp.tolist(), rl)):
            ci = cinfo.get(r)
            if ci is None:
                nums = ix.text("nums", r)
                ci = cinfo[r] = (int(legal[r]), nums.split() if nums else [], ix.text("name_key", r), int(url[r]))
            D[p] = diff_row_fast(qinfo[q], ci, dec, fil)
        X1 = np.hstack([X, D])
        p1 = M["s1"].predict(X1)
        X2 = np.hstack([X1, group_features(p1, grp, nq), context_features(ix, pq_ptr, rows, p1)])
        ps = []
        for booster, iso in M["s2"]:
            p = booster.predict(X2)
            ps.append(np.interp(p, iso["x"], iso["y"]) if iso is not None else p)
        p2 = np.mean(ps, axis=0)
        t, alpha, tl = M["rule"]
        pred = decide(p2, grp, nq, t, alpha, tl)
        ents = [ix.entity_id(r) for r in rl]
    cand_lines, match_lines = [], []
    for q in range(nq):
        a, b = (pq_ptr[q], pq_ptr[q + 1]) if P else (0, 0)
        cand_lines.append(f"{ids[q]}\t{','.join(ents[a:b])}\n" if b > a else f"{ids[q]}\t\n")
        match_lines.append(f"{ids[q]}\t{','.join(e for e, k in zip(ents[a:b], pred[a:b].tolist()) if k)}\n" if b > a else f"{ids[q]}\t\n")
    return "".join(cand_lines), "".join(match_lines), P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=ARTIFACTS_DIR / "v2_cache" / "test")
    ap.add_argument("--prefix", type=str, default="test")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--limit", type=int, default=None, help="S1 queries per country (smoke tests)")
    ap.add_argument("--countries", type=str, default=None)
    ap.add_argument("--ids-file", type=Path, default=None, help="only these S1 entity ids (one per line)")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)  # noqa: E731

    rd = lambda f: pl.read_csv(args.source_dir / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    sc = lambda f: pl.scan_csv(args.source_dir / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    s1 = rd(f"{args.prefix}_source1.tsv")
    if args.ids_file:
        s1 = s1.filter(pl.col("entity_id").is_in(args.ids_file.read_text().split()))
    if args.limit:
        s1 = s1.filter(pl.int_range(pl.len()).over("country") < args.limit)
    s23 = pl.concat([sc(f"{args.prefix}_source2.tsv"), sc(f"{args.prefix}_source3.tsv")])
    counts = dict(s23.group_by("country").len().collect().iter_rows())
    countries = s1["country"].unique().to_list()
    if args.countries:
        countries = [c for c in countries if c in args.countries.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fc = open(args.out_dir / "candidate_pairs.tsv", "w", encoding="utf-8", newline="\n")
    fm = open(args.out_dir / "matching_results.tsv", "w", encoding="utf-8", newline="\n")
    fc.write("source1_entity_id\tcandidate_entity_ids\n")
    fm.write("source1_entity_id\tmatched_entity_ids\n")
    n_pairs = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for country in countries:
            cdir = args.cache_dir / country
            if not v2index.is_ready(cdir, counts[country]):
                log(f"building v2 index for {country} ({counts[country]} records)")
                c = s23.filter(pl.col("country") == country).collect()
                v2index.build_country(cdir, c["entity_id"].to_list(), c["business_name"].to_list(),
                                      c["business_address"].to_list(), pool, log=log)
                del c
            v2index.ensure_extras(cdir, pool)
            v2index.ensure_diff_extras(cdir, pool)
            _prewarm(cdir)
            q = s1.filter(pl.col("country") == country)
            ids, names, addrs = q["entity_id"].to_list(), q["business_name"].to_list(), q["business_address"].to_list()
            keys = list(pool.map(_keys, [names[a : a + 100_000] for a in range(0, len(names), 100_000)]))
            keys = [k for part in keys for k in part]
            order = sorted(range(len(ids)), key=keys.__getitem__)  # repeated names share a task
            tasks = [(str(cdir), [ids[i] for i in order[a : a + TASK]], [names[i] for i in order[a : a + TASK]],
                      [addrs[i] for i in order[a : a + TASK]]) for a in range(0, len(order), TASK)]
            done = 0
            for ti, (ct, mt, npairs) in enumerate(pool.map(_task, tasks), 1):
                fc.write(ct)
                fm.write(mt)
                n_pairs += npairs
                done += len(tasks[ti - 1][1])
                if ti % 40 == 0:
                    log(f"[{country}] {done}/{len(ids)} queries, {n_pairs} pairs")
            log(f"[{country}] done ({len(ids)} queries)")
    fc.close()
    fm.close()
    log(f"COMPLETE: {len(s1)} S1 entities, {n_pairs} pairs -> {args.out_dir}")


def _prewarm(cdir: Path) -> None:
    """Sequentially read the country's index files so workers do not fault them in at
    random (same fix as Phase 15)."""
    buf = bytearray(64 << 20)
    for f in sorted(cdir.rglob("*.npy")):
        with open(f, "rb", buffering=0) as fh:
            while fh.readinto(buf):
                pass


def _keys(names):
    return [name_key(x) for x in names]


if __name__ == "__main__":
    main()
