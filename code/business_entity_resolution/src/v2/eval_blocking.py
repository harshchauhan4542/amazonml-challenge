"""Measure v2 blocking on held-out validation entities of the TRAIN split.

Reports, per ranking formula and candidate cap N: recall of true match edges and the
macro F0.5 a perfect classifier would reach on those candidates (the blocking ceiling).

    python -m src.v2.eval_blocking --n-val 6000
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.utils.config import ARTIFACTS_DIR, TRAIN_DIR  # noqa: E402
from src.v2 import index as v2index  # noqa: E402
from src.v2.candgen import DEFAULT_EXPAND, CountryIndex, generate  # noqa: E402

CACHE = ARTIFACTS_DIR / "v2_cache" / "train"
_IX: dict = {}


def _task(args):
    cdir, names, addrs, k, expand = args
    ix = _IX.get(cdir)
    if ix is None:
        _IX.clear()
        ix = _IX[cdir] = CountryIndex(Path(cdir))
    return generate(ix, names, addrs, k, expand)


def f05(pred: set, true: set) -> float:
    if not true:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(true)
    return 1.25 * p * r / (0.25 * p + r)


FORMULAS = {
    "max(name,skel)+addr": lambda s, c: np.maximum(s[0], s[1]) + s[2],
    "max(orig, seed)": lambda s, c: np.maximum(np.maximum(s[0], s[1]) + s[2], np.maximum(s[3], s[4]) + s[5]),
    "orig + 0.5*seed": lambda s, c: np.maximum(s[0], s[1]) + s[2] + 0.5 * (np.maximum(s[3], s[4]) + s[5]),
}
CAPS = (20, 30, 50, 80, 10_000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--k", type=str, default="30,20,30", help="top-k for name,skel,addr channels")
    ap.add_argument("--expand", action="store_true")
    ap.add_argument("--expand-cfg", type=str, default=None, help='JSON, e.g. {"seeds":3,"min_score":1.0,"k":{"name":30,"skel":10,"addr":30}}')
    ap.add_argument("--dump", type=Path, default=None, help="pickle per-entity candidates + truth here")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)  # noqa: E731

    rd = lambda f: pl.read_csv(TRAIN_DIR / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    val_ids = np.loadtxt(ARTIFACTS_DIR / "splits" / "val_entity_ids.txt", dtype=str).tolist()
    random.seed(0)
    sample = set(random.sample(val_ids, min(args.n_val, len(val_ids))))
    s1 = rd("train_source1.tsv").filter(pl.col("entity_id").is_in(list(sample)))
    gt = rd("train_ground_truth.tsv").filter(pl.col("source1_entity_id").is_in(list(sample)))
    truth = {a: {x for x in m.split(",") if x} for a, m in gt.iter_rows()}
    sc = lambda f: pl.scan_csv(TRAIN_DIR / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    s23 = pl.concat([sc("train_source2.tsv"), sc("train_source3.tsv")])
    counts = dict(s23.group_by("country").len().collect().iter_rows())
    log(f"{len(s1)} val S1 entities; S2/S3 per country {counts}")

    per_entity: dict[str, tuple] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for country in sorted(s1["country"].unique().to_list()):
            cdir = CACHE / country
            if not v2index.is_ready(cdir, counts[country]):
                log(f"building v2 index for {country}")
                c = s23.filter(pl.col("country") == country).collect()
                v2index.build_country(cdir, c["entity_id"].to_list(), c["business_name"].to_list(),
                                      c["business_address"].to_list(), pool, log=log)
                del c
            q = s1.filter(pl.col("country") == country)
            ids, names, addrs = q["entity_id"].to_list(), q["business_name"].to_list(), q["business_address"].to_list()
            B = 250
            import json
            exp_cfg = (json.loads(args.expand_cfg) if args.expand_cfg else DEFAULT_EXPAND) if args.expand else None
            kk = dict(zip(("name", "skel", "addr"), map(int, args.k.split(","))))
            tasks = [(str(cdir), names[a : a + B], addrs[a : a + B], kk, exp_cfg) for a in range(0, len(ids), B)]
            ix = CountryIndex(cdir)
            t1 = time.time()
            for a, (pq_ptr, rows, sims, chan) in zip(range(0, len(ids), B), pool.map(_task, tasks)):
                for j in range(len(pq_ptr) - 1):
                    sl = slice(pq_ptr[j], pq_ptr[j + 1])
                    ents = [ix.entity_id(r) for r in rows[sl].tolist()]
                    per_entity[ids[a + j]] = (ents, sims[:, sl], chan[sl])
            log(f"{country}: {len(ids)} queries in {time.time()-t1:.1f}s")

    if args.dump:
        import pickle
        with open(args.dump, "wb") as f:
            pickle.dump((per_entity, truth), f)
    tot_true = sum(len(truth.get(e, ())) for e in per_entity)
    union_sizes = [len(v[0]) for v in per_entity.values()]
    log(f"union candidates/query: mean {np.mean(union_sizes):.1f}, p95 {np.percentile(union_sizes, 95):.0f}")
    for name, fn in FORMULAS.items():
        line = []
        for cap in CAPS:
            hit = 0
            fs = []
            for e, (ents, sims, chan) in per_entity.items():
                t = truth.get(e, set())
                if len(ents):
                    order = np.argsort(-fn(sims, chan), kind="stable")[:cap]
                    top = {ents[i] for i in order}
                else:
                    top = set()
                found = top & t
                hit += len(found)
                fs.append(f05(found, t))
            line.append(f"N={cap if cap < 10_000 else 'all'}: recall {hit/tot_true:.4f} ceilF0.5 {np.mean(fs):.4f}")
        log(f"{name:22s} | " + " | ".join(line))
    ch = {"N": 1, "S": 2, "A": 4, "X": 8, "E(expansion)": 16}
    for cname, bit in ch.items():
        hit = only = 0
        for e, (ents, sims, chan) in per_entity.items():
            t = truth.get(e, set())
            for en, cb in zip(ents, chan.tolist()):
                if en in t and cb & bit:
                    hit += 1
                    if cb == bit:
                        only += 1
        log(f"channel {cname}: finds {hit/tot_true:.4f} of true edges; uniquely {only/tot_true:.4f}")


if __name__ == "__main__":
    main()
