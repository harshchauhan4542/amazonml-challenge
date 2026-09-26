"""Build v2 labeled pair sets from the TRAIN split.

  train: `--n-train` S1 entities NOT in val_entity_ids.txt   (used for 5-fold CV + final fit)
  val:   `--n-val`   S1 entities from val_entity_ids.txt      (untouched holdout)

Each entity's candidates = v2 blocking union (with seed expansion), capped to the top
`--cap` by max(query score, seed score). Saved to artifacts/v2_pairs/<split>.npz with
X, y, group (entity index), cand entity ids, and the per-entity true-match counts
(needed to score recall of matches that blocking never retrieved).

    python -m src.v2.build_pairs --n-train 50000 --n-val 20000
"""

from __future__ import annotations

import argparse
import json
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
from src.v2.candgen import CountryIndex, generate  # noqa: E402
from src.v2.features import FEATURE_NAMES, build_features  # noqa: E402

CACHE = ARTIFACTS_DIR / "v2_cache" / "train"
OUT = ARTIFACTS_DIR / "v2_pairs"
EXPAND = {"seeds": 3, "min_score": 1.0, "k": {"name": 20, "skel": 10, "addr": 20}}
K = {"name": 30, "skel": 20, "addr": 30}
_IX: dict = {}


def cap_candidates(pq_ptr, rows, sims, chan, cap: int):
    score = np.maximum(np.maximum(sims[0], sims[1]) + sims[2], np.maximum(sims[3], sims[4]) + sims[5])
    keep = []
    for q in range(len(pq_ptr) - 1):
        a, b = pq_ptr[q], pq_ptr[q + 1]
        if b - a <= cap:
            keep.append(np.arange(a, b))
        else:
            keep.append(a + np.sort(np.argsort(-score[a:b], kind="stable")[:cap]))
    idx = np.concatenate(keep) if keep else np.zeros(0, np.int64)
    new_ptr = np.zeros(len(pq_ptr), dtype=np.int64)
    np.cumsum([len(k) for k in keep], out=new_ptr[1:])
    return new_ptr, rows[idx], sims[:, idx], chan[idx]


def _task(args):
    cdir, names, addrs, truths, cap = args
    ix = _IX.get(cdir)
    if ix is None:
        _IX.clear()
        ix = _IX[cdir] = CountryIndex(Path(cdir))
    pq_ptr, rows, sims, chan = cap_candidates(*generate(ix, names, addrs, K, EXPAND), cap)
    X = build_features(ix, pq_ptr, rows, sims, chan, names, addrs)
    ents = [ix.entity_id(r) for r in rows.tolist()]
    y = np.zeros(len(rows), np.int8)
    grp = np.zeros(len(rows), np.int32)
    for q in range(len(names)):
        a, b = pq_ptr[q], pq_ptr[q + 1]
        grp[a:b] = q
        t = truths[q]
        for p in range(a, b):
            if ents[p] in t:
                y[p] = 1
    return X, y, grp, ents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=50_000)
    ap.add_argument("--n-val", type=int, default=20_000)
    ap.add_argument("--cap", type=int, default=80)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)

    rd = lambda f: pl.read_csv(TRAIN_DIR / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    s1 = rd("train_source1.tsv")
    gt = rd("train_ground_truth.tsv")
    truth_all = {a: {x for x in m.split(",") if x} for a, m in gt.iter_rows()}
    val_ids = np.loadtxt(ARTIFACTS_DIR / "splits" / "val_entity_ids.txt", dtype=str).tolist()
    val_set = set(val_ids)
    others = [e for e in s1["entity_id"].to_list() if e not in val_set]
    random.seed(1)
    picks = {"train": random.sample(others, args.n_train), "val": random.sample(val_ids, min(args.n_val, len(val_ids)))}
    sc = lambda f: pl.scan_csv(TRAIN_DIR / f, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))  # noqa: E731
    counts = dict(pl.concat([sc("train_source2.tsv"), sc("train_source3.tsv")]).group_by("country").len().collect().iter_rows())

    with ProcessPoolExecutor(args.workers) as pool:
        for country in counts:
            cdir = CACHE / country
            assert v2index.is_ready(cdir, counts[country]), f"build the v2 index for {country} first (eval_blocking)"
            v2index.ensure_extras(cdir, pool)
        log("indexes ready")
        for split, ids in picks.items():
            sub = s1.filter(pl.col("entity_id").is_in(ids))
            Xs, ys, gs, cs, eids, ntrue = [], [], [], [], [], []
            base = 0
            for country in sorted(sub["country"].unique().to_list()):
                q = sub.filter(pl.col("country") == country)
                qi, qn, qa = q["entity_id"].to_list(), q["business_name"].to_list(), q["business_address"].to_list()
                B = 250
                tasks = [(str(CACHE / country), qn[a : a + B], qa[a : a + B], [truth_all.get(e, set()) for e in qi[a : a + B]], args.cap)
                         for a in range(0, len(qi), B)]
                for a, (X, y, g, ents) in zip(range(0, len(qi), B), pool.map(_task, tasks)):
                    Xs.append(X)
                    ys.append(y)
                    gs.append(g + base + a)
                    cs.extend(ents)
                eids.extend(qi)
                ntrue.extend(len(truth_all.get(e, ())) for e in qi)
                base += len(qi)
                log(f"{split}/{country}: {len(qi)} entities")
            X = np.concatenate(Xs)
            y = np.concatenate(ys)
            g = np.concatenate(gs)
            np.savez(OUT / f"{split}.npz", X=X, y=y, group=g, cand=np.array(cs), entity=np.array(eids), ntrue=np.array(ntrue))
            log(f"{split}: {len(y)} pairs, {int(y.sum())} positives, {len(eids)} entities, "
                f"blocking recall {y.sum()/max(1, sum(ntrue)):.4f}")
    (OUT / "meta.json").write_text(json.dumps({"features": FEATURE_NAMES, "expand": EXPAND, "k": K, "cap": args.cap}, indent=1))


if __name__ == "__main__":
    main()
