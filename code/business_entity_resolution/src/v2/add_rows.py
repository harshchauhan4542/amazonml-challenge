"""One-off: add index row numbers and group offsets to artifacts/v2_pairs/<split>.npz
(needed to compute candidate-to-candidate context features for existing pair sets)."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.utils.config import ARTIFACTS_DIR, TRAIN_DIR

PAIRS = ARTIFACTS_DIR / "v2_pairs"
CACHE = ARTIFACTS_DIR / "v2_cache" / "train"

s1 = pl.read_csv(TRAIN_DIR / "train_source1.tsv", separator="\t", infer_schema=False).select("entity_id", "country")
country_of = dict(s1.iter_rows())
row_of = {}
for c in ("India", "US"):
    blob = np.load(CACHE / c / "ids.blob.npy").tobytes()
    off = np.load(CACHE / c / "ids.off.npy")
    ids = blob.decode("utf-8").split("\x00")[:-1]
    assert len(ids) == len(off) - 1
    row_of[c] = {e: i for i, e in enumerate(ids)}
for split in ("train", "val"):
    d = dict(np.load(PAIRS / f"{split}.npz"))
    ent_country = np.array([country_of[e] for e in d["entity"]])
    pc = ent_country[d["group"]]
    rows = np.array([row_of[c][e] for c, e in zip(pc.tolist(), d["cand"].tolist())], dtype=np.int64)
    ptr = np.zeros(len(d["entity"]) + 1, dtype=np.int64)
    np.cumsum(np.bincount(d["group"], minlength=len(d["entity"])), out=ptr[1:])
    assert np.all(np.diff(d["group"]) >= 0), "pairs must be grouped contiguously"
    d.update(rows=rows, pq_ptr=ptr, ent_country=ent_country)
    np.savez(PAIRS / f"{split}.npz", **d)
    print(split, "rows added", len(rows))
