"""Build an entity-aware, stratified train-pool / validation split over S1 train entities.

Why not random pair-level splitting (rejected): train_ground_truth.tsv maps one S1
entity to potentially several S2/S3 matches (mean 3.46, Phase 2 EDA). Splitting at the
pair level would let some of an S1 entity's matches leak into the classifier's training
set while others sit in validation — the model would see that entity's name/address
distribution during training and then be "validated" on a near-duplicate case,
inflating the validation score. This is exactly the GroupKFold-by-source1_entity_id
strategy the research report also recommends (independently verified as correct here,
not accepted on authority) — every S1 entity, with its full set of true matches, is
placed entirely in one split or the other. Never both.

Stratification: by (country, match-count bucket) so validation isn't accidentally
dominated by one country or by singletons/multi-match entities in a different
proportion than the true population (Phase 2.5 measured 5.6% singletons, 89% multi
matches. If a split ignored this, an average over a skewed validation sample would not
predict test-set behavior).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import RANDOM_SEED, SplitConfig, TRAIN_DIR, ARTIFACTS_DIR  # noqa: E402


def match_count_bucket(n: int) -> str:
    if n == 0:
        return "0"
    if n == 1:
        return "1"
    if n <= 3:
        return "2-3"
    if n <= 6:
        return "4-6"
    return "7+"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR / "splits")
    args = parser.parse_args()
    cfg = SplitConfig()

    s1 = pl.read_csv(TRAIN_DIR / "train_source1.tsv", separator="\t", infer_schema=False)
    gt = pl.read_csv(TRAIN_DIR / "train_ground_truth.tsv", separator="\t", infer_schema=False)
    gt = gt.with_columns(pl.col("matched_entity_ids").fill_null(""))

    n_matches = gt.select(
        pl.col("source1_entity_id"),
        pl.when(pl.col("matched_entity_ids") == "")
        .then(0)
        .otherwise(pl.col("matched_entity_ids").str.split(",").list.len())
        .alias("n_matches"),
    )

    meta = s1.join(n_matches, left_on="entity_id", right_on="source1_entity_id", how="inner")
    meta = meta.with_columns(
        pl.col("n_matches")
        .map_elements(match_count_bucket, return_dtype=pl.Utf8)
        .alias("bucket"),
        (pl.col("country") + "__" + pl.col("n_matches").map_elements(match_count_bucket, return_dtype=pl.Utf8)).alias("stratum"),
    )

    rng = np.random.default_rng(RANDOM_SEED)
    ids = meta["entity_id"].to_numpy()
    strata = meta["stratum"].to_numpy()

    n_total = len(ids)
    n_val = cfg.n_val_entities
    n_pool = cfg.n_train_pool_entities
    print(f"[split] total S1 train entities = {n_total}", flush=True)

    order = rng.permutation(n_total)
    ids, strata = ids[order], strata[order]

    unique_strata, counts = np.unique(strata, return_counts=True)
    stratum_frac_val = n_val / n_total
    stratum_frac_pool = n_pool / n_total

    val_mask = np.zeros(n_total, dtype=bool)
    pool_mask = np.zeros(n_total, dtype=bool)
    for stratum in unique_strata:
        idx = np.where(strata == stratum)[0]
        n_s = len(idx)
        n_s_val = max(1, round(n_s * stratum_frac_val))
        n_s_pool = max(1, round(n_s * stratum_frac_pool))
        val_mask[idx[:n_s_val]] = True
        pool_mask[idx[n_s_val : n_s_val + n_s_pool]] = True

    val_ids = ids[val_mask]
    pool_ids = ids[pool_mask]
    assert len(set(val_ids) & set(pool_ids)) == 0, "leakage: val/pool overlap"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.out_dir / "val_entity_ids.txt", val_ids, fmt="%s")
    np.savetxt(args.out_dir / "train_pool_entity_ids.txt", pool_ids, fmt="%s")

    print(f"[split] val entities = {len(val_ids)}", flush=True)
    print(f"[split] train-pool entities = {len(pool_ids)}", flush=True)

    val_strata_counts = meta.filter(pl.col("entity_id").is_in(val_ids))["stratum"].value_counts().sort("stratum")
    print("[split] validation stratum distribution:")
    for row in val_strata_counts.iter_rows(named=True):
        print(f"  {row['stratum']!r}: {row['count']}")


if __name__ == "__main__":
    main()
