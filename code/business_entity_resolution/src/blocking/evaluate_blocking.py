"""Measure candidate recall / candidate count / runtime for the blocking pipeline.

candidate recall = fraction of true (S1, matched_id) edges where matched_id appears in
that S1 entity's generated candidate set. This is the metric that upper-bounds every
downstream matching model's achievable recall (Phase 6/8 of the architecture log).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.blocking.candidate_generation import CandidateStats, iter_country_candidates  # noqa: E402
from src.utils.config import ARTIFACTS_DIR, BlockingConfig, REPORTS_DIR, TRAIN_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1-limit", type=int, default=None, help="cap S1 query rows (smoke test)")
    parser.add_argument("--s23-limit-per-country", type=int, default=None, help="cap S2+S3 rows per country (smoke test)")
    parser.add_argument("--entity-ids-file", type=Path, default=None, help="restrict S1 queries to this id list")
    parser.add_argument("--tag", type=str, default="blocking_eval")
    args = parser.parse_args()
    cfg = BlockingConfig()

    t0 = time.time()
    s1 = pl.read_csv(TRAIN_DIR / "train_source1.tsv", separator="\t", infer_schema=False).with_columns(
        pl.all().fill_null("")
    )
    s2 = pl.read_csv(TRAIN_DIR / "train_source2.tsv", separator="\t", infer_schema=False).with_columns(
        pl.all().fill_null("")
    )
    s3 = pl.read_csv(TRAIN_DIR / "train_source3.tsv", separator="\t", infer_schema=False).with_columns(
        pl.all().fill_null("")
    )
    s23 = pl.concat([s2, s3])
    del s2, s3

    if args.s23_limit_per_country:
        s23 = s23.filter(
            pl.int_range(pl.len()).over("country") < args.s23_limit_per_country
        )

    if args.entity_ids_file:
        wanted = set(np.loadtxt(args.entity_ids_file, dtype=str).tolist())
        s1 = s1.filter(pl.col("entity_id").is_in(wanted))
    if args.s1_limit:
        s1 = s1.head(args.s1_limit)

    print(f"[eval] s1={len(s1)} s23={len(s23)} (load took {time.time()-t0:.1f}s)", flush=True)

    stats = CandidateStats()
    all_candidates: dict[str, list[str]] = {}
    t2 = time.time()
    for country, result in iter_country_candidates(s1, s23, cfg, stats):
        all_candidates.update(result)
    gen_time = time.time() - t2
    print(f"[eval] candidate generation took {gen_time:.1f}s for {len(all_candidates)} S1 entities", flush=True)

    gt = pl.read_csv(TRAIN_DIR / "train_ground_truth.tsv", separator="\t", infer_schema=False).with_columns(
        pl.col("matched_entity_ids").fill_null("")
    )
    gt = gt.filter(pl.col("source1_entity_id").is_in(list(all_candidates.keys())))

    n_true_edges = 0
    n_recalled_edges = 0
    n_s1_with_matches = 0
    n_s1_fully_recalled = 0
    cand_counts = []

    for row in gt.iter_rows(named=True):
        s1_id = row["source1_entity_id"]
        matched = [m for m in row["matched_entity_ids"].split(",") if m]
        cand_set = set(all_candidates.get(s1_id, []))
        cand_counts.append(len(cand_set))
        if not matched:
            continue
        n_s1_with_matches += 1
        n_true_edges += len(matched)
        hits = sum(1 for m in matched if m in cand_set)
        n_recalled_edges += hits
        if hits == len(matched):
            n_s1_fully_recalled += 1

    cand_counts_arr = np.array(cand_counts)
    result = {
        "tag": args.tag,
        "n_s1_queries": len(all_candidates),
        "n_s1_with_true_matches": n_s1_with_matches,
        "edge_recall": round(n_recalled_edges / n_true_edges, 4) if n_true_edges else None,
        "entity_full_recall_pct": round(100 * n_s1_fully_recalled / n_s1_with_matches, 3) if n_s1_with_matches else None,
        "avg_candidates_per_entity": round(float(cand_counts_arr.mean()), 2),
        "median_candidates_per_entity": float(np.median(cand_counts_arr)),
        "p95_candidates_per_entity": float(np.percentile(cand_counts_arr, 95)),
        "max_candidates_per_entity": int(cand_counts_arr.max()) if len(cand_counts_arr) else 0,
        "channel_a_hit_rate_pct": round(100 * stats.channel_a_hits / stats.total_s1_processed, 3),
        "channel_b_hit_rate_pct": round(100 * stats.channel_b_hits / stats.total_s1_processed, 3),
        "channel_c_hit_rate_pct": round(100 * stats.channel_c_hits / stats.total_s1_processed, 3),
        "avg_candidates_before_cap": round(stats.total_candidates_before_cap / stats.total_s1_processed, 2),
        "generation_time_sec": round(gen_time, 1),
        "generation_time_per_1k_s1": round(1000 * gen_time / max(1, stats.total_s1_processed), 2),
    }
    print(json.dumps(result, indent=2))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[eval] wrote {out_path}")


if __name__ == "__main__":
    main()
