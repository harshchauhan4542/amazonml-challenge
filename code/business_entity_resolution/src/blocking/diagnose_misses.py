"""Inspect a handful of true matches that blocking MISSED, to find the real cause
(normalization bug vs genuinely hard case) instead of guessing at more parameter sweeps.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.blocking.candidate_generation import CandidateStats, iter_country_candidates  # noqa: E402
from src.utils.config import ARTIFACTS_DIR, BlockingConfig, TRAIN_DIR  # noqa: E402
from src.utils.text_normalize import char_ngrams, jaccard, normalize_name  # noqa: E402


def main() -> None:
    cfg = BlockingConfig()
    val_ids = set(np.loadtxt(ARTIFACTS_DIR / "splits" / "val_entity_ids.txt", dtype=str)[:1500].tolist())

    s1 = pl.read_csv(TRAIN_DIR / "train_source1.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s1 = s1.filter(pl.col("entity_id").is_in(val_ids))
    s2 = pl.read_csv(TRAIN_DIR / "train_source2.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s3 = pl.read_csv(TRAIN_DIR / "train_source3.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s23 = pl.concat([s2, s3])
    s23_lookup = {row["entity_id"]: row for row in s23.iter_rows(named=True)}

    gt = pl.read_csv(TRAIN_DIR / "train_ground_truth.tsv", separator="\t", infer_schema=False).with_columns(
        pl.col("matched_entity_ids").fill_null("")
    )
    gt = gt.filter(pl.col("source1_entity_id").is_in(val_ids))
    gt_map = {row["source1_entity_id"]: [m for m in row["matched_entity_ids"].split(",") if m] for row in gt.iter_rows(named=True)}

    stats = CandidateStats()
    all_candidates: dict[str, list[str]] = {}
    for country, result in iter_country_candidates(s1, s23, cfg, stats):
        all_candidates.update(result)

    s1_lookup = {row["entity_id"]: row for row in s1.iter_rows(named=True)}

    missed_examples = []
    for s1_id, matched in gt_map.items():
        if not matched:
            continue
        cand_set = set(all_candidates.get(s1_id, []))
        for m in matched:
            if m not in cand_set:
                missed_examples.append((s1_id, m))
        if len(missed_examples) >= 25:
            break

    print(f"\n=== {len(missed_examples)} missed true-match examples ===\n")
    for s1_id, m_id in missed_examples:
        s1_row = s1_lookup.get(s1_id)
        m_row = s23_lookup.get(m_id)
        if s1_row is None or m_row is None:
            continue
        n1, n2 = normalize_name(s1_row["business_name"]), normalize_name(m_row["business_name"])
        g1, g2 = char_ngrams(n1, 3, 5), char_ngrams(n2, 3, 5)
        sim = jaccard(g1, g2)
        print(f"S1: {s1_row['business_name']!r} | {s1_row['business_address']!r} ({s1_row['country']})")
        print(f"M : {m_row['business_name']!r} | {m_row['business_address']!r} ({m_row['country']})")
        print(f"  normalized: {n1!r} vs {n2!r}  char(3-5)gram_jaccard={sim:.3f}")
        print()


if __name__ == "__main__":
    main()
