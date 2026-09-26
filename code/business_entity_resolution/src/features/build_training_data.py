"""Build the labeled pair dataset for the matching classifier.

Fuses candidate generation with feature extraction and labeling in a single pass over
each country partition, using the raw name/address arrays already held in memory for
that partition (from candidate generation) rather than building a separate global
entity_id -> record lookup over all ~10.3M S2/S3 records — an earlier standalone
diagnostic script that built such a lookup stalled repeatedly on this machine at full
corpus scale (Entity_Resolution_Architecture.md Phase 6.3), so this avoids repeating
that cost entirely.

MEMORY INCIDENT (Phase 7, see architecture log): the first version of this script
accumulated every row (~290k S1 entities x ~30-40 candidates each, ~9-12M rows) in a
single Python list before writing anything to disk. That grew to 9.27GB resident and
drove free system RAM down to 1.58GB, forcing the harness to kill the monitoring
shells for safety. Fixed by flushing to a new parquet part-file every
`flush_every_rows` rows instead of accumulating the whole dataset in memory — peak
memory is now bounded by one flush batch (~150k rows), independent of total dataset
size.

Output: `<out-dir>/part_NNNN.parquet` files, one row per (source1_entity_id,
candidate_entity_id) pair that survived blocking, with its pairwise features, a
`label` column (1 = true match per train_ground_truth.tsv, 0 = not a true match), and
a `split` column (`train_pool` / `val`). Read them all with
`polars.read_parquet(out_dir / "part_*.parquet")`.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.blocking.candidate_generation import CandidateStats, generate_candidates_sharded  # noqa: E402
from src.features.pair_features import compute_pair_features_batch  # noqa: E402
from src.utils.config import ARTIFACTS_DIR, BlockingConfig, TRAIN_DIR  # noqa: E402

FLUSH_EVERY_ROWS = 150_000
# Feature computation (pure-Python string/set work) does not release the GIL, so this
# is process-, not thread-, parallelized. Leave 1-2 cores free for the OS and whatever
# else is running rather than claiming all 8 — measured to matter on this machine
# (Entity_Resolution_Architecture.md Phase 6/7: sustained full-CPU load correlated
# with external interference / slowdowns in earlier single-process runs).
N_WORKERS = max(1, (os.cpu_count() or 4) - 2)
PARALLEL_BATCH_SIZE = 20_000


def _col(df, name):
    col = df[name]
    return col.to_numpy() if hasattr(col, "to_numpy") else col.values


def load_ground_truth_map(path: Path) -> dict[str, set[str]]:
    gt = pl.read_csv(path, separator="\t", infer_schema=False).with_columns(pl.col("matched_entity_ids").fill_null(""))
    return {
        row["source1_entity_id"]: {m for m in row["matched_entity_ids"].split(",") if m}
        for row in gt.iter_rows(named=True)
    }


def iter_rows_for_country(
    s1_sub: pl.DataFrame,
    s23_sub: pl.DataFrame,
    country: str,
    split_of: dict[str, str],
    gt_map: dict[str, set[str]],
    cfg: BlockingConfig,
    stats: CandidateStats,
    cache_dir: Path | None = None,
) -> Iterator[dict]:
    """Yields rows in batches (internally), never holding more than one
    `PARALLEL_BATCH_SIZE` chunk of fully-materialized feature dicts plus one country's
    candidate set (already bounded by max_candidates_per_entity) in memory at once.

    Candidate generation stays single-process (it needs the multi-GB blocking index,
    which is too expensive to copy to worker processes — see N_WORKERS comment).
    Feature computation is dispatched to a fresh `ProcessPoolExecutor` in batches of
    light, picklable tuples (no index involved) for real multi-core speedup, since it
    is pure-Python CPU-bound work that does not release the GIL.

    The executor is opened HERE, only around the feature-computation phase, not
    earlier, purely to avoid idle worker processes during the (already slow) index
    build — costs one extra pool spawn per country (~1-2s).

    Candidate generation goes through `generate_candidates_sharded`, which splits any
    partition above `cfg.max_shard_docs` into multiple smaller indices. This was the
    actual fix for a reproducible HANG (not mere slowness — a 15-minute timeout was
    insufficient) building the index for the full ~6.19M-doc US partition; the
    ~4.13M-doc India partition (about half the nonzeros) succeeded reliably across
    many runs with identical code, pointing to a size threshold rather than random
    external interference. See `generate_candidates_sharded`'s docstring.
    """
    s1_ids = _col(s1_sub, "entity_id")
    s1_names = _col(s1_sub, "business_name")
    s1_addrs = _col(s1_sub, "business_address")

    s23_ids = _col(s23_sub, "entity_id")
    s23_names = _col(s23_sub, "business_name")
    s23_addrs = _col(s23_sub, "business_address")

    print(f"[traindata] building index for country={country!r}: {len(s23_ids)} records", flush=True)
    id_to_pos = {eid: pos for pos, eid in enumerate(s23_ids)}

    candidates = generate_candidates_sharded(
        s1_ids, s1_names, s1_addrs, s23_ids, s23_names, s23_addrs, cfg, stats,
        return_details=True, cache_dir=cache_dir, country=country,
    )
    print(f"[traindata] country={country!r}: {len(s1_ids)} S1 queries -> candidates built", flush=True)
    gc.collect()

    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        print(f"[traindata] country={country!r}: feature-computation pool opened ({N_WORKERS} workers)", flush=True)

        def flush_batch(meta: list[tuple], pending: list[tuple]):
            if not pending:
                return
            t_batch = time.time()
            # Split pending across N_WORKERS chunks so each worker gets one map() task
            # instead of PARALLEL_BATCH_SIZE tiny ones (lower IPC/scheduling overhead).
            chunk_size = max(1, -(-len(pending) // N_WORKERS))
            chunks = [pending[i : i + chunk_size] for i in range(0, len(pending), chunk_size)]
            results_per_chunk = list(executor.map(compute_pair_features_batch, chunks))
            feats_flat = [f for chunk_result in results_per_chunk for f in chunk_result]
            print(
                f"    [features] batch of {len(pending)} pairs across {len(chunks)} chunks: {time.time()-t_batch:.2f}s "
                f"({1000*(time.time()-t_batch)/len(pending):.3f}ms/pair)",
                flush=True,
            )
            for (s1_id, cand_id, label), feats in zip(meta, feats_flat):
                row = {"source1_entity_id": s1_id, "candidate_entity_id": cand_id, "label": label, "split": split_of.get(s1_id, "unknown")}
                row.update(feats)
                yield row

        meta_batch: list[tuple] = []
        pending_batch: list[tuple] = []
        n_pos_found = 0
        n_pos_total = 0
        for i, s1_id in enumerate(s1_ids):
            true_matches = gt_map.get(s1_id, set())
            n_pos_total += len(true_matches)
            cand_list = candidates.get(s1_id, [])
            found_ids = set()
            for cand_id, score, from_a, from_b, from_c in cand_list:
                pos = id_to_pos[cand_id]
                label = int(cand_id in true_matches)
                if label:
                    found_ids.add(cand_id)
                meta_batch.append((s1_id, cand_id, label))
                pending_batch.append(
                    (s1_names[i], s1_addrs[i], country, s23_names[pos], s23_addrs[pos], country, score, from_a, from_b, from_c)
                )
            n_pos_found += len(found_ids)

            if len(pending_batch) >= PARALLEL_BATCH_SIZE:
                yield from flush_batch(meta_batch, pending_batch)
                meta_batch, pending_batch = [], []

        yield from flush_batch(meta_batch, pending_batch)

    if n_pos_total > 0:
        print(f"[traindata] country={country!r}: candidate-level positive recall = {n_pos_found}/{n_pos_total} ({100*n_pos_found/n_pos_total:.1f}%)", flush=True)


class PartWriter:
    """Buffers rows up to `flush_every` and writes each batch as its own parquet
    part-file — this is what bounds peak memory (see module docstring)."""

    def __init__(self, out_dir: Path, flush_every: int = FLUSH_EVERY_ROWS, clear: bool = True):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        existing = list(self.out_dir.glob("part_*.parquet"))
        if clear:
            for old in existing:
                old.unlink()
            self.part_idx = 0
        else:
            # Resume: keep existing parts, start numbering after the highest one found.
            self.part_idx = max((int(p.stem.split("_")[1]) for p in existing), default=-1) + 1
        self.flush_every = flush_every
        self.buffer: list[dict] = []
        self.total_rows = 0
        self.total_positive = 0

    def add(self, row: dict) -> None:
        self.buffer.append(row)
        self.total_positive += row["label"]
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        df = pl.DataFrame(self.buffer)
        path = self.out_dir / f"part_{self.part_idx:04d}.parquet"
        df.write_parquet(path)
        self.total_rows += len(self.buffer)
        print(f"[traindata] flushed {len(self.buffer)} rows -> {path} (total so far: {self.total_rows})", flush=True)
        self.part_idx += 1
        self.buffer = []
        del df
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR / "training_data" / "pairs")
    parser.add_argument("--s1-limit-per-country", type=int, default=None, help="cap S1 queries per country (smoke test)")
    parser.add_argument("--s23-limit-per-country", type=int, default=None, help="cap S2+S3 corpus per country (smoke test)")
    parser.add_argument("--flush-every", type=int, default=FLUSH_EVERY_ROWS)
    parser.add_argument("--cache-dir", type=Path, default=ARTIFACTS_DIR / "index_cache", help="cache built country indices here (see build_or_load_index)")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--countries", type=str, default=None, help="comma-separated subset of countries to process (resume support)")
    parser.add_argument("--clear-out-dir", action="store_true", help="clear --out-dir before writing (default: append/keep existing parts)")
    args = parser.parse_args()
    cache_dir = None if args.no_cache else args.cache_dir
    country_filter = set(args.countries.split(",")) if args.countries else None

    cfg = BlockingConfig()
    val_ids = set(np.loadtxt(ARTIFACTS_DIR / "splits" / "val_entity_ids.txt", dtype=str).tolist())
    pool_ids = set(np.loadtxt(ARTIFACTS_DIR / "splits" / "train_pool_entity_ids.txt", dtype=str).tolist())
    split_of = {eid: "val" for eid in val_ids}
    split_of.update({eid: "train_pool" for eid in pool_ids})
    wanted_ids = val_ids | pool_ids
    print(f"[traindata] {len(val_ids)} val + {len(pool_ids)} train_pool = {len(wanted_ids)} S1 entities", flush=True)

    s1 = pl.read_csv(TRAIN_DIR / "train_source1.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s1 = s1.filter(pl.col("entity_id").is_in(wanted_ids))
    if args.s1_limit_per_country:
        s1 = s1.filter(pl.int_range(pl.len()).over("country") < args.s1_limit_per_country)

    s2 = pl.read_csv(TRAIN_DIR / "train_source2.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s3 = pl.read_csv(TRAIN_DIR / "train_source3.tsv", separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s23 = pl.concat([s2, s3])
    del s2, s3
    gc.collect()
    if args.s23_limit_per_country:
        s23 = s23.filter(pl.int_range(pl.len()).over("country") < args.s23_limit_per_country)

    gt_map = load_ground_truth_map(TRAIN_DIR / "train_ground_truth.tsv")

    countries = s1["country"].unique().to_list()
    if country_filter:
        countries = [c for c in countries if c in country_filter]
    print(f"[traindata] processing countries: {countries}", flush=True)
    stats = CandidateStats()
    writer = PartWriter(args.out_dir, flush_every=args.flush_every, clear=args.clear_out_dir)
    t0 = time.time()
    print(f"[traindata] feature computation parallelized across {N_WORKERS} worker processes (pool opened per-country, not for the whole run)", flush=True)
    for country in countries:
        s1_sub = s1.filter(pl.col("country") == country)
        if len(s1_sub) == 0:
            continue
        s23_sub = s23.filter(pl.col("country") == country)
        for row in iter_rows_for_country(s1_sub, s23_sub, country, split_of, gt_map, cfg, stats, cache_dir):
            writer.add(row)
        del s23_sub
        gc.collect()
        print(f"[traindata] country={country!r} done, running total rows = {writer.total_rows + len(writer.buffer)} (elapsed {time.time()-t0:.1f}s)", flush=True)

    writer.flush()
    print(f"[traindata] COMPLETE: {writer.total_rows} total rows, {writer.total_positive} positive, in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
