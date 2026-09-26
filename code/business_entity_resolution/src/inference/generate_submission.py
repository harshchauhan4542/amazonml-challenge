"""Generate the final submission: output/candidate_pairs.tsv and output/matching_results.tsv.

For every Source 1 entity in the required input file (train or test), runs blocking
(Phase 6), scores every retrieved candidate with the trained LightGBM matcher
(Phase 8), and applies the optimized threshold (Phase 10) to decide final matches.

Writes both output TSVs incrementally, one row per S1 entity as soon as its candidates
are scored — never accumulates the whole result set in memory (see Phase 7 Failure 5:
an earlier script did exactly that and drove the machine to 1.58GB free RAM).
"""

from __future__ import annotations

import argparse
import gc
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.blocking.candidate_generation import CandidateStats  # noqa: E402
from src.features.pair_features import FEATURE_NAMES, compute_pair_features_batch  # noqa: E402
from src.utils.config import ARTIFACTS_DIR, BlockingConfig, OUTPUT_DIR  # noqa: E402


_INDEX_WORKER_SCRIPT = str(Path(__file__).resolve().parents[1] / "blocking" / "index_worker.py")


class CandgenPool:
    """Runs candidate generation AND index building via plain `subprocess.run()` calls
    to `index_worker.py` — a genuinely independent OS process per task, not Python
    multiprocessing.

    Why (Entity_Resolution_Architecture.md Phase 14, three incidents in sequence):
    - Incident 1: per-query-chunk candidate generation done directly in the main
      process grew it to 7GB resident (free system RAM ~11.6GB -> ~3.6GB) after only
      ~1.1 of 7 planned chunks — repeated large numpy/scipy allocations do not reliably
      return memory to the OS via `del`+`gc.collect()` alone (a known CPython/NumPy
      allocator-retention behavior, not a logical leak).
    - Incident 2: fixing Incident 1 with `multiprocessing.Pool(maxtasksperchild=1)`
      solved the per-chunk loop, but the *pre-build* phase (building every shard's
      index once, up front) still ran in the main process and independently grew it
      by several GB.
    - Incident 3: after routing BOTH phases through `multiprocessing.Pool
      (maxtasksperchild=1)`, the process was observed to accumulate an abnormal number
      of OS handles (1.5M+, where a few hundred is normal for this workload) after
      only 2 pool tasks, correlating with it appearing to hang (low CPU, no further
      progress for 30+ minutes) rather than completing — consistent with a
      Windows-specific handle-leak in repeated Pool worker recycling, not a memory
      issue this time.

    Plain `subprocess.run()` sidesteps all of this: each task is a fully independent
    OS process with no shared pool/pipe/semaphore machinery to leak across calls. The
    OS unconditionally reclaims 100% of a terminated process's resources — memory AND
    handles — the moment it exits. Communication is via pickle files (payloads include
    numpy string arrays and a fitted TfidfVectorizer, not text-serializable).
    """

    def __init__(self, tmp_dir: Path):
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self._call_idx = 0

    def _call(self, task: dict) -> dict:
        self._call_idx += 1
        in_path = self.tmp_dir / f"task_{self._call_idx}.in.pkl"
        out_path = self.tmp_dir / f"task_{self._call_idx}.out.pkl"
        with open(in_path, "wb") as f:
            pickle.dump(task, f, protocol=pickle.HIGHEST_PROTOCOL)
        subprocess.run([sys.executable, _INDEX_WORKER_SCRIPT, str(in_path), str(out_path)], check=True)
        with open(out_path, "rb") as f:
            result = pickle.load(f)
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)
        return result

    def run(self, cache_path: Path, s1_ids, s1_names, s1_addrs, cfg: BlockingConfig) -> dict:
        return self._call(
            {"mode": "candgen", "cache_path": cache_path, "s1_ids": s1_ids, "s1_names": s1_names, "s1_addrs": s1_addrs, "cfg": cfg}
        )

    def build(self, entity_ids, names, addrs, cfg: BlockingConfig, cache_path: Path) -> None:
        self._call({"mode": "build", "entity_ids": entity_ids, "names": names, "addrs": addrs, "cfg": cfg, "cache_path": cache_path})

    def close(self) -> None:
        pass

N_WORKERS = max(1, (os.cpu_count() or 4) - 2)
PARALLEL_BATCH_SIZE = 20_000
# Bounds how many S1 queries' candidates are held in memory at once. An earlier
# version generated candidates for an ENTIRE country's S1 queries (up to 663k for
# test US) before scoring any of them — for a 2-shard country this meant the merged
# per-query candidate dict for all 663k queries stayed resident throughout, which
# measured at 7GB+ resident and drove free system RAM to ~4GB before being killed
# (Entity_Resolution_Architecture.md Phase 13/14). Chunking queries bounds memory to
# one chunk's candidates regardless of how many total S1 entities a country has.
QUERY_CHUNK_SIZE = 100_000


def _col(df, name):
    col = df[name]
    return col.to_numpy() if hasattr(col, "to_numpy") else col.values


class TsvWriter:
    """Streams one row per S1 entity to a TSV, buffering only a small chunk at a time.

    Supports append mode so each country can be processed by a separate OS-process
    invocation of this script (see module `__main__` / orchestration note) without
    each invocation clobbering the previous country's output."""

    def __init__(self, path: Path, header: str, flush_every: int = 5000, append: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not (append and path.exists())
        self.f = open(path, "a" if append else "w", encoding="utf-8", newline="\n")
        if write_header:
            self.f.write(header + "\n")
        self.buffer: list[str] = []
        self.flush_every = flush_every
        self.n_rows = 0

    def add(self, s1_id: str, ids: list[str]) -> None:
        self.buffer.append(f"{s1_id}\t{','.join(ids)}\n")
        self.n_rows += 1
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self.buffer:
            self.f.writelines(self.buffer)
            self.buffer = []

    def close(self) -> None:
        self.flush()
        self.f.close()


def _shard_boundaries(n: int, max_shard_docs: int) -> list[tuple[int, int]]:
    n_shards = max(1, -(-n // max_shard_docs))
    edges = np.linspace(0, n, n_shards + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_shards)]


def process_country(
    s1_sub: pl.DataFrame,
    s23_sub: pl.DataFrame,
    country: str,
    cfg: BlockingConfig,
    stats: CandidateStats,
    model: lgb.Booster,
    threshold: float,
    cand_writer: TsvWriter,
    match_writer: TsvWriter,
    cache_dir: Path,
) -> None:
    s1_ids = _col(s1_sub, "entity_id")
    s1_names = _col(s1_sub, "business_name")
    s1_addrs = _col(s1_sub, "business_address")
    s23_ids = _col(s23_sub, "entity_id")
    s23_names = _col(s23_sub, "business_name")
    s23_addrs = _col(s23_sub, "business_address")

    n23 = len(s23_ids)
    shards = _shard_boundaries(n23, cfg.max_shard_docs)
    print(f"[infer] country={country!r}: {len(s1_ids)} S1 queries against {n23} S2/S3 records in {len(shards)} shard(s)", flush=True)

    n1 = len(s1_ids)
    id_to_pos = {eid: pos for pos, eid in enumerate(s23_ids)}
    t_country = time.time()
    candgen_pool = CandgenPool(cache_dir / "_worker_tmp")

    # Pre-build (or confirm cached) every shard's index ONCE, up front, each in its
    # own throwaway process (see CandgenPool docstring, Incident 2) — building
    # sequentially in the main process was measured to grow it by multiple GB across
    # just 2 shards. Subsequent per-chunk loads-from-cache are then just
    # deserialization, not rebuilding.
    shard_cache_paths = []
    for i, (lo, hi) in enumerate(shards):
        cp = cache_dir / f"index_{country}_shard{i}of{len(shards)}_{hi-lo}.pkl"
        shard_cache_paths.append(cp)
        if not cp.exists():
            candgen_pool.build(s23_ids[lo:hi], s23_names[lo:hi], s23_addrs[lo:hi], cfg, cp)
    for chunk_start in range(0, n1, QUERY_CHUNK_SIZE):
        chunk_end = min(chunk_start + QUERY_CHUNK_SIZE, n1)
        c_ids = s1_ids[chunk_start:chunk_end]
        c_names = s1_names[chunk_start:chunk_end]
        c_addrs = s1_addrs[chunk_start:chunk_end]

        merged: dict[str, list] = {sid: [] for sid in c_ids}
        for i, (lo, hi) in enumerate(shards):
            # Runs in a throwaway process (see CandgenPool) so the ~1-2GB index
            # load + sparse-matrix work is guaranteed to be released back to the
            # OS when that process exits, not just dereferenced in this one.
            shard_result = candgen_pool.run(shard_cache_paths[i], c_ids, c_names, c_addrs, cfg)
            for sid, items in shard_result.items():
                merged[sid].extend(items)
            del shard_result
            gc.collect()

        candidates: dict[str, list] = {}
        for sid, items in merged.items():
            if len(items) > cfg.max_candidates_per_entity:
                items = sorted(items, key=lambda t: -t[1])[: cfg.max_candidates_per_entity]
            candidates[sid] = items
        del merged
        gc.collect()

        # A fresh ProcessPoolExecutor per chunk, not one shared across a whole
        # country's chunks — see CandgenPool's incidents. The same "long-lived process
        # accumulates memory" risk applies to any repeatedly-used pool, and this one
        # was the one part of the pipeline not yet fixed when a full run's US
        # partition (7 chunks) still drove free RAM from ~11GB toward ~3.5GB with a
        # process showing 1469s of accumulated CPU time (Entity_Resolution_Architecture.md
        # Phase 14, Failure 8d).
        with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
            _score_and_write_chunk(
                c_ids, c_names, c_addrs, s23_names, s23_addrs, id_to_pos, candidates,
                country, model, threshold, cand_writer, match_writer, executor,
            )
        print(
            f"    [infer] {chunk_end}/{n1} S1 queries done (elapsed {time.time()-t_country:.1f}s total)",
            flush=True,
        )
    candgen_pool.close()


def _score_and_write_chunk(
    s1_ids, s1_names, s1_addrs, s23_names, s23_addrs, id_to_pos: dict, candidates: dict,
    country: str, model: lgb.Booster, threshold: float,
    cand_writer: TsvWriter, match_writer: TsvWriter, executor: ProcessPoolExecutor,
) -> None:
    meta_batch: list[tuple] = []
    pending_batch: list[tuple] = []
    cand_ids_per_s1: dict[str, list[str]] = {}
    matched_per_s1: dict[str, list[str]] = {}

    def flush_scoring():
        if not pending_batch:
            return
        chunk_size = max(1, -(-len(pending_batch) // N_WORKERS))
        chunks = [pending_batch[i : i + chunk_size] for i in range(0, len(pending_batch), chunk_size)]
        results_per_chunk = list(executor.map(compute_pair_features_batch, chunks))
        feats_flat = [f for chunk_result in results_per_chunk for f in chunk_result]
        X = np.array([[feats[name] for name in FEATURE_NAMES] for feats in feats_flat], dtype=np.float32)
        probs = model.predict(X) if len(X) else np.array([])
        for (s1_id, cand_id), prob in zip(meta_batch, probs):
            cand_ids_per_s1.setdefault(s1_id, []).append(cand_id)
            if prob >= threshold:
                matched_per_s1.setdefault(s1_id, []).append(cand_id)

    for i, s1_id in enumerate(s1_ids):
        cand_list = candidates.get(s1_id, [])
        for cand_id, score, from_a, from_b, from_c in cand_list:
            pos = id_to_pos[cand_id]
            meta_batch.append((s1_id, cand_id))
            pending_batch.append(
                (s1_names[i], s1_addrs[i], country, s23_names[pos], s23_addrs[pos], country, score, from_a, from_b, from_c)
            )
        if not cand_list:
            cand_ids_per_s1.setdefault(s1_id, [])
        if len(pending_batch) >= PARALLEL_BATCH_SIZE:
            flush_scoring()
            meta_batch, pending_batch = [], []

    flush_scoring()
    for sid in s1_ids:
        cand_writer.add(sid, cand_ids_per_s1.pop(sid, []))
        match_writer.add(sid, matched_per_s1.pop(sid, []))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True, help="dir with source1/2/3.tsv (test or train)")
    parser.add_argument("--source1-file", type=str, default="test_source1.tsv")
    parser.add_argument("--source2-file", type=str, default="test_source2.tsv")
    parser.add_argument("--source3-file", type=str, default="test_source3.tsv")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=ARTIFACTS_DIR / "models" / "matcher.txt")
    parser.add_argument("--threshold-file", type=Path, default=ARTIFACTS_DIR / "models" / "matcher.threshold.txt")
    parser.add_argument("--cache-dir", type=Path, default=ARTIFACTS_DIR / "index_cache_test")
    parser.add_argument("--countries", type=str, default=None)
    parser.add_argument("--s1-limit-per-country", type=int, default=None)
    parser.add_argument("--s23-limit-per-country", type=int, default=None)
    parser.add_argument("--append", action="store_true", help="append to existing output TSVs instead of overwriting (for per-country subprocess invocations)")
    args = parser.parse_args()

    threshold = float(args.threshold_file.read_text().strip())
    print(f"[infer] using threshold={threshold}", flush=True)
    model = lgb.Booster(model_file=str(args.model))

    s1 = pl.read_csv(args.source_dir / args.source1_file, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    if args.s1_limit_per_country:
        s1 = s1.filter(pl.int_range(pl.len()).over("country") < args.s1_limit_per_country)
    s2 = pl.read_csv(args.source_dir / args.source2_file, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s3 = pl.read_csv(args.source_dir / args.source3_file, separator="\t", infer_schema=False).with_columns(pl.all().fill_null(""))
    s23 = pl.concat([s2, s3])
    del s2, s3
    gc.collect()
    if args.s23_limit_per_country:
        s23 = s23.filter(pl.int_range(pl.len()).over("country") < args.s23_limit_per_country)

    countries = s1["country"].unique().to_list()
    if args.countries:
        wanted = set(args.countries.split(","))
        countries = [c for c in countries if c in wanted]
    print(f"[infer] processing countries: {countries}", flush=True)

    cfg = BlockingConfig()
    stats = CandidateStats()
    cand_writer = TsvWriter(args.out_dir / "candidate_pairs.tsv", "source1_entity_id\tcandidate_entity_ids", append=args.append)
    match_writer = TsvWriter(args.out_dir / "matching_results.tsv", "source1_entity_id\tmatched_entity_ids", append=args.append)

    t0 = time.time()
    for country in countries:
        s1_sub = s1.filter(pl.col("country") == country)
        if len(s1_sub) == 0:
            continue
        s23_sub = s23.filter(pl.col("country") == country)
        process_country(s1_sub, s23_sub, country, cfg, stats, model, threshold, cand_writer, match_writer, args.cache_dir)
        del s23_sub
        gc.collect()
        print(f"[infer] country={country!r} done (elapsed {time.time()-t0:.1f}s)", flush=True)

    cand_writer.close()
    match_writer.close()
    print(f"[infer] COMPLETE: {match_writer.n_rows} S1 entities written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
