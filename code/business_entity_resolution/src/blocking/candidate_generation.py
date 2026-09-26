"""Multi-channel candidate generation (blocking) for entity resolution.

Design is evidence-driven from Phase 3 match-pattern EDA on 150,000 sampled true
matches from train_ground_truth (see Entity_Resolution_Architecture.md Phase 3):

  - country_match_pct           = 100.0%  -> partition by country: zero recall cost,
                                              removes the vast majority of the search
                                              space before any similarity computation.
  - exact_normalized_name_match = 36.8%   -> CHANNEL A: exact normalized-name hash join.
                                              Cheap (O(1) avg lookup), catches over a
                                              third of matches outright.
  - name_char3gram_jaccard>0    = 91.2%   -> CHANNEL B: character n-gram TF-IDF cosine
                                              retrieval on business_name is the primary
                                              recall driver; covers the large majority
                                              of matches including most abbreviation /
                                              typo / word-order variation.
  - shared_address_digit_token  = 79.6%   -> CHANNEL C: address-digit-token inverted
                                              index (street numbers, PIN/ZIP fragments).
                                              Backstop for the ~8.6% of matches with
                                              *zero* name-side lexical overlap (the
                                              transliteration / totally-reworded-name
                                              cases) that channels A/B structurally
                                              cannot retrieve.
  - name_char3gram_jaccard==0 AND
    name_token_jaccard==0      = 8.6%     -> this is the ceiling on what A+B can ever
                                              catch; channel C exists specifically to
                                              recover as much of this residual as the
                                              address field allows without external data.

No dense/semantic channel is used here (Decision 0-A): CPU-only, ~4.6GB free RAM,
~22.8B unblocked train pairs. A country-partitioned sparse character n-gram retrieval
is exact cosine similarity (not approximate) within the hashed feature space, so there
is no approximation-induced recall loss beyond the hashing-trick collision rate, which
is negligible at n_features=2**20 for corpora of this size.
"""

from __future__ import annotations

import gc
import pickle
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import BlockingConfig  # noqa: E402
from src.utils.text_normalize import digit_tokens, normalize_address, normalize_name  # noqa: E402


@dataclass
class CandidateStats:
    channel_a_hits: int = 0
    channel_b_hits: int = 0
    channel_c_hits: int = 0
    total_s1_processed: int = 0
    total_candidates_before_cap: int = 0
    total_candidates_after_cap: int = 0


class CountryPartitionIndex:
    """Precomputed retrieval structures for one country's worth of S2/S3 records."""

    def __init__(self, entity_ids: np.ndarray, names: np.ndarray, addresses: np.ndarray, cfg: BlockingConfig, verbose: bool = True):
        import time as _time

        self.entity_ids = entity_ids
        self.cfg = cfg
        n = len(entity_ids)
        t = _time.time()

        def _log(step: str) -> None:
            nonlocal t
            if verbose:
                print(f"    [index] {step}: {_time.time()-t:.1f}s", flush=True)
            t = _time.time()

        self.norm_names = np.array([normalize_name(x) for x in names], dtype=object)
        self.norm_addrs = np.array([normalize_address(x) for x in addresses], dtype=object)
        _log("normalize names+addresses")

        # Channel A: exact normalized-name -> row indices.
        self.exact_name_index: dict[str, list[int]] = defaultdict(list)
        for i, nm in enumerate(self.norm_names):
            if nm:
                self.exact_name_index[nm].append(i)
        _log("build exact-name index")

        # Channel B: char n-gram TF-IDF over normalized names, properly IDF-weighted
        # (NOT a raw hashing vectorizer) so ubiquitous grams like "co", "in", "an" do
        # not dominate the similarity signal or flood the sparse similarity product
        # with low-quality nonzeros. max_features caps vocabulary size (and therefore
        # memory) on the largest country partitions (~4-5M records).
        #
        # Benchmarked (see Phase 6 of the architecture log): fit_transform directly on
        # a 6.2M-doc partition did not finish in >10 minutes and was killed. Fitting
        # the vocabulary/IDF on a bounded random sample (vocabulary of short character
        # n-grams saturates well before 200k documents) and then only *transforming*
        # the full partition benchmarked at ~8s fit (200k docs) + ~42s transform per
        # 1M docs — i.e. the fit cost is what didn't scale, not the transform cost.
        fit_sample_size = min(cfg.tfidf_fit_sample_size, n)
        rng = np.random.default_rng(0)
        fit_idx = rng.choice(n, size=fit_sample_size, replace=False)
        self.name_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=cfg.name_ngram_range,
            max_features=cfg.name_max_features,
            sublinear_tf=True,
            min_df=cfg.name_min_df,
            max_df=cfg.max_df,
            dtype=np.float32,
        )
        self.name_vectorizer.fit(self.norm_names[fit_idx])
        _log(f"fit TF-IDF vocab on {fit_sample_size} sample")

        # Transform in bounded chunks rather than one call across the whole partition.
        # This machine has shown inconsistent multi-minute stalls on a single large
        # transform() call over an otherwise identical 2M-doc partition (worked once,
        # stalled twice) despite stable memory — consistent with external interference
        # (AV/indexing/thermal throttling) rather than an algorithmic blowup. Chunking
        # gives visible incremental progress and bounds how much work is lost if a
        # single chunk does stall and has to be killed.
        transform_chunk = cfg.tfidf_transform_chunk_size
        chunks = []
        for start in range(0, n, transform_chunk):
            end = min(start + transform_chunk, n)
            chunks.append(self.name_vectorizer.transform(self.norm_names[start:end]))
            if verbose:
                print(f"    [index]   transform chunk {end}/{n}", flush=True)
        self.name_vecs = sp.vstack(chunks, format="csr")
        del chunks
        _log(f"transform {n} docs -> {self.name_vecs.nnz} nnz")

        # Inverted index (posting list per n-gram feature) for Channel B retrieval.
        #
        # A brute query_vec @ name_vecs.T matmul against the full partition was
        # benchmarked (Phase 6) at 11% output density even after max_df/min_df
        # filtering — short business names drawn from a limited character vocabulary
        # mean almost every document shares SOME n-gram with almost every query at
        # multi-million-document scale. That is 13.8s per 500 queries against a 2M-doc
        # partition, i.e. tens of hours for the real ~1.7M-query test set against
        # ~5-6M-doc partitions — not viable.
        #
        # Standard fix (how real inverted-index blocking works, e.g. Lucene-style
        # retrieval, py_entitymatching's overlap blocking): never touch every document
        # that shares ANY n-gram with the query. Only probe the query's RAREST
        # n-grams (smallest posting lists) and score just the union of those small
        # candidate pools — not the whole corpus.
        #
        # IMPORTANT CORRECTION (found empirically, Phase 6): max_df is a *fraction* of
        # the partition (0.03 here), so a gram's posting list still grows linearly
        # with corpus size even after max_df filtering — a 5k-doc-partition benchmark
        # ran at 5.7ms/query, a 50k-doc partition (10x) at 48.6ms/query, ~8.5x slower,
        # not flat. "Rare relative to this corpus" is not the same as "a small
        # absolute number of postings." Fixed by ALSO excluding any gram whose
        # absolute posting-list length exceeds `max_posting_list_len` from ever being
        # probed, regardless of corpus size — this is what actually makes per-query
        # cost independent of N.
        csc = self.name_vecs.tocsc()
        self.col_doc_freq = np.diff(csc.indptr)  # nnz (doc count) per feature column
        self.posting_indices = csc.indices
        self.posting_indptr = csc.indptr
        # Boolean mask (size = vocab, bounded by name_max_features) — O(1) lookup
        # without the memory cost of a Python set over a large column-index range.
        self.probeable_mask = self.col_doc_freq <= cfg.max_posting_list_len
        del csc
        _log(f"build n-gram inverted index (posting lists); {int(self.probeable_mask.sum())}/{self.col_doc_freq.shape[0]} cols probeable")

        # Channel C: address digit-token inverted index (tokens len>=3 only — see
        # module docstring; length-2 digit tokens are too common, e.g. unit/floor
        # numbers, and flood buckets without adding precision).
        self.addr_digit_tokens = [digit_tokens(a) for a in self.norm_addrs]
        self.digit_index: dict[str, list[int]] = defaultdict(list)
        for i, toks in enumerate(self.addr_digit_tokens):
            for tok in toks:
                if len(tok) >= 3:
                    self.digit_index[tok].append(i)
        _log("build digit-token index")
        # Any bucket bigger than this is an uninformative token (e.g. a common PIN
        # prefix shared by an entire city) — drop it rather than let it flood
        # candidates for every query that happens to share it. ABSOLUTE cap, not a
        # fraction of corpus size (n // 200): the same mistake as the original
        # max_posting_list_len — a fraction still scales unboundedly with N (at 6.19M
        # docs, n//200 = 30,934, and EVERY entry in a bucket under that threshold was
        # added to the candidate pool with no further top-k limiting, unlike Channel
        # B). This was very likely the dominant contributor to avg_candidates_before_cap
        # measuring ~2500 on the full corpus (Phase 6) despite Channel B being capped
        # to topk_name_tfidf candidates.
        self.max_digit_bucket = cfg.max_digit_bucket

        self.n = n


def build_or_load_index(
    entity_ids: np.ndarray,
    names: np.ndarray,
    addresses: np.ndarray,
    cfg: BlockingConfig,
    cache_path: Path | None = None,
) -> CountryPartitionIndex:
    """Build a CountryPartitionIndex, or load one already built and cached to disk.

    Added after repeated intermittent stalls on this machine while building the
    largest (~6.19M-doc) partition (Entity_Resolution_Architecture.md Phase 7) — the
    stall point moved between different sub-steps across retries (inverted-index
    build, then digit-index build), consistent with transient external system
    interference rather than a deterministic bug in any one step. Each failed attempt
    threw away ~5 minutes of already-completed index-build work. Caching the finished
    index to disk means a later pipeline stage failing never forces a full rebuild —
    load once, reuse for every subsequent script/run against the same corpus slice.
    """
    if cache_path is not None and cache_path.exists():
        print(f"[blocking] loading cached index from {cache_path}", flush=True)
        t0 = time.time()
        with open(cache_path, "rb") as f:
            index = pickle.load(f)
        print(f"[blocking] loaded cached index ({index.n} docs) in {time.time()-t0:.1f}s", flush=True)
        return index

    index = CountryPartitionIndex(entity_ids, names, addresses, cfg)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp")
        t0 = time.time()
        with open(tmp_path, "wb") as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(cache_path)  # atomic on both POSIX and Windows (NTFS)
        print(f"[blocking] cached index to {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return index


def _col(df, name):
    col = df[name]
    return col.to_numpy() if hasattr(col, "to_numpy") else col.values


def generate_candidates_sharded(
    s1_ids: np.ndarray,
    s1_names: np.ndarray,
    s1_addrs: np.ndarray,
    s23_ids: np.ndarray,
    s23_names: np.ndarray,
    s23_addrs: np.ndarray,
    cfg: BlockingConfig,
    stats: CandidateStats,
    return_details: bool = False,
    cache_dir: Path | None = None,
    country: str = "",
) -> dict[str, list]:
    """Build and query one country's corpus as N_SHARDS smaller indices instead of one
    large one when it exceeds `cfg.max_shard_docs`, merging each query's candidates
    across shards by score afterward.

    Why: the ~6.19M-doc US train partition (239M nonzeros in its TF-IDF matrix)
    reproducibly HUNG during index construction on this machine — a 15-minute timeout
    was not enough — while the ~4.13M-doc India partition (~120M nonzeros) succeeded
    reliably across many separate full runs with byte-identical code. That points to a
    threshold effect between those two sizes, not random external interference as
    first assumed. Sharding keeps every individual index build at or below India's
    proven-reliable scale. Semantics are unchanged: still exact cosine similarity
    within the hashed feature space (no approximation from sharding), and Channel A/C
    still fire per shard with results merged the same way Channel B's own per-query
    top-k already merges scores — see `generate_candidates_for_partition`.
    """
    n = len(s23_ids)
    n_shards = max(1, -(-n // cfg.max_shard_docs))
    if n_shards == 1:
        cache_path = (cache_dir / f"index_{country}_{n}.pkl") if cache_dir else None
        index = build_or_load_index(s23_ids, s23_names, s23_addrs, cfg, cache_path)
        result = generate_candidates_for_partition(s1_ids, s1_names, s1_addrs, index, cfg, stats, return_details=True)
        del index
        gc.collect()
    else:
        print(f"[blocking] country={country!r}: {n} records > max_shard_docs, splitting into {n_shards} shards", flush=True)
        boundaries = np.linspace(0, n, n_shards + 1, dtype=int)
        merged: dict[str, list] = {sid: [] for sid in s1_ids}
        for shard_i in range(n_shards):
            lo, hi = boundaries[shard_i], boundaries[shard_i + 1]
            print(f"[blocking] country={country!r}: shard {shard_i+1}/{n_shards} ({hi-lo} records)", flush=True)
            cache_path = (cache_dir / f"index_{country}_shard{shard_i}of{n_shards}_{hi-lo}.pkl") if cache_dir else None
            index = build_or_load_index(s23_ids[lo:hi], s23_names[lo:hi], s23_addrs[lo:hi], cfg, cache_path)
            shard_result = generate_candidates_for_partition(s1_ids, s1_names, s1_addrs, index, cfg, stats, return_details=True)
            for sid, items in shard_result.items():
                merged[sid].extend(items)
            del index, shard_result
            gc.collect()
        # Re-cap the union across shards by score (each shard already capped to
        # max_candidates_per_entity on its own, so a query can have up to
        # n_shards * max_candidates_per_entity here before this final re-cap).
        result = {}
        for sid, items in merged.items():
            if len(items) > cfg.max_candidates_per_entity:
                items = sorted(items, key=lambda t: -t[1])[: cfg.max_candidates_per_entity]
            result[sid] = items

    if return_details:
        return result
    return {sid: [c for c, *_ in items] for sid, items in result.items()}


def iter_country_candidates(
    s1_df, s23_df, cfg: BlockingConfig, stats: CandidateStats, return_details: bool = False, cache_dir: Path | None = None
):
    """Process ONE country partition at a time: build its index (sharded if large,
    see `generate_candidates_sharded`), generate every S1 candidate set for that
    country, then free the index before moving to the next.

    This replaced an earlier design (`build_partition_indices`, kept below removed)
    that built and held every country's index simultaneously. That version was
    measured (Phase 6 of the architecture log) to drop free system RAM from ~11GB to
    ~1GB with just 2 of 3 countries' indices resident at once (2M docs/country) —
    unsafe on this machine, and would not survive scaling to the full ~10M-record
    corpus or the 3-country test set. Never hold more than one country's index at a
    time; a query never needs a different country's candidates (country_match_pct was
    measured at 100.0% on true matches in Phase 3 EDA, so this costs zero recall).
    """
    countries = s23_df["country"].unique()
    if hasattr(countries, "to_list"):
        countries = countries.to_list()

    for country in countries:
        s1_sub = s1_df.filter(s1_df["country"] == country) if hasattr(s1_df, "filter") else s1_df[s1_df["country"] == country]
        if len(s1_sub) == 0:
            continue

        s23_sub = s23_df.filter(s23_df["country"] == country) if hasattr(s23_df, "filter") else s23_df[s23_df["country"] == country]
        print(f"[blocking] building index for country={country!r}: {len(s23_sub)} records", flush=True)

        result = generate_candidates_sharded(
            _col(s1_sub, "entity_id"), _col(s1_sub, "business_name"), _col(s1_sub, "business_address"),
            _col(s23_sub, "entity_id"), _col(s23_sub, "business_name"), _col(s23_sub, "business_address"),
            cfg, stats, return_details=return_details, cache_dir=cache_dir, country=country,
        )
        del s23_sub
        gc.collect()
        print(f"[blocking] country={country!r}: {len(s1_sub)} S1 queries processed", flush=True)
        yield country, result


def generate_candidates_for_partition(
    s1_ids: np.ndarray,
    s1_names: np.ndarray,
    s1_addrs: np.ndarray,
    index: CountryPartitionIndex,
    cfg: BlockingConfig,
    stats: CandidateStats,
    return_details: bool = False,
) -> dict[str, list]:
    """Returns {s1_entity_id: [candidate_entity_id, ...]} for one country partition.

    With `return_details=True`, each entry is instead a list of
    `(candidate_entity_id, score, from_a, from_b, from_c)` tuples — used by the
    training-data builder (Phase 7/8) so the classifier can use retrieval score and
    channel provenance as features, without recomputing them.
    """
    result: dict[str, list] = {}
    n = len(s1_ids)

    norm_names = [normalize_name(x) for x in s1_names]
    norm_addrs = [normalize_address(x) for x in s1_addrs]
    addr_digits = [digit_tokens(a) for a in norm_addrs]

    query_vecs = index.name_vectorizer.transform(norm_names).tocsr().astype(np.float32)
    k = min(cfg.topk_name_tfidf, index.n)
    n_probe = cfg.name_probe_ngrams
    max_pool = cfg.name_candidate_pool_cap

    log_every = max(1, n // 10)
    t_log = time.time()
    for i in range(n):
        s1_id = s1_ids[i]
        # Track a score per candidate as we find it, rather than recomputing string
        # similarity later — the capping step below used to call char_ngrams() on
        # corpus documents fresh for every query (an O(candidate_pool) redundant
        # string-processing cost on the hot path); this reuses signal already computed
        # during retrieval instead. Channel A (exact name match) gets the max score so
        # it always survives capping.
        scores: dict[int, float] = {}
        from_a: set[int] = set()
        from_b: set[int] = set()
        from_c: set[int] = set()

        # Channel A
        exact_hits = index.exact_name_index.get(norm_names[i], [])
        if exact_hits:
            stats.channel_a_hits += 1
            for h in exact_hits:
                scores[h] = 1.0
                from_a.add(h)

        # Channel B — inverted-index retrieval: probe only the query's rarest
        # n-grams (smallest posting lists), not the whole corpus. See the
        # CountryPartitionIndex docstring for why brute matmul does not scale here.
        b_before = len(scores)
        q_start, q_end = query_vecs.indptr[i], query_vecs.indptr[i + 1]
        q_cols_all = query_vecs.indices[q_start:q_end]
        # Only probe grams with a bounded absolute posting-list length (see
        # CountryPartitionIndex docstring) — this is what keeps per-query cost
        # independent of corpus size, not just "relatively rare."
        q_cols = q_cols_all[index.probeable_mask[q_cols_all]]
        if len(q_cols) == 0 and len(q_cols_all) > 0:
            # No gram in this query is under the absolute cap (e.g. a very generic
            # name in a huge partition) — fall back to the single globally rarest
            # gram so Channel B still fires rather than silently contributing nothing.
            q_cols = q_cols_all[[int(np.argmin(index.col_doc_freq[q_cols_all]))]]
        if len(q_cols) > 0:
            freqs = index.col_doc_freq[q_cols]
            order = np.argsort(freqs)[:n_probe]  # rarest grams first
            pool: set[int] = set()
            for oc in order:
                col = q_cols[oc]
                p_start, p_end = index.posting_indptr[col], index.posting_indptr[col + 1]
                pool.update(index.posting_indices[p_start:p_end].tolist())
                if len(pool) > max_pool:
                    break
            if pool:
                pool_arr = np.fromiter(pool, dtype=np.int64, count=len(pool))
                sub = index.name_vecs[pool_arr]  # (|pool|, V) csr
                q_vec = query_vecs[i]  # (1, V) csr
                sims = np.asarray((sub @ q_vec.T).todense()).ravel()
                if len(sims) > k:
                    top_local = np.argpartition(-sims, k)[:k]
                else:
                    top_local = np.arange(len(sims))
                for t in top_local:
                    c = int(pool_arr[t])
                    s = float(sims[t])
                    from_b.add(c)
                    if s > scores.get(c, -1.0):
                        scores[c] = s
        if len(scores) > b_before:
            stats.channel_b_hits += 1

        if i > 0 and i % log_every == 0:
            print(f"    [candgen] {i}/{n} queries ({time.time()-t_log:.1f}s for last {log_every})", flush=True)
            t_log = time.time()

        # Channel C — only fire on tokens with a manageable bucket size. This channel
        # exists specifically for the ~8.6% of true matches with near-zero name
        # overlap (Phase 3 EDA), so a digit-token hit is given a modest fixed score —
        # low priority relative to a real name-similarity score, but still likely to
        # survive capping since most queries have far fewer than
        # max_candidates_per_entity total candidates (avg ~25-30, see Phase 6 probes).
        c_before = len(scores)
        for tok in addr_digits[i]:
            bucket = index.digit_index.get(tok)
            if bucket and len(bucket) <= index.max_digit_bucket:
                for c in bucket:
                    from_c.add(c)
                    if c not in scores:
                        scores[c] = 0.05
        if len(scores) > c_before:
            stats.channel_c_hits += 1

        stats.total_candidates_before_cap += len(scores)

        if len(scores) > cfg.max_candidates_per_entity:
            top_items = sorted(scores.items(), key=lambda kv: -kv[1])[: cfg.max_candidates_per_entity]
            candidates = [c for c, _ in top_items]
        else:
            candidates = list(scores.keys())

        stats.total_candidates_after_cap += len(candidates)
        if return_details:
            result[s1_id] = [
                (index.entity_ids[c], scores[c], c in from_a, c in from_b, c in from_c) for c in candidates
            ]
        else:
            result[s1_id] = [index.entity_ids[c] for c in candidates]

    stats.total_s1_processed += n

    return result
