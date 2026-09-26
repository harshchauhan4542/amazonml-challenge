"""Centralized paths, seeds, and pipeline hyperparameters.

Nothing in this module reads any file; it only defines where things live and which
knobs the rest of the pipeline uses, so every script imports the same values instead
of hardcoding paths/constants independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../code/business_entity_resolution
PROJECT_ROOT = REPO_ROOT.parent.parent  # .../Amazon
DATASET_ROOT = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_ROOT / "train"
TEST_DIR = DATASET_ROOT / "test"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR = PROJECT_ROOT / "output"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

RANDOM_SEED = 42


@dataclass
class BlockingConfig:
    # Character n-gram range for the TF-IDF retrieval channel (name field). Starts at
    # 3, not 2: benchmarking (Phase 6 of the architecture log) found that including
    # bigrams made the query x index sparse similarity product NEAR DENSE — 500 query
    # rows against a 2M-doc index produced 851M nonzeros (85% density) because 2-char
    # n-grams over a small alphabet are common enough that almost every document
    # shares one with almost every query. TF-IDF weighting down-weights a common
    # gram's VALUE but does not remove its NONZERO ENTRY, so it does not fix sparsity
    # by itself — max_df (below) and dropping bigrams both do.
    name_ngram_range: tuple[int, int] = (3, 5)
    addr_ngram_range: tuple[int, int] = (3, 5)
    # Drop n-grams appearing in more than this fraction of a partition's documents
    # from the vocabulary entirely — these are exactly the "universal" grams that
    # caused the near-dense similarity product above. Swept empirically on a 200k-doc
    # sample (Phase 6): max_df=0.15 -> still 25.7% product density; max_df=0.05 with
    # ngram(3,5) -> 15.4%; max_df=0.02 -> 6.5% at 0.39s/500-query-chunk (10x
    # extrapolated corpus -> ~4s/chunk, safe). 0.03 is a conservative middle point.
    max_df: float = 0.03
    name_min_df: int = 3
    # Vocabulary caps for the TF-IDF channels — bound memory on the largest
    # (~4-5M record) country partitions regardless of raw corpus vocabulary size.
    name_max_features: int = 300_000
    addr_max_features: int = 300_000
    # Vocabulary/IDF are fit on a bounded random sample per partition, then applied
    # to `.transform()` the full partition — see CountryPartitionIndex docstring for
    # the benchmark that motivated this (fit_transform did not scale to 6M+ docs).
    tfidf_fit_sample_size: int = 200_000
    # Bounds how much work a single vectorizer.transform() call does — see
    # CountryPartitionIndex for why (observed inconsistent multi-minute stalls on one
    # large call; chunking gives progress visibility and bounds lost work on a stall).
    tfidf_transform_chunk_size: int = 200_000
    # Per-channel top-K before union / dedup.
    topk_name_tfidf: int = 25
    topk_addr_tfidf: int = 10
    # Channel B retrieval: probe only a query's N rarest n-grams (smallest posting
    # lists) via the inverted index, union their candidate pools, then score just
    # that pool exactly — never a brute matmul against the whole partition. See
    # CountryPartitionIndex docstring: brute matmul against a 2M-doc partition
    # benchmarked at 13.8s/500 queries (11% output density) — tens of hours at the
    # real ~1.7M-query test scale. Probing rarest grams bounds the pool size
    # independent of corpus size.
    name_probe_ngrams: int = 25
    name_candidate_pool_cap: int = 4000
    # ABSOLUTE cap (not a fraction of corpus size) on how many documents a gram's
    # posting list may contain before it is excluded from probing entirely. This is
    # what makes per-query cost independent of corpus size — max_df alone does not
    # (see CountryPartitionIndex docstring: max_df is a fraction, so posting lists
    # still grow linearly with N even after max_df filtering). 400 was too strict at
    # multi-million-doc scale: at 6.19M US docs, only 66% of vocabulary columns were
    # probeable (vs 81% at 2M), which measurably hurt edge_recall (0.596 full-corpus
    # vs the ~91% char-trigram-overlap ceiling found in Phase 3 EDA). Raised close to
    # name_candidate_pool_cap since the per-query POOL size is already bounded there
    # (accumulation breaks early once the pool exceeds the cap) — this value mainly
    # needs to avoid wasting the n_probe budget on one pathologically huge list.
    max_posting_list_len: int = 3000
    # Same absolute-cap lesson applied to Channel C (address digit-token backstop):
    # a bucket bigger than this is dropped entirely rather than dumping every entry,
    # unranked, into the candidate pool (see CountryPartitionIndex for the incident).
    max_digit_bucket: int = 300
    # Country partitions above this many S2/S3 records are split into multiple
    # sub-shards, each indexed and queried independently (results merged by score
    # across shards). Added after the ~6.19M-doc US train partition (239M nonzeros in
    # its TF-IDF matrix) reproducibly HUNG during index construction — not merely slow,
    # a 15-minute timeout was insufficient — while the ~4.13M-doc India partition
    # (~120M nonzeros) succeeded reliably across many separate runs with identical
    # code. This points to a threshold effect somewhere between those two sizes rather
    # than random external interference (Entity_Resolution_Architecture.md Phase 7).
    # 3.5M keeps every shard's nonzero count safely under India's proven-reliable
    # scale. This does not change retrieval semantics (still exact cosine similarity
    # within the hashed feature space) or recall — Channel A/C dictionaries and
    # posting lists are simply built per shard and results merged by score, same as
    # they would be from one larger index.
    max_shard_docs: int = 3_500_000
    # Hard cap on final candidates per S1 entity after channel union (data-driven, see
    # Phase 6 of the architecture log for the evidence behind this number).
    max_candidates_per_entity: int = 60


@dataclass
class SplitConfig:
    # Fraction / absolute size of S1 train entities held out for the classifier's own
    # validation set. Chosen for statistical stability of a macro-averaged per-entity
    # metric, not swept — this is an evaluation-design choice, not a hyperparameter.
    n_val_entities: int = 40_000
    # Size of the S1 entity pool used to build the pair-classifier TRAINING set (from
    # the complement of the validation entities). Originally 250,000; reduced after
    # measuring the per-query cost of full-corpus candidate generation + feature
    # extraction at ~48ms/query (500k-doc-corpus probe, Phase 7) — 250k entities would
    # have taken on the order of 4 hours for one labeled-dataset build, which does not
    # fit the challenge window on this hardware (Decision 0-A). 40,000 (matching the
    # validation set size) keeps the one-time build to well under an hour while still
    # giving a ~30-feature LightGBM model tens of thousands of positive examples
    # (positive rate measured at ~0.7% of candidate pairs, Phase 7) to train on.
    n_train_pool_entities: int = 40_000
