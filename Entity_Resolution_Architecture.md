# Entity Resolution Architecture — Progressive Engineering Log

Amazon ML Challenge 2026 — Business Entity Resolution.
This is a living document. Nothing below is deleted when superseded; superseded
decisions are struck through with a note on why, and the new decision follows.

---

## PHASE 0 — Repository & Environment Understanding

### 0.1 Repository inventory (as received)

```
D:\Placement Prep\Amazon\
├── dataset/
│   ├── README.md                       problem statement (authoritative spec)
│   ├── Documentation_template.md       methodology template to fill in for submission
│   ├── utils/validate_submission.py    official offline validator (stdlib only)
│   ├── train/
│   │   ├── train_source1.tsv           2,206,821 rows  (210 MB)
│   │   ├── train_source2.tsv           5,034,616 rows  (489 MB)
│   │   ├── train_source3.tsv           5,285,603 rows  (503 MB)
│   │   └── train_ground_truth.tsv      2,206,821 rows  (127 MB)
│   └── test/
│       ├── test_source1.tsv            1,732,544 rows  (175 MB)
│       ├── test_source2.tsv            4,887,273 rows  (509 MB)
│       └── test_source3.tsv            5,082,316 rows  (506 MB)
├── guidelines/                         official PDFs (rules, key instructions, email updates)
├── Gemini-Startresearch.pdf            pre-existing AI-generated research report (hypothesis, NOT ground truth)
├── skill.md                            ML engineering discipline skill (process guardrails)
└── code/business_entity_resolution/    this project's source tree (created in Phase 0)
```

No pre-existing source code, notebooks, or experiment artifacts existed before this
project started — this is a greenfield implementation.

### 0.2 Environment / compute inventory (measured, not assumed)

| Resource | Value | Source |
|---|---|---|
| OS | Windows 11, Git-Bash/PowerShell tool access | `platform` |
| Python | 3.13.13 | `python3 --version` |
| CPU cores | 8 | `nproc` |
| Total RAM | ~17.0 GB | `psutil.virtual_memory()` |
| RAM free at project start | ~4.6 GB | `psutil.virtual_memory()` (rest held by OS/other apps) |
| GPU | **None detected** (`nvidia-smi` not found) | `nvidia-smi` |
| Internet access | Yes (pip install succeeds) | `pip install --dry-run` |
| Pre-installed ML libs | numpy, pandas, scikit-learn, RapidFuzz, sentence-transformers, torch (CPU wheel), transformers | `pip list` |
| Installed this session | lightgbm 4.7.0 | `pip install lightgbm` |

**This is decisive for architecture selection** — see Decision 0-A below.

### Decision 0-A: Reject the GPU-dependent BGE-M3 + Cross-Encoder pipeline as the primary architecture

**Context:** `Gemini-Startresearch.pdf` (a pre-existing AI research report, treated here as
a *hypothesis*, not a spec) recommends `BAAI/bge-m3` (568M params) dense+sparse dual
retrieval indexed with `faiss-gpu`, followed by fine-tuning `BAAI/bge-reranker-v2-m3` as
a cross-encoder, run over the full corpus (train: 2.2M S1 × 10.3M S2∪S3; test: 1.73M S1 ×
9.97M S2∪S3).

**Alternatives considered:**
- BGE-M3 retrieval + BGE cross-encoder reranker exactly as proposed (GPU-oriented).
- BGE-M3 retrieval on CPU only, no reranker fine-tuning.
- A smaller multilingual sentence-transformer (e.g. `paraphrase-multilingual-MiniLM-L12-v2`,
  118M params) for retrieval only, no cross-encoder.
- Purely classical/lexical pipeline: normalized-key blocking + character n-gram TF-IDF
  blocking + hand-engineered similarity features + LightGBM classifier.

**Reason for rejection of the GPU pipeline:**
1. **No GPU is available on this machine.** The challenge explicitly runs on the
   participant's own desktop/laptop (`guidelines PDF, "Simultaneous Logins and
   Accessibility"` — desktop/laptop only, no mention of provided compute). `faiss-gpu`
   cannot install or run at all here; `torch` is the CPU-only wheel.
2. **Scale makes full-corpus transformer encoding computationally unrealistic on CPU
   in the available time.** Encoding ~10.3M S2∪S3 records + 2.2M S1 records
   (~12.5M short texts) with a 568M-parameter transformer on 8 CPU cores, at an
   optimistic 50–100 sentences/sec for a model this size on CPU, is roughly
   35–70 hours for embedding generation alone — before candidate search, reranker
   fine-tuning, or test-set inference (another ~10M records). This is not a "slower but
   fine" cost; it does not fit inside a 3-day hackathon window run on a laptop.
3. **RAM is a hard constraint, not just a speed one.** ~4.6 GB free RAM cannot hold a
   568M-param model checkpoint (~2.2 GB fp32 / ~1.1 GB fp16) *plus* a 1024-dim dense
   index for 10.3M vectors (10.3M × 1024 × 4 bytes ≈ 42 GB in fp32, ~21 GB fp16) *plus*
   pandas DataFrames for the source files. This alone rules out `IndexFlatIP` over the
   full corpus regardless of GPU/CPU.
4. **The report's own "Recommended Baseline" section (§18) independently proposes
   TF-IDF blocking + string-distance features + a gradient-boosted classifier as the
   correct *first* step**, which is compatible with the compute actually available.

**Decision:** Build the primary, submitted pipeline as a **classical / lexical
retrieve-and-rank system**: multi-key blocking (normalized exact keys + character
n-gram TF-IDF cosine retrieval, restricted per-`country` partition and computed with
sparse matrices / batched top-k, never a dense `IndexFlatIP` over the full corpus) for
candidate generation, followed by hand-engineered pairwise similarity features and a
LightGBM classifier for scoring, with an F0.5-optimized decision threshold.

A smaller CPU-feasible multilingual sentence embedding (e.g. a MiniLM-class
multilingual model, ~100–120M params, well inside the 8B parameter license/size cap) is
evaluated **empirically** in Phase 6 as an *additional* blocking channel or feature —
only kept if it measurably improves candidate recall or classifier F0.5 over the
lexical baseline at a runtime cost that still fits the available compute. It is not
assumed a priori to be necessary, contradicting the research report's claim that
"standard approaches are structurally incapable" — that claim is untested and will be
checked against this specific dataset's actual transliteration/multilingual prevalence
in Phase 3 EDA before being accepted or rejected.

**Trade-offs accepted:** likely lower recall on pure cross-lingual transliteration pairs
(e.g. Devanagari S1 name vs. Latin-script S2 name for the same business) than a
fine-tuned multilingual cross-encoder would achieve, in exchange for a pipeline that
(a) actually runs to completion on this hardware within the challenge window, (b)
produces a small, well-justified `candidate_pairs.tsv` (explicitly rewarded per the
challenge's email update — smaller candidate sets rank higher independent of the
leaderboard score), and (c) is fully reproducible by any grader on commodity hardware
without a GPU, which the submission's `code/` package must guarantee.

**Status:** ACTIVE — primary architecture. Will be revisited if Phase 3 EDA shows
transliteration pairs are a large enough share of true matches that lexical methods
provably cannot reach acceptable recall on them, in which case a *targeted*, size-budgeted
multilingual embedding channel will be added for the affected subset only (not a full
corpus re-encoding).

---

## PHASE 1 — Problem Understanding (formal)

- **Input:** three record sets, `S1` (train 2,206,821 / test 1,732,544 rows, deduplicated
  reference), `S2`, `S3` (train/test, noisy). Columns: `entity_id, business_name,
  business_address, country`.
- **Target (train only):** `train_ground_truth.tsv` — for every `S1` id, a
  comma-separated list (possibly empty) of matching `S2`/`S3` ids.
- **Prediction unit:** pairwise binary "same real-world business" relation between one
  `S1` record and one `S2∪S3` record, aggregated per `S1` entity into a variable-length
  match list (0..N).
- **Two required outputs per README:**
  - `candidate_pairs.tsv` — the *exact* set fed to the final scoring model (last
    blocking/filtering stage, not an earlier loose pass).
  - `matching_results.tsv` — the final thresholded predictions; every match must be a
    subset of that S1's candidates.
- **Metric:** per-S1-entity F0.5 (precision weighted 2× over recall), macro-averaged over
  *all* S1 test entities including singletons (empty ground truth ⇒ empty prediction
  scores 1.0; any false positive on a singleton scores 0.0).
- **Country is an open set:** test set adds `France`, unseen in training. The pipeline
  must not hardcode or one-hot restrict to `{US, India}`.
- **Explicit non-goals / prohibitions:** no external entity/business lookups, no
  geocoding APIs, no external data augmentation of any kind. Final model ≤ 8B params,
  MIT/Apache-2.0 licensed. Candidate-set size is itself scored (smaller, well-justified
  blocking ranks higher, per the challenge email update), independent of leaderboard
  F0.5.

---

## PHASE 2 — Dataset Audit (quantitative, full-file scan)

Script: `code/business_entity_resolution/src/data/eda.py`. Every source file was read
in full (not sampled) for row counts, dtypes, duplicates, missingness, and length
distributions; a stratified 60k-row sample per file was used only for the per-character
Unicode-script scan (too slow in pure Python over 5M+ rows, and the sample size gives
tight confidence intervals at this scale). Raw output: `reports/eda_report.json`.

### 2.1 Row counts (ground truth for architecture sizing — not the report's assumed numbers)

| File | Rows |
|---|---|
| train_source1 | 2,206,821 |
| train_source2 | 5,034,616 |
| train_source3 | 5,285,603 |
| train_ground_truth | 2,206,821 |
| test_source1 | 1,732,544 |
| test_source2 | 4,887,273 |
| test_source3 | 5,082,316 |

Train S23 union ≈ 10.32M records, test S23 union ≈ 9.97M records. Full Cartesian
product S1×S23 ≈ **22.8 billion pairs (train)**, **17.3 billion pairs (test)** —
confirms blocking is mandatory, not optional, exactly as both the research report and
challenge emails state.

### 2.2 Schema / integrity

- No duplicate `entity_id` in any file (train or test, all three sources) — clean primary
  keys, no need for row-level ID dedup.
- `business_name` is **never empty** in any file (0.0% across all 6 files).
- `business_address` is empty in **0.0% of S1** (train and test) but **2.6%–3.4% of
  S2/S3** (both train and test, both splits) — S1 (the reference/query side) is
  reliably populated; S2/S3 (the noisy target side) sometimes has no address at all.
  **Implication:** address-based features must handle a real, non-trivial empty-address
  case on the candidate side; a blocking strategy that hard-requires an address token
  match will systematically lose ~3% of S2/S3 records as blocking candidates.
- Exact duplicate `(business_name, business_address)` rows exist in S2/S3
  (18.9k–25.9k rows, ~0.35–0.51% of each file) but **not in S1** — S1 lives up to its
  billing as "the deduplicated reference source."
- `country` is never empty. Train: exactly `{US, India}` as documented. Test: `{US,
  India, France}` confirmed, France is ~13–15% of every test file (259k/1.73M S1,
  703k/4.89M S2, 732k/5.08M S3) — a substantial slice, not an edge case to handle
  loosely.

### 2.3 Text characteristics

- Name length: mean ~24–26 chars, median ~24–25, p95 ~37–42, across all files/splits —
  short strings, consistent across sources. Address length: mean ~46–57 chars, median
  ~37–50, p95 ~91–105 — S1 addresses run longer (p95 103–105) than S2/S3 (p95 91–99).
- Legal-suffix tokens (Inc/LLC/Ltd/Pvt/Corp/…) appear in **48–63% of names** across
  every file — normalization of these suffixes is high-value, not a minor cleanup step.
- `&` appears in ~4–5% of names, digits in 1.2–5.1% of names (higher in S2/S3 than S1),
  URL-like substrings (`.com`, `www.`, etc.) in ~3–4% of S2/S3 names and **0% of S1**
  names — S2 in particular sometimes carries a domain name as the business name (see
  raw example `S2-49942811 Delta Tetlecom` type records and observed `wilfordhancock.com`
  as an S3 business_name in the raw file preview) — must not be stripped as noise, since
  it may itself be a matchable identity token.

### 2.4 Script / multilingual prevalence (measured, not assumed)

Sampled (60k rows/file) Unicode-block scan of `business_name`:

| Script | train_S2 | train_S3 | test_S2 | test_S3 |
|---|---|---|---|---|
| Devanagari | 5.31% | 2.97% | 6.40% | 3.58% |
| Latin-extended (accented, e.g. French) | 5.62% | 6.28% | 7.64% | 8.15% |
| Tamil/Telugu/Kannada/Malayalam/Bengali/Gujarati/Gurmukhi/Oriya (each) | 0.07–0.76% | 0.07–0.76% | 0.09–0.93% | 0.09–0.55% |
| test_source1 | — Devanagari/Indic scripts **not observed in the 60k sample** (only 2.4% latin-extended, i.e. French accents) | | | |

**Reading this evidence against Decision 0-A / the research report's central claim:**
non-Latin-script business names are real but represent roughly **5–7% of S2/S3 records
individually for Devanagari**, and **under 1% each** for the other seven Indic scripts
sampled — combined non-Latin-script names are on the order of 8–12% of India-country
S2/S3 records, not a dominant fraction of the overall dataset. Critically, **S1 (the
query side) shows ~0% non-Latin script names in this sample** — S1 business names
appear to be consistently Latin/English-transliterated already. This means the hardest
claimed failure mode ("S1 in English, S2 in native Devanagari, no shared tokens") is a
real but minority pattern confined to the India-country S2/S3 side, not the majority
case the research report's tone implies. This is evaluated quantitatively for match
*pairs specifically* in Phase 3 below, which is the number that actually matters for
blocking recall.

### 2.5 Ground truth structure — corrects a specific claim in the research report

| Metric | Value |
|---|---|
| S1 entities (train) | 2,206,821 |
| Singletons (zero matches) | 123,247 (**5.59%**) |
| Exactly one match | 119,157 (5.40%) |
| Multiple matches (2+) | 1,964,417 (**89.02%**) |
| Mean matches per S1 | 3.46 |
| Max matches per S1 | 11 |
| p95 / p99 matches per S1 | 6 / 8 |
| Total positive edges | 7,638,365 (3,693,619 → S2, 3,944,746 → S3) |

**Correction of Decision-relevant claim:** `Gemini-Startresearch.pdf` §5 states "the
distribution of matches is heavily skewed [and] many Source 1 entities are singletons."
The measured data shows the **opposite skew**: only 5.6% of S1 entities are singletons;
the overwhelming majority (89%) have 2+ true matches, averaging 3.46. This does not
invalidate the metric's emphasis on singleton precision (a false positive on *any*
entity, singleton or not, still zeroes that entity's F0.5 — see §2.6), but it does mean
the dominant validation/error-analysis workload is **multi-match recall and precision
trade-off**, not singleton-rejection calibration as the report's framing suggests. Both
matter; the report over-weighted one at the expense of the other based on an unverified
assumption. Threshold optimization (Phase 10) must be evaluated on the full match-count
distribution, not singleton-only slices.

### 2.6 Why F0.5 macro-average still punishes any false positive heavily

Even though most S1 entities aren't singletons, F0.5 is calculated *per entity* — one
false-positive match added to a 3-true-match entity still measurably drops that entity's
own precision term (e.g. 3 correct + 1 wrong → P=0.75, R=1.0 → F0.5≈0.789 vs 1.0 clean),
and the effect compounds when the S1 entity has few true matches. Precision-first
threshold calibration therefore remains correct policy independent of the singleton-rate
correction above.

---

## PHASE 3 — Match-Pattern EDA (lexical overlap of TRUE matches, not just row stats)

Script: `code/business_entity_resolution/src/data/match_pattern_eda.py`. Sampled
150,000 positive edges from `train_ground_truth.tsv`, joined each to its S1 record and
its S2/S3 target record, and measured lexical overlap directly on the pair — this is
the evidence base for every blocking decision in Phase 6. Raw output:
`reports/match_pattern_report.json`.

| Metric | Value |
|---|---|
| `country_match_pct` | **100.0%** |
| `exact_normalized_name_match_pct` | 36.8% |
| `mean_name_token_jaccard` | 0.641 |
| `name_token_jaccard_zero_pct` | 14.6% |
| `mean_name_char3gram_jaccard` | 0.685 |
| `name_char3gram_jaccard_zero_pct` | 8.8% |
| `both_name_signals_zero_overlap_pct` | 8.6% |
| `mean_addr_token_jaccard` | 0.595 |
| `mean_addr_char3gram_jaccard` | 0.608 |
| `name_first_token_match_pct` | 74.8% |
| `name_prefix4_match_pct` | 78.5% |
| `shared_address_digit_token_pct` | 79.6% |

**country_match_pct = 100.0%** is the single most load-bearing number in this project:
every sampled true match had identical `country` on both sides. Partitioning
blocking by country is therefore a zero-recall-cost, massive search-space reduction —
adopted immediately (Decision 3-A, folded into Phase 6 design).

**8.6%** of true matches share *zero* name-token overlap AND *zero* name-char-3gram
overlap — this is the hard ceiling on what any purely name-based lexical channel can
ever retrieve; it is exactly the transliteration / totally-reworded-name population.
Channel C (address digit-token backstop) exists specifically to claw back some of this
residual using the *address* field instead.

---

## PHASE 4 — Validation Strategy

Script: `code/business_entity_resolution/src/evaluation/make_split.py`.

**Decision 4-A: entity-aware, stratified split, not random pair-level splitting.**
Ground truth maps one S1 entity to a mean of 3.46 S2/S3 matches (Phase 2). Random
pair-level splitting would let some of one S1 entity's true matches fall into a
"training" set and others into "validation," leaking that entity's name/address
footprint across the split boundary and inflating validation scores — this is the
GroupKFold-by-`source1_entity_id` principle, verified here as genuinely necessary
(not accepted on the research report's authority) given the measured 89% multi-match
rate.

**Stratification:** by `(country, match-count bucket)` — buckets `{0, 1, 2-3, 4-6, 7+}`
— so the validation sample's singleton rate (5.6%) and multi-match distribution match
the true population (Phase 2.5) rather than being skewed by chance.

**Sizes chosen** (not swept; a design choice, documented in `SplitConfig`):
- `val_entity_ids.txt`: 40,000 S1 train entities, held out entirely.
- `train_pool_entity_ids.txt`: 250,000 S1 train entities (disjoint from validation),
  the pool the pair-classifier's own training set (Phase 8) will be built from.

**Why not use the full 2.2M train entities for every experiment:** full-corpus
blocking (Phase 6) costs ~4-10 minutes of index build *per country* even after
heavy optimization — re-running that for every candidate-generation or
feature-engineering experiment is not feasible inside the challenge window on this
hardware (Decision 0-A). 290k entities (val + train-pool) is large enough for a
~20-30 feature LightGBM model to generalize while keeping iteration tractable. The
*final* inference run against the full required test set (Phase 14) is a one-time job,
run once, not repeated per experiment.

---

## PHASE 5 — Baseline

Exact-normalized-name matching alone (Channel A in isolation) recovers 36.8% of true
matches (Phase 3 measurement) at effectively zero compute cost — this is the floor
every subsequent blocking channel must clear. It is retained as Channel A of the
production blocker (Phase 6) rather than discarded, since it is the cheapest and one
of the highest-precision signals available (an exact post-normalization name match is
rarely a coincidence within the same country).

---

## PHASE 6 — Candidate Generation (Blocking): design, failures, and final numbers

### 6.1 Architecture

Three channels, unioned per S1 query, all partitioned by `country` first
(zero-recall-cost per Phase 3):

- **Channel A — exact normalized-name hash join.** O(1) average lookup.
- **Channel B — character n-gram TF-IDF retrieval**, via an inverted index (posting
  list per n-gram), probing only each query's *rarest* n-grams — not a brute
  similarity computation against the whole partition. This is the primary recall
  driver.
- **Channel C — address digit-token backstop** (street numbers / PIN fragments),
  specifically for the 8.6% "no name overlap at all" population identified in Phase 3.

Implementation: `code/business_entity_resolution/src/blocking/candidate_generation.py`.

### 6.2 Failure log — this phase had four serious, evidence-driven redesigns

**Failure 1 — brute `fit_transform` over the full partition did not scale.**
Attempt: fit a `TfidfVectorizer` directly on all ~6.2M US / ~4.1M India records.
Result: did not complete in >10 minutes on a single country; killed. Root cause:
vocabulary-building + document-frequency counting over millions of documents is far
more expensive than transforming with an already-fit vocabulary. **Fix:** fit
vocabulary/IDF on a random 200,000-document sample, then only `.transform()` the full
partition. Benchmarked: ~8s fit (200k docs) + ~42s transform per 1M docs. **Kept.**

**Failure 2 — a single large `transform()` call caused unpredictable multi-minute
stalls on this machine**, even at a scale (2M docs) that had completed cleanly in an
earlier run with identical code — CPU utilization during the stall was ~6-9% of
capacity (near-idle), memory stayed healthy throughout (never below several GB free),
which rules out both an algorithmic blowup and an OOM condition; it is consistent with
external interference (AV/indexing/thermal throttling) outside the process's control.
**Fix:** chunk every `transform()` call into 200k-row pieces with progress logging, so
(a) a stall is visible immediately instead of after many silent minutes, and (b) a
kill loses at most one chunk's work, not the whole partition. **Kept** — this is now
standard practice for every large call in the pipeline, including the query-side
matmul that followed.

**Failure 3 — the "sparse" query x index similarity product was actually near-dense.**
The original per-query-chunk implementation computed `chunk_vecs @ index.name_vecs.T`
as one sparse-sparse matmul per query chunk. Measured: 500 queries against a 2M-doc
index produced **851 million nonzeros — 85% density** — and took 43-127s *per
500-row chunk*, worsening as more chunks ran. Root cause: character bigrams (`ngram_range`
started at 2) drawn from a small alphabet are common enough that almost every document
shares at least one with almost every query at multi-million-document scale; TF-IDF
weighting down-weights a common gram's *value* but does not remove its *nonzero
entry*, so it does not fix density by itself. Extrapolated to the real ~1.7M-query test
set against ~5-6M-doc partitions, this was **tens of hours** — not viable.
**Fix, in two parts:**
1. Dropped bigrams (`ngram_range` (2,4) -> (3,5)) and added `max_df=0.03` (exclude
   grams in >3% of a partition's documents from the vocabulary entirely). Reduced
   density from 85% to ~11% on a 200k-doc benchmark, then confirmed on the full
   corpus.
2. **Replaced brute matmul with true inverted-index retrieval**: for each query, look
   up only its rarest n-grams' posting lists (via a CSC-derived posting-list
   structure), union those small candidate pools, and score only that pool exactly —
   never touch the whole partition. This is standard practice in real search-engine /
   entity-resolution blocking (the mistake was implementing "sparse" matrix
   multiplication and assuming sparsity, without verifying it empirically first).
   **Kept — this is the core of the current Channel B implementation.**

**Failure 4 — `max_df` (a *fraction* of corpus size) does not bound absolute
per-query work, and neither did the first version of the digit-token bucket cap.**
After Failure 3's fix, a controlled scaling test (fixed ~200 queries, corpus size
5k -> 50k) showed per-query time growing **~8.5x for a 10x corpus increase** — not
flat, which an inverted index should give. Root cause: `max_df=0.03` is a *relative*
threshold, so even a "rare" gram's absolute posting-list length still grows linearly
with N. Separately, the original digit-token bucket cap was `max(200, n // 200)` —
also a fraction of N, reaching 30,934 documents at 6.19M docs, with **every** entry in
a bucket under that threshold added to the candidate pool unranked (no top-k limiting,
unlike Channel B). This was the dominant contributor to `avg_candidates_before_cap`
measuring ~2,500 on the full corpus. **Fix:** both caps changed to *absolute* document
counts, independent of corpus size — `max_posting_list_len=3000` for Channel B,
`max_digit_bucket=300` for Channel C. **Kept.** Effect: `avg_candidates_before_cap`
dropped from ~2,500 to ~77 (a ~30x smaller candidate set) with **no measurable change
in edge recall** (0.6454 -> 0.6435) — meaning the flood was pure noise, not signal;
this materially helps the challenge's explicit "smaller candidate set" scoring
criterion (per the organizers' email update) at zero recall cost.

### 6.3 Full-corpus validation results (measured, not projected)

Probe: `code/business_entity_resolution/src/blocking/evaluate_blocking.py`, run
against the **full, untruncated** train S2+S3 corpus (6,186,873 US + 4,133,346 India =
10,320,219 records), querying the **40,000-entity validation split** (3,000-entity
probes used for iteration speed; full 40k run is the Phase 8 baseline going forward).

| Config | Edge recall | Entity-full-recall | Avg candidates (final) | Avg candidates (pre-cap) | Channel A / B / C hit-rate |
|---|---|---|---|---|---|
| `max_digit_bucket=n//200` (Failure 4, before fix) | 0.596 | 34.6% | 26.9 | 2,498 | 89.6% / 93.6% / 71.5% |
| `max_digit_bucket=300` (fixed) | 0.643 | 38.7% | 36.9 | 77.0 | 89.6% / 97.1% / 17.6% |
| + `name_probe_ngrams` 25 -> 60 (no change) | 0.643 | 38.7% | 36.9 | 77.0 | identical |

**Reading this honestly:** widening gram-probe breadth (25 -> 60 rarest grams per
query) produced **zero measurable change** — ruling out "not probing enough grams" as
the cause of the remaining gap. The digit-bucket fix removed 97% of the candidate-pool
noise at effectively no recall cost, which is a real, banked win (smaller
`candidate_pairs.tsv`, faster scoring, lower risk of the final classifier being
confused by junk candidates) — but it does not close the recall gap either, because
that noise was never occupying slots true matches needed (final `avg_candidates` ≈37
vs cap of 60 means the cap itself is not the binding constraint in most queries).

**Current recall ceiling: ~64% edge recall / ~39% entity-full-recall on the full
corpus.** Phase 3's "8.6% zero-name-overlap" number is a *floor* on what lexical
methods cannot reach — the actual gap (currently ~36% of edges missed) is
substantially larger than that floor, meaning a real chunk of retrievable-in-principle
matches (nonzero char n-gram overlap) are still not surviving into the final candidate
set. Root cause not further isolated in this phase — a dedicated miss-diagnostic script
(`diagnose_misses.py`) was written but its two full-corpus attempts both hit the same
external-interference-pattern stalls described in Failure 2/3 (this time specifically
after the India-partition digit-index-build step), and were not completed. Given the
time already invested in blocking-only tuning across four major redesigns, and that
`name_probe_ngrams` widening — the most likely remaining lever — already showed zero
effect, this is left as a **known, documented limitation** rather than chased further
at the expense of the matching-model stage (Phase 8), which the overall F0.5 score
depends on at least as much as blocking recall does.

**Status:** ACTIVE — this is the candidate generator used for Phase 8 onward. Revisit
only if Phase 8/9 error analysis on the matching model itself surfaces a lexical
pattern (e.g. a specific transliteration cluster) worth a targeted fix, rather than
more blind parameter sweeps.

### 6.4 Runtime / resource profile (measured, full corpus, one country)

| Step | US (6.19M docs) | India (4.13M docs) |
|---|---|---|
| Normalize names+addresses | 66.6s | 76.1s |
| Build exact-name index | 7.1s | 4.6s |
| Fit TF-IDF vocab (200k sample) | 7.7s | 6.2s |
| Transform full partition | 227.1s | 122.0s |
| Build inverted index (posting lists) | 14.0s | 3.8-10.0s |
| Build digit-token index | 22.8s | 6.8-13.5s |
| **Total index build** | **~345s** | **~230s** |
| Query (per 1,000 S1 entities, post-build) | ~3-4s | ~3-4s |

Index build is a **one-time cost per country per run**, not per query — it amortizes
over however many S1 entities are queried against it. Peak measured RAM for one
country's index at full scale stayed within single-digit GB (never triggered the
project's own <1.5GB safety kill during any successful run), confirming the
one-partition-at-a-time design (`iter_country_candidates`, never holding two
countries' indices simultaneously) is sufficient — an earlier version that built all
countries' indices before querying any of them was measured to drop free system RAM
from ~11GB to ~1GB with just 2 of 3 countries resident, and was replaced for that
reason (see `candidate_generation.py` docstring history).

---

## PHASE 7 — Feature Engineering & Training-Data Construction

### 7.1 Pairwise features

`code/business_entity_resolution/src/features/pair_features.py` computes ~27 features
per (S1, candidate) pair, grouped by the same evidence used to design blocking
(Phase 3): name features (exact/normalized match, token/char-n-gram Jaccard, prefix
match, length features), address features (exact/normalized match, token/char-n-gram
Jaccard, digit-token Jaccard/overlap, empty-field indicators), and cross/quality
features (country match, raw retrieval score, which blocking channel(s) fired,
name lengths). Retrieval score and channel provenance are threaded through from
`generate_candidates_for_partition` (via a `return_details=True` mode) rather than
recomputed, since blocking already computed them.

### 7.2 Failure log — three more incidents, all in `build_training_data.py`

**Failure 5 — accumulating the whole labeled dataset in memory before writing.** The
first version of the training-data builder collected every row (~9-12M rows expected
at the original 250k-entity training-pool size) into one Python list before calling
`write_parquet` once at the end. Measured: grew to **9.27GB resident**, driving free
system RAM to **1.58GB** and forcing the harness to kill the monitoring shells for
safety mid-run. **Fix:** `PartWriter` flushes every 150,000 rows to its own parquet
part-file (`part_NNNN.parquet`), never holding more than one flush batch in memory.
Also reduced `n_train_pool_entities` from 250,000 to 40,000 (matching the validation
set) after estimating the original size would take ~4 hours per full-corpus run given
measured per-query cost — not worth it for a ~30-feature LightGBM model.

**Failure 6 (misdiagnosed, then corrected) — "feature computation is the bottleneck."**
Initial per-query cost estimates (~9-15ms/query, extrapolated from Phase 6 blocking
probes that included feature-adjacent overhead) suggested Python-level pairwise
feature computation was the dominant cost, so it was parallelized first via
`ProcessPoolExecutor` (worker function `compute_pair_features_batch` in
`pair_features.py`, dispatched on small picklable tuples — never the blocking index,
which is too large to copy to worker processes). Direct instrumentation
(`[features] batch of N pairs ...: Xs (Yms/pair)`) then measured actual feature cost
at **~0.05-0.12ms/pair** — genuinely cheap. The real per-query cost is candidate
*retrieval* (~5-7ms/query), which this parallelization does not touch. **Kept anyway**
(harmless, mildly useful, and reusable for the eventual test-set inference run) but
documented honestly as a smaller win than first estimated — do not re-quote the
original "5-7x speedup" expectation from this change alone.

**Failure 7 — a reproducible HANG building the largest (~6.19M-doc) US partition, not
mere slowness.** Building the training dataset repeatedly failed at different points
(inverted-index build, then digit-index build) while processing the full US train
corpus, across many separate attempts:
- Ruled out memory: available system RAM stayed healthy (8-12GB free) at every
  failure.
- Ruled out the newly-added `ProcessPoolExecutor`: failed identically in a version
  where the pool was not yet created until *after* the failing index-build code had
  already run.
- Ruled out "just needs more time": a 15-minute stall timeout on the exact same
  operation was insufficient — CPU utilization during stalls measured at ~6-13%,
  consistent with a genuine hang/wait state, not slow-but-progressing computation.
- The ~4.13M-doc India partition (~120M nonzeros in its TF-IDF matrix), by contrast,
  succeeded reliably across many separate full-corpus runs with byte-identical code.

This pattern — reliable success at ~120M nonzeros, reproducible hang at ~239M
nonzeros, on the exact same operations — points to a **size threshold**, not random
external interference as first hypothesized. **Fix:** `generate_candidates_sharded()`
in `candidate_generation.py` splits any country partition above
`cfg.max_shard_docs` (3,500,000 records) into multiple sub-shards, each built and
queried as an independent `CountryPartitionIndex`, with each S1 query's candidates
merged across shards by score afterward (re-capped to `max_candidates_per_entity`,
identical semantics to the single-index case — no approximation or recall cost from
sharding). **Result:** the full 6,186,873-record US partition (split into 2 shards of
~3.1M each) completed in **922.2s (~15.4 min)** with stable memory throughout — no
further hangs. This is now the standing design for any partition at any scale,
including the larger test-set corpus.

Also added, as defense-in-depth (kept even though Failure 7's actual fix was
sharding, not this): `build_or_load_index()` — pickles a finished
`CountryPartitionIndex` to disk keyed by country+size, so a later pipeline stage
failing never forces re-building an already-successfully-built index from scratch.

**Lesson for the rest of the project:** "it succeeded before with identical code" is
evidence of a size/scale threshold to search for, not evidence that a failure is
transient noise — chasing the latter cost significant time here before the
India-vs-US nonzero-count comparison made the real cause obvious.

### 7.3 Final training-data build (measured)

Command: `build_training_data.py --out-dir artifacts/training_data/pairs` (India
processed first, then US separately after Failure 7's fix, appended to the same
output directory via `--countries US` and `PartWriter(clear=False)` resume support
added for exactly this situation).

| Country | Rows | Positive labels | Candidate-level positive recall | Wall time |
|---|---|---|---|---|
| India (4,133,346-doc corpus, single shard) | 1,050,000 | 57,833 | not separately logged (India ground-truth-edge recall ~58% per an earlier interrupted attempt) | ~509s (~8.5 min) index+query, some final rows lost to an unflushed buffer when a later stage crashed — acceptable, this is training data |
| US (6,186,873-doc corpus, 2 shards) | 2,636,831 | 117,800 | 70.9% | 922.2s (~15.4 min) |
| **Total** | **3,686,831** | **175,633 (4.76%)** | — | — |

This is the labeled dataset Phase 8 (matching model) trains and validates on, split
by the existing `split` column (`train_pool` vs `val`, from Phase 4's entity-level
split — no leakage between them).

---

## PHASE 8 — Matching Model

`code/business_entity_resolution/src/models/train_matcher.py`. LightGBM binary
classifier (not a transformer — see Decision 0-A) trained on the Phase 7 labeled
pairs: 1,843,344 train_pool pairs / 1,843,487 val pairs, 27 features, 400 boosting
rounds (no early stop triggered — validation AUC still inching up at round 400: 0.9985
-> 0.9990 across rounds 50-400), `scale_pos_weight=19.95` to correct for the ~4.8%
positive rate.

**Decision 8-A: LightGBM over a transformer/cross-encoder.** Validation pair-level
AUC = **0.99895**. Given Decision 0-A already ruled out a transformer pipeline on
compute grounds, this was the one experiment that could have overturned that decision
if classical features had proven inadequate — they did not. Not tested further; a
transformer would need to clear a very high bar (already >0.998 AUC) to justify its
cost, and Phase 6 showed the binding constraint on the final score is blocking recall
(~64%), not matching precision, so a marginal AUC improvement here would not move the
end metric much.

**Feature importance (top, by LightGBM gain):** `addr_token_jaccard` dominates
(26.3M gain, ~30x the next feature), then `addr_len_ratio`, `addr_char2_4gram_jaccard`,
`name_char2_4gram_jaccard`, `addr_digit_token_jaccard`. **Address similarity, not name
similarity, is the single strongest signal** — worth noting since Phase 3 EDA and the
blocking design (Phase 6) were built primarily around name-based retrieval (Channels A
and B), with address treated as a secondary backstop (Channel C). The matching model
recovering more signal from address fields than blocking's channel design exploited is
a legitimate finding, not a contradiction — retrieval and classification have different
jobs (recall ceiling vs. precise discrimination within an already-retrieved pool).

## PHASE 9 — Hard Negative Mining

Not implemented as a separate mining step. The blocking pipeline's negatives are
already hard negatives by construction: every negative training pair is a real
candidate that Channel A (exact-name match), Channel B (name n-gram similarity), or
Channel C (shared address digit token) considered plausible enough to retrieve — not
a random pair. Validation AUC of 0.999 on exactly this negative population indicates
the classifier already separates these hard negatives well; a dedicated adversarial
mining pass was not pursued further given the recall ceiling (Phase 6), not matching
precision, is the binding constraint on the final score.

## PHASE 10 — Threshold Optimization

Swept in two passes: a coarse sweep (0.30–0.98, step 0.02) during training, then a
fine sweep (0.90–0.999) once the coarse sweep showed the optimum sitting at the high
end of the range (expected — F0.5 weights precision 2x over recall, so the optimum
threshold should run well above the naive 0.5 default; the research report's a priori
guess of "somewhere around 0.85-0.99" was directionally correct, confirmed
empirically rather than assumed).

| Threshold | Entity-level macro F0.5 |
|---|---|
| 0.50 | 0.6305 |
| 0.80 | 0.6701 |
| 0.90 | 0.6920 |
| 0.94 | 0.7051 |
| **0.955** | **0.7074 (best)** |
| 0.96 | 0.7071 |
| 0.98 | 0.7005 |
| 0.999 | 0.5873 (over-conservative — starts rejecting true matches too) |

**Selected threshold: 0.955.** On the 40,000-entity validation split: **entity-level
macro F0.5 = 0.7074**, singleton accuracy 88.9% (2,234 singletons in this validation
sample; 248 false positives on them), matching the metric's own emphasis — this number
already reflects the compounded effect of blocking's ~64% edge recall ceiling
(Phase 6) and the classifier's precision at this threshold, not classifier
performance in isolation. A perfect classifier could not exceed the blocking recall
ceiling on this same candidate set.

---

## PHASE 13-14 — Test Inference & Submission Generation

`code/business_entity_resolution/src/inference/generate_submission.py` runs blocking
(sharded per country, Phase 6/7) + feature extraction + LightGBM scoring (Phase 8) +
threshold (Phase 10) against the required test set, streaming both output TSVs
incrementally.

### Failure log

**Failure 8 — memory not reclaimed across chunks within one long-lived process.**
The first version of this script (chunked S1 queries, per Phase 7's lesson) still
grew from ~11.6GB free system RAM to ~3.6GB after processing only ~1.14 of 7 planned
100k-query chunks for the full test US partition — on a clear upward trend that would
have exhausted memory well before completing that one country. Diagnosis: `del
obj; gc.collect()` releases Python-level references, but does **not** guarantee the
underlying memory allocator (CPython/NumPy) returns freed arenas to the OS — repeated
loading of a ~1-2GB cached shard index inside one process accumulates resident memory
across many chunk iterations even though nothing is "leaked" in the reference-counting
sense. Confirmed by contrast: individual `ProcessPoolExecutor` feature-computation
workers stayed tiny (~160MB) throughout, because short-lived worker processes are
reliably reclaimed *by the OS* on exit — the leak was specific to work done directly in
the long-lived main process. **Fix:** `CandgenPool` — candidate generation
(index-load + retrieval) now runs via `multiprocessing.Pool(maxtasksperchild=1)`,
which tears down and respawns the worker process after every single task. A
terminated process's memory is unconditionally reclaimed by the OS regardless of what
any allocator inside it was holding. Verified: forcing tiny 500-query chunks (to
stress-test recycling frequency) held free system RAM flat at ~7.1-7.2GB across many
chunks within a country (previously climbed monotonically), recovering further at
each country boundary.

**Failure 8b (Incident 2) — the same issue in the pre-build phase.** After fixing the
per-chunk loop, the very next full run still dropped free RAM from ~11.4GB to ~6.7GB
building only 2 shards for one country — because shard *construction* (the one-time
pre-build pass before any query chunking starts) still ran sequentially in the main
process, unfixed. **Fix (first attempt):** `CandgenPool.build()` — shard construction
also routed through `multiprocessing.Pool(maxtasksperchild=1)`.

**Failure 8c (Incident 3) — `multiprocessing.Pool` worker recycling itself leaked OS
handles on this machine.** With both Incidents 1 and 2 "fixed" via
`multiprocessing.Pool(maxtasksperchild=1)`, the next full run appeared to hang after
only 2 pool tasks (India's 2 shard builds): no further log output for 30+ minutes,
system free RAM sitting at a stable-but-reduced ~6GB (not climbing further — ruling
out Incidents 1/2 recurring), but `Get-Process` showed the main process had
accumulated **1,534,504 OS handles** (a healthy process here runs a few hundred) and
only 106s of CPU time over that 30+ minute span — low CPU + massive handle count is
consistent with the process being stuck waiting on some OS-level
resource/synchronization primitive, not doing useful work. This is a plausible
Windows-specific interaction between repeated `Pool` worker replacement
(`maxtasksperchild=1`) and pipe/handle cleanup, distinct from both prior memory
incidents. **Fix:** replaced `multiprocessing.Pool` entirely with plain
`subprocess.run([sys.executable, "index_worker.py", in.pkl, out.pkl])` calls — a
standalone script (`src/blocking/index_worker.py`) that loads a pickled task
description, does the build-or-candgen work, and writes a pickled result, communicating
via files rather than IPC pipes. A bare OS subprocess has no pool/pipe machinery to
leak across repeated calls; the OS unconditionally reclaims 100% of its resources —
memory *and* handles — the instant it exits. Verified (3 forced shards on a 600k-doc
test slice, building and querying each): OS handle count for all python processes
combined stayed at 548-558 throughout (vs. 1.5M+ before), free RAM stayed at
9.5-9.8GB and fully recovered to 11.1GB on completion.

**This is now the standing pattern for any long-running, allocation-heavy repeated
work in this pipeline: never trust `del`+`gc.collect()`, a `ProcessPoolExecutor`, or
even `multiprocessing.Pool` recycling to fully reclaim resources across many
iterations in one process on this machine — route the work through a plain
`subprocess.run()` call per unit of work instead.** `CandgenPool` is the class name
used for this pattern (index build + candidate generation); the underlying mechanism
changed twice (in-process -> `multiprocessing.Pool` -> `subprocess.run`) before
landing on the version that is actually reliable.

**Failure 8d — the feature-computation `ProcessPoolExecutor` was the one piece not yet
fixed.** With `CandgenPool` fixed, a full run completed India and France entirely
(1,537.4s / ~25.6 min combined) with stable memory, then began climbing again partway
through US: free RAM fell toward ~3.5GB and one process showed **1469s of accumulated
CPU time** — far more than any single subprocess task should need, and consistent
with the long-lived main process itself (or its equally long-lived feature-scoring
pool, created once per country and reused across all ~7 chunks) accumulating
allocator-retained memory the same way Incidents 1-3 did. **Fix:** the
`ProcessPoolExecutor` used for parallel pairwise-feature computation is now created
fresh *per query chunk*, not once per country — `with ProcessPoolExecutor(...)`
now sits inside the chunk loop, wrapping only `_score_and_write_chunk` for that one
chunk. Costs one extra pool spawn per chunk (~1-2s against a ~350s+ chunk), same
trade-off already accepted for `CandgenPool`.

**Consequence — partial output must be discarded, not resumed from, after any kill.**
When this was caught, `output/matching_results.tsv` and `output/candidate_pairs.tsv`
had **different row counts** (354,924 vs 354,995) — the two `TsvWriter`s' internal
buffers were not flushed in lockstep when the process was killed mid-run. The
`--append`/resume mechanism added earlier (Phase 13) is only safe when a country's
writers reach their own explicit `.close()` at the end of that country's processing;
killing mid-country leaves both files in an unknown, out-of-sync state that must be
deleted and rebuilt from scratch, never appended to.

### Runtime profile (test set, full scale, in progress / most recent measurement)

Test set: 1,732,544 S1 entities across 3 countries (US 663,106, India 809,986, France
259,452) against ~9.97M S2/S3 records (US 3,817,031 in 2 shards; India 4,717,565 in 2
shards; France 1,434,993 in 1 shard). Measured candidate-generation rate on the
production 100k-query chunk size: ~3.5ms/S1-query end-to-end (candidate retrieval +
feature extraction + LightGBM scoring), consistent with Phase 7's per-query
measurements on the train corpus — confirming the sharding/inverted-index design's
per-query cost stays flat regardless of which corpus (train or test) or how many total
queries are run.

---

## PHASE 15 — Fast Inference Rewrite (5-6h -> 15 min, same model/threshold/features)

**Problem.** The Phase 13-14 pipeline, run on the full test set on this laptop
(i5-12500H, 16 logical CPUs, 15.7GB RAM), measured ~12-15 min per 100k S1 queries —
about 5-6 hours for all 1,732,544 queries. Target set: 10-20 min end-to-end.

**New code** (all additive; `src/blocking`, `src/features`, `src/models` and
`generate_submission.py` untouched): `src/inference/fast_infer.py` (orchestration +
index build), `src/inference/fastcore.py` (Channel A/B/C candidate generation),
`src/inference/fastfeat.py` (pair features + LightGBM scoring). Index cache:
`artifacts/fast_cache/<country>/` (~3 min to build all three countries if missing).

Run: `python src/inference/fast_infer.py --source-dir ../../dataset/test --out-dir ../../output`

### What changed, in the order it was found to matter

1. **Index as memory-mapped flat arrays, shared by all workers.** The pickled
   `CountryPartitionIndex` (~2.7GB per process) was replaced by `.npy` files opened with
   `mmap`: all 14 worker processes share one physical copy through the OS page cache.
   Same TF-IDF vocabulary/IDF fit rule, same shard boundaries, same posting-list caps.
2. **Channel B retrieval in numba** (`candgen_kernel_c16`). Same rarest-gram probing,
   same pool cap, exact cosine over the pool, top-k by `argpartition`. Document rows
   stored as uint16 column deltas + float32 values in the original CSR order, so each
   dot product sums the same terms in the same order (verified bit-identical sims).
3. **Pair features in numba** (`features_kernel`) reading mmapped UTF-8 blobs; set
   Jaccards reproduced with 64-bit hashes. Verified: 0 mismatches vs
   `compute_pair_features` on 20,000 pairs, identical 3,000-query outputs.
4. **LightGBM scoring in numba** (`gbm_predict_fast`): the text model is flattened into
   arrays (only numeric `<=` splits, no missing/categorical — checked at load, raises
   otherwise); 4 rows walked per tree in lockstep. Max abs probability diff vs
   `Booster.predict` = 0.0 on 200k rows; ~1.6-3.7x faster.
5. **Failure — OpenBLAS thread buffers.** Workers held ~1.2-1.6GB *private* memory each
   although the index was mmapped: SciPy's bundled OpenBLAS commits buffers for every
   hardware thread when loaded (~580MB/process). 14 workers exceeded physical RAM, the
   run paged at ~57% CPU. **Fix:** `OPENBLAS_NUM_THREADS=1` (+OMP/MKL) set before
   numpy import -> ~216MB per worker.
6. **Failure — main process held all 10M S2/S3 rows (~3.3GB)** only to count them.
   **Fix:** S2/S3 read lazily (`pl.scan_csv`); rows are collected only for a country
   whose index is not cached.
7. **Failure — bitmap membership test was slower.** A 37KB query bitmap (to skip
   non-query terms) added a data-dependent branch per term; mispredictions cost more
   than the saved loads. Removed; the plain `qdense[col] * value` (exactly what the
   original computes) is used.
8. **Fallback queries dominate Channel B cost.** Queries with no probeable gram fall
   back to the single rarest gram and score its whole posting list (often 5-9k docs):
   20-40% of queries, 32-51% of scan work (measured on 5,000 queries/country).
   Inherent to the Phase 6 design, kept unchanged.
9. **Channel B once per distinct normalized name.** Only 1,106,592 of 1,732,544 test
   names are distinct (India 45% repeats). Queries are grouped by normalized name into
   tasks and Channel B runs once per distinct name — exact, since identical names give
   identical query vectors. Output rows follow this grouped order (validator does not
   care about row order).
10. **Page-cache pre-read.** Each country's index files are read sequentially once
    before its tasks start, instead of workers faulting pages in at random.

### Result

Full test set: **894s pipeline / 900s wall-clock (15.0 min)**, 88,402,856 pairs scored.
Official validator: **PASS** (1,732,544 rows in both files; 1,438,849 non-empty
matching rows). Throughput scaling saturates at ~8 workers (memory-bound kernels).
Machine clock also varied ~2x during the session (CPU performance counter 161% vs ~77%),
so wall-clock on this laptop can vary.

### Known difference vs the Phase 13-14 output

Candidates differ only through **tie-breaking among equal-score candidates**: S2/S3
contain many exact duplicates (identical sims), and the original picked among ties in
Python-set iteration order, the rewrite in a different deterministic order. On a
3,000-query France sample: 80% candidate overlap, 97% match overlap with the original;
per-query top-k score multisets identical. Not yet measured on labeled data.

---

## PHASE 16 — v2: Raising the Score (in progress)

**Goal set by the team:** entity-level macro F0.5 >= 0.985 (top-50 requirement).

### Starting point, measured on the 40,000-entity validation split

| Measure | Value |
|---|---|
| Pair-level classification error @0.955 | 0.0073 (FP 3,296 / FN 10,076 of 1.84M pairs) |
| Entity-level macro F0.5 (current model) | 0.7074 |
| Macro F0.5 with a *perfect* classifier on current candidates | **0.7711** |
| True match edges retrieved by blocking | 87,629 / 138,366 = **63.3%** |

The classifier is not the bottleneck: blocking loses 37% of true matches before
classification, capping the score at 0.771. No cross-validation had been run (single
held-out split; threshold chosen on the same split -> 0.7074 slightly optimistic).

### What the data actually looks like (3,000 val entities, 10,501 true pairs)

The data is synthetic: each business appears in S2/S3 as ~3.5 perturbed copies. Observed
perturbations: typos ("Platidnemum", "FISNNCE"), accents ("Plátinum"), case, word-order
swaps ("Inc. Hunger ..."), bracketed prefixes ("[INC] DOLLINS SPRUCE"), appended phone
numbers ("- 6808010218"), names transliterated to Devanagari/Bengali
("সাউদার্ন কনসাল্টিং প্রাইভেট লিমিটেড" = Southern Consulting Private Limited, ~5% of
names), occasional junk names with the true address ("Veodovaflux"); addresses with
reordered components, leading zeros ("001928"), abbreviations, state names vs codes
(IL/Illinois), missing addresses and literal "null".

Lexical overlap of true pairs:

| Condition | Share of true pairs |
|---|---|
| name char-3gram Jaccard < 0.1 (Phase 1 normalization) | 10.0% |
| address token Jaccard < 0.2 | 5.9% |
| both weak | 0.4% |
| both weak and no shared address digit | 0.1% |

So near-complete recall is possible in principle; the Phase 6 blocking (name-only
retrieval, per-shard top-25, cap 60, no address retrieval) is what loses matches —
chains/duplicate names crowd true matches out of the top-k, and transliterated names
never match on characters.

### Step 1 — v2 normalization (`src/v2/normalize.py`)

* `name_key`: `unidecode` transliteration + NFKC, lowercase, alnum only, phone numbers
  (6+ digits) removed, repeated letters collapsed, legal-form tokens removed — English
  plus the transliterated forms found as the most frequent tokens of non-Latin names
  ("praivet", "limitet", "pra", "li", "elelpi", ...).
* `name_skel`: consonant skeleton of `name_key` (ph->f, c/q->k, x->ks, j->g, z->s, w->v,
  vowels and h dropped after the first letter): "injiniyring" and "engineering" ->
  "ngnrng"; "knsaltin" ~ "knsltng".
* `addr_key`: transliteration, abbreviations expanded, US state names -> codes, leading
  zeros stripped, "null" dropped: "001928 REDBUD DR, HAMILTON, OH" and
  "1928 Redbud Drive, Hamilton, Ohio" -> "1928 redbud drive hamilton oh".

Effect on the same 10,501 true pairs: name char-3gram Jaccard < 0.1 drops **10.0% ->
5.3%**; median address word Jaccard 0.80; pairs weak on name, skeleton *and* address:
**0.03%**.

### Step 2 — v2 blocking (`src/v2/index.py`, `src/v2/candgen.py`, `src/v2/eval_blocking.py`)

One unsharded index per country (train: India 4,133,346 / US 6,186,873 S2/S3 records;
build 76s / 191s), three TF-IDF fields in the Phase 15 mmap layout:
`name` (char_wb 3-5 on `name_key`), `skel` (char_wb 2-4 on `name_skel`), `addr` (word
unigrams on `addr_key`, max_df 0.5). Channels per S1 query: N (name top-k), S (skeleton
top-k), A (address top-k), X (exact `name_key`); the union is re-scored on all three
fields with a numba row-scoring kernel.

Measured on 6,000 random validation entities (20,975 true edges), "ceiling" = macro
F0.5 of a perfect classifier restricted to the candidates:

| Configuration | cands/query | recall | ceiling F0.5 |
|---|---|---|---|
| Phase 6 blocking (40k val entities) | ≤60 | 0.633 | 0.771 |
| v2, k=(30,20,30), rank max(name,skel)+addr, top 20 | 20 | 0.933 | 0.975 |
| v2, k=(30,20,30), full union | 84 | 0.952 | 0.982 |
| v2, k=(100,50,100), full union | 230 | 0.966 | 0.987 |
| v2 + seed expansion (2 seeds), full union | 98 | 0.964 | 0.985 |
| v2 + expansion (3 seeds, min score 1.0) | 111 | 0.968 | 0.986 |
| v2 + expansion (4 seeds, k2=30/15/30) | 154 | 0.972 | 0.987 |

Findings:
* The address channel is the key addition: it alone finds 84% of true edges and 25% of
  true edges are found by no other channel.
* Ranking by `max(name, skel) + addr` beats summing all three (0.975 vs 0.937 at N=20)
  and beats "+exact bonus" (exact-name duplicates of *other* businesses crowd out true
  matches).
* **Seed expansion** (`generate(..., expand=...)`): 94% of round-1 misses belonged to an
  entity where another perturbed copy *was* found. Round 2 re-queries all three channels
  with the text of the top 2-3 round-1 candidates (combined score >= threshold); new
  candidates are also scored against the best seed (`sims[3:6]`), later used as features.
* Remaining misses (3.2%): transliterated names whose address was truncated to a door
  number + city, typo'd names with an empty address that share the name with other
  businesses, junk names ("Vantagesynaria", "#Arihantfoundation") with abbreviated
  addresses. The ceiling flattens at ~0.987 — so F0.5 >= 0.985 needs a near-perfect
  classifier on top of this blocking.

Working configuration: k=(30,20,30), expansion 3 seeds / min score 1.0 / k2=(20,10,20),
union capped to the top 80 by max(query score, seed score).

### Step 3 — v2 classifier (in progress)

Features (`src/v2/features.py`, 48): the Phase 15 numba pair-feature kernel run twice —
on (`name_key`, `addr_key`) and on (`name_skel`, `addr_key`) — plus the six retrieval
cosines (to the query and to its best seed), combined scores, channel flags and
per-query context (candidate rank, gap to the best candidate, number of strong
candidates, candidate count). Pair sets (`src/v2/build_pairs.py`): 50,000 non-val
train entities (CV + final fit) and 20,000 val entities (untouched holdout).

Model plan (`src/v2/train.py`): entity-grouped 5-fold CV; LightGBM variants (base,
class-weighted `scale_pos_weight=10`, deep, extra-trees); isotonic calibration of each
variant on its out-of-fold predictions and a calibrated-average ensemble (kept only if
CV improves by >0.0005); per-entity decision rule `p >= t and p >= alpha * max p`
tuned for macro F0.5 on OOF predictions (precision-weighted metric); final fit on all
train entities, scored once on the holdout.

Pair sets: train 3,827,406 pairs (4.34% positive, blocking recall 0.9625), val
1,531,124 pairs (recall 0.9626). Perfect-classifier ceiling: 0.9856 (train) / 0.9852
(holdout).

Results so far:

| Model | Score |
|---|---|
| Phase 8 model on Phase 6 candidates (reference) | 0.7074 holdout |
| `lgb` (base LightGBM), 5-fold entity-grouped CV | **0.9310** (t=0.55, alpha=0.7; 1,458 iters; pair error 0.0046) |
| `lgb_weighted` (`scale_pos_weight=10`), 5-fold CV | 0.9302 (t=0.92, alpha=0) — class weighting does not help once the threshold is tuned |
| quick base model (400 rounds), holdout | 0.9304 |
| + top-1 fallback rule (predict best candidate when nothing passes t) | 0.9304 (no gain) |
| **stage-2 stacking** (+ group aggregates of stage-1 OOF p1), holdout | **0.9375** |

Loss breakdown of the quick model on the 20k holdout (share of total 1-F0.5):
retrieved true matches not predicted on partially-matched entities 33%, extra false
matches next to correct ones 25%, entities with matches but no prediction 20%, false
matches on true singletons 10%, blocking misses 10%. Top features by gain: `comb`
(0.62), `comb_seed`, `rank`, `addr_digit_jac`, address length ratio / token Jaccard.
~15 features have near-zero gain (channel flags, several skeleton/exact flags) — pruning
candidates.

### Step 4 — decoy-aware "difference" features (`src/v2/diff_features.py`)

Error analysis of confident mistakes showed the generator creates **decoy businesses**:
a real business copied with ONE change — legal form (Coral Chemical LLP vs Pvt Ltd; TQE
Facility Private Limited vs "Limited"), a unit/plot number (T29-202 vs 203, J-114/5 vs
114/6, 124/5A vs 124/10A), or an added business word. True copies instead carry benign
perturbations: number truncation (4277->427, 196->19, 1281->281), filler words, typos,
transliteration, junk names ("Quolyravantage") and URL/handle names ("harshashine.com").
Similarity features alone cannot separate these, and `name_key` deliberately strips the
legal form.

Word lists learned from 600k train pairs (true pairs vs hard negatives with comb > 1.4):
31 **decoy** words that appear in 5-6% of hard negatives and 0% of true copies (north,
south, central, downtown, metro, riverside, lakeside, harbor, group, holdings, industries,
exports, public, overseas, infratech, enterprises, india, ...) and 48 **filler** words
common in true copies (com, dba, aka, fka, formerly, doing business as, services, center,
shri/sri/smt/mr/dr, partners, ...). Formatting markers ("***", brackets, all caps,
trailing phone numbers) were checked and are equally frequent in copies and negatives —
not used.

25 features: legal-form class of each side (private-limited / LLP / LLC / Inc / Corp /
Limited / Co / other), same / conflict / one missing; address digit runs (leading zeros
stripped) shared / only-one-side / *unrelated* (no truncation relation) / truncation
pairs; house (first) number equal / truncation-related / different; name tokens present
on only one side (typo-tolerant), split into decoy / filler / other, and substitution
(other-only on both sides); concatenated-name containment; single-token and URL-like
candidate names.

| Model (holdout, 20k val entities) | macro F0.5 |
|---|---|
| stage 1, 48 similarity features | 0.9304 |
| stage 1, + 25 difference features | **0.9579** |
| stage 2 (+ group + context), without difference features | 0.9391 |
| stage 2 (+ group + context), with difference features | **0.9607** |

Top gains after adding them: `num_unrel_c`, `num_unrel_q`, `num_only_c`, `decoy_only_c`,
`legal_conflict` rank right after the retrieval scores.

Remaining loss at 0.9607: retrieved true matches not predicted 35.6%, blocking misses
20.4%, entities with matches but no prediction 23.4%, extra false matches 14.7%, false
matches on singletons 5.3%. Many residual errors look irreducible from the text alone,
e.g. same-name copies with an empty address that are labelled a match for one entity
("ESSAR TRADERS PRIVATE LIMITED") and a non-match for another ("MEGA ENGINEERS PRIVATE
LIMITED").

### Step 5 — final two-stage model (`src/v2/train2.py`, models in `artifacts/v2_models/`)

Entity-grouped 5-fold CV on 50,000 train entities (3.83M pairs, 73 stage-1 features);
learning rate 0.1 (0.05 needed ~2,000 rounds/fold; 0.1 early-stopped at ~600 with the
same score as the earlier 0.05 holdout run).

| Stage | 5-fold CV macro F0.5 |
|---|---|
| stage 1 (similarity + difference features) | 0.9583 (t=0.70, alpha=0.8) |
| stage 2, LightGBM base | 0.9594 |
| stage 2, LightGBM extra-trees | 0.9591 |
| **stage 2, isotonic-calibrated average of both** | **0.9605** (t=0.60, alpha=0.7) — chosen |

**Holdout (20,000 untouched validation entities): macro F0.5 = 0.9618** (blocking ceiling
0.9852). End-to-end check through the inference script (`src/v2/infer.py`) on 2,858 of
those holdout entities: 0.9615 — confirms train/inference feature parity.

Choices that were tested and rejected: class weighting (`scale_pos_weight=10`, CV 0.9302
vs 0.9310 unweighted), top-1 fallback rule (no gain), 4,000-doc pool cap (-0.004 ceiling),
formatting-marker features (uninformative).

Calibration: isotonic regression fitted on each stage-2 variant's out-of-fold
predictions; it is what makes averaging the two variants meaningful, and it gave the
ensemble +0.001 over the best single model.

### Inference speed work (all exact — identical outputs verified)

* Retrieval cache: round-2 seed expansion reuses round-1 top-k lists for identical texts.
* LightGBM scoring through the Phase 15 numba tree kernel (bit-identical, ~3x faster).
* Difference features: per-record parts (legal form, address numbers, URL flag)
  precomputed in the index (`ensure_diff_extras`), cached token character counts —
  25 -> 9 µs/pair, 0 mismatches on 26,000 pairs.
* Sequential pre-read of each country's index files.

Stage 2 (`src/v2/stack.py`): per-group aggregates of stage-1 out-of-fold probability
(max, second max, ratio to max, rank, counts >= 0.5 / 0.9, sum), because an entity's
matches are copies of one business and should be judged jointly. In test: context
features (`src/v2/context.py`) — each candidate's name/skeleton/address similarity to
the group's top-3 candidates by p1 (a copy resembling a confident copy is likely a
match even when it looks unlike the S1 record).

### Step 6 — full test inference with the v2 model

`python -m src.v2.infer --source-dir ../../dataset/test --out-dir ../../output_v2`

* **Wall-clock 2,934s (48.9 min)** including the one-time v2 test index builds
  (India 85s, France 33s, US ~100s); cached indexes live in `artifacts/v2_cache/test/`,
  so repeat runs skip them. Throughput: India ~555 q/s, France ~900 q/s, US ~700 q/s.
* 1,732,544 S1 entities, 132,316,697 candidate pairs scored, 5,694,462 matches predicted;
  1,629,248 entities with at least one match, 103,296 empty.
* Official validator on `matching_results.tsv`: **PASS**. With `--candidate`, the
  validator held 8GB and pushed free RAM to 0.5GB (it loads all 132M candidate ids into
  Python sets) — stopped; `candidate_pairs.tsv` verified instead by a streaming check:
  correct header, every required S1 exactly once, no duplicate rows/ids, only S2/S3 ids,
  no self-matches, every match contained in its candidate row, same row order in both
  files. (Run without `--candidate`, the validator defaults to `output/candidate_pairs.tsv`
  — the Phase 15 file — hence its spurious "matches not in candidates" warning.)
* `output/` still holds the Phase 15 (v1, ~0.71 expected) submission; `output_v2/` is the
  v2 submission (expected ~0.96 from CV 0.9605 / holdout 0.9618).

---

## PHASE 17 — Rules review, candidate-set reduction, France, one-owner structure

**Rules re-read** (README, organizer emails, guidelines PDF):
- **Candidate-set size is judged:** "the approach that generates a smaller candidate set per Source 1 entity will be ranked higher". `candidate_pairs.tsv` must be exactly the set the final model scores.
- **France** is 15% of test S1 (259,452 entities) with no training data.
- Models must be MIT/Apache and ≤ 8B parameters; no external data; deadline 27 Sep 11:59 PM IST; 5 submissions/day.

**Measured on the 20k holdout** (stage-2 predictions):
- 526 false-match pairs, and **53% of them are records that truly belong to another S1 entity**. The whole train ground truth has **0 of 7.64M** S2/S3 records shared between S1 entities, so each record has one owner.
- 3,898 retrieved true pairs are not predicted; 2,594 true pairs are never retrieved.
- Candidates per S1 are 76.6; the top 15 by stage-2 probability keep 100% of retrieved true pairs.

**Rejected for time (user decision):** transformer cross-encoder, LSTM/RNN and GNN models. Literature (Ditto, DeepMatcher/Magellan comparisons, Kaggle Foursquare 2022 solutions) favours GBDT with rich features plus graph post-processing at this scale; cross-encoders help, but need GPU time we don't have.

### 17.1 Cascade to the top 15 (`infer.py`, `CASCADE = 15`)

Stage 1 scores the blocking union (≤ 80 per S1). Only each S1's 15 best by stage-1 probability go to stage 2, and exactly those are written to `candidate_pairs.tsv`.

End-to-end check on 2,858 holdout entities: **F0.5 0.9615, unchanged**. Candidates per S1: **15.0, down from 76.6**, so the test candidate file shrinks from 132M to ~26M pairs.

### 17.2 France hardening without retraining

Every new rule touches tokens that appear essentially only in French records, so the US/India keys and the trained models stay valid.
- `normalize.py`:
  - French legal forms removed from name keys (sarl, sasu, eurl, sci, snc, selarl, ei, cie);
  - French street abbreviations expanded (r→rue, bd, imp, q→quai, chem, rte, fbg, pass, ndeg);
  - department/region pairs collapsed to one token (Nord / Pas-de-Calais / Hauts-de-France → `hdf`; Gironde / Nouvelle-Aquitaine → `naq`; Loire-Atlantique / Pays de la Loire → `pdl`).
- `diff_features.py`: French legal forms folded into the existing classes, each distinct form into a different class (SARL~LLC, EURL~LLP, SAS~Corp, SASU~Inc, SCI~Co, SA/SNC/EI~other), so "same form / conflict" signals transfer.
- `infer.py`: French equivalents added to the learned decoy words (france, groupe, holding, sud, ouest).

Example: "30 Rue Saint Roch, Tourcoing, Hauts-de-France" → `30 rue saint roch tourcoing hdf`.

### 17.3 Stage 3 — competition between S1 entities (`src/v2/stage3.py`)

Features per (S1, record) pair, computed after a whole country is scored:
- this S1's stage-1/2 probabilities and within-entity rank;
- the best **other** S1's probability for the same record;
- the number of other S1 entities claiming the record at ≥ 0.5;
- the margin to the best other claimant, and an is-best flag.

This is a cheap message-passing step over the S1↔record candidate graph. It's trained on out-of-sample predictions: a full forward pass over all 2.2M train S1, using S1 entities that were never in the stage-1/2 training set. It's evaluated on the same 20k holdout against both the stage-2 baseline and a plain "drop if another S1 claims it more strongly" rule.

**Train forward pass:** 2,206,821 S1, 33.1M top-15 pairs, 3,692 s.

**Stage-3 training:** 300k out-of-sample S1 entities (4.5M pairs), LightGBM (31 leaves), entity-grouped 5-fold CV.

| Holdout (20,000 entities) | macro F0.5 |
|---|---|
| stage 2 + rule, top-15 cascade (baseline) | 0.9618 |
| plain one-owner rule, margin 0 / 0.05 / 0.1 / 0.2 | 0.9645 / 0.9638 / 0.9631 / 0.9625 |
| **stage 3 (learned competition model)** | **0.9680** (+0.0062) |

- Stage-3 5-fold CV: 0.9671, against 0.9610 for stage 2 on the same S1 entities. The rule is t = 0.55, α = 0.7.
- `c_margin` (own p2 minus the best competing S1's p2) carries 87% of the gain, which confirms the one-owner structure is the signal.
- Per country (plain rule, US holdout): 0.9708 → 0.9729.

### 17.4 France calibration (`infer.py --calibrate France`)

The first v2 leaderboard score (0.93) against the 0.962 US/India holdout implies France ≈ 0.76.

The v2 test predictions confirm over-matching in France:

| Country | Predicted matches per S1 | S1 with no prediction |
|---|---|---|
| France | 3.73 | 3.2% |
| India | 3.14 | 6.8% |
| US | 3.29 | 6.0% |
| True rate (train, both countries) | 3.46 | 5.6% |

Sampled French false merges are decoys the model didn't reject:
- word substitution plus a different house number ("Saint-Nazaire Club, 60 Rue…" → "Saint-Nazaire Sportive SAS, 78 Rue…");
- legal-form change (SAS → SNC);
- unit change (46 → 67).

The generator's match structure is identical across countries, so France's decision threshold is raised, with no labels, until its predicted matches per S1 equal the rate the same model predicts on US/India in the same run. A stricter threshold drops the weakest, decoy-like predictions first. This is prior matching (label-shift threshold calibration) applied to the unseen domain.

### 17.5 Final v3 test run

Command: `python -m src.v2.infer --source-dir ../../dataset/test --out-dir ../../output_v3 --stage3 --calibrate France`

**Run:** 3,395 s (57 min), including rebuilding all three test indexes with the French-aware normalization.

**Candidates:** 25,988,160 pairs (15 per S1), down from 132M in v2.

**France calibration:** the French rules plus stage 3 had already cut France to 3.43 matches per S1 (from 3.73). Calibration raised France's threshold to 0.877, giving 3.29 matches per S1, the US/India rate.

| Country | v2 matches/S1 | v2 empty | v3 matches/S1 | v3 empty |
|---|---|---|---|---|
| France | 3.73 | 3.2% | 3.29 | 4.6% |
| India | 3.14 | 6.8% | 3.23 | 6.6% |
| US | 3.29 | 6.0% | 3.37 | 5.8% |

**Validator:** official validator PASS with `--candidate` and `--check-ids`. The candidate file is now small enough for the full check (21 s).

**Folders:**
- `output/` = v3 (final);
- `output_v2/` = the previous v2 submission (leaderboard 0.93);
- `output_v1_fast/` = the Phase 15 fast baseline.

---

## PHASE 18 — Leaderboard 0.949; generic unseen-country handling; text features

**Leaderboard after v3: 0.949** (v2: 0.93). With the US/India holdout at 0.968, this implies France ≈ 0.84 (was ≈ 0.76).

**Requirement:** no hard-coded locations; new countries must be handled automatically.

### 18.1 Removed France-specific code; replaced with label-free, data-driven handling

- **Unseen countries are detected from the data:** any test country absent from the training pairs (`v2_pairs/train.npz` → `ent_country`). No country name appears in code.
- **Legal forms learned per unseen country** (`normalize.learn_country_profile`):
  - rule: tokens (≤ 5 characters, ≥ 1.5% share) that end the clean, deduplicated S1 names;
  - learned for France with no hints: `sarl, sas, eurl, sa, sasu, sci, ei`;
  - the same statistic on US/India recovers llc/inc/corp/pc/pllc and ltd/llp/co.

  They're stored as `profile.json` in the country index, applied per process (`set_country_profile`), and folded into distinct legal-form classes by frequency rank. Training countries have no profile, so their behaviour is unchanged.
- **Decoy words:** the country's own name, from the `country` column, is added to the decoy set for every country. Training had learned "india" as a decoy word from labels. The hand-written French words (groupe, holding, sud, ouest) were removed.
- **Hand-written French region/department table removed.**
- **Two-knob prior matching** for unseen countries, since the generator gives every country the same structure (train: 3.46 true matches per S1 and 5.6% singletons in both US and India):
  - an entity-level gate `t_top` (no match unless the best score reaches it) matches the trained countries' predicted *empty* share;
  - the pair threshold `t` then matches their predicted *matches per S1*.

  Smoke test on France: 3.81 → 3.28 matches per S1, 5.0% → 6.0% empty.

**Tried and rejected:**
- **`indic-transliteration`** (ITRANS romanization, MIT license): it adds inherent vowels and anusvaras ("impeksa praiveta limiteda"), so similarity to the English originals is *worse* (token-set 29–73) than `unidecode` + consonant skeleton (skeleton ratio 71–100) on 10 real transliterated pairs. Machine translation models were rejected too: they rarely have an allowed license and would take hours for about 500k names.
- **Learned area-alias table** (`src/v2/area_alias.py`, sparse co-occurrence + IDF-weighted context cosine): it found real aliases (`mhaaraassttr→maharashtra`, `bihaar→bihar`, `nord→hauts de france`, `st nazaire→saint nazaire`) but also merged distinct neighbouring cities (`dunkerque→lille`, `merignac→bordeaux`), which would create false matches. Not used.

### 18.2 Stage 3 + edit-distance text features (`src/v2/textsim.py`)

Nine rapidfuzz features (vectorized C++) on the normalized views:
- name: token-set, token-sort, Jaro-Winkler, space-free Levenshtein and partial ratios;
- skeleton ratio;
- address: token-set and token-sort ratios;
- a flag for a candidate name in non-Latin script.

They're computed inside the inference workers for the top-15 pairs.

| Holdout (20,000 entities) | macro F0.5 |
|---|---|
| stage 2 | 0.9618 |
| stage 3 (competition) | 0.9680 (CV 0.9671) |
| **stage 3 (competition + text)** | **0.9700** (CV 0.9696) — chosen by CV |

**Bias / context report** (holdout per-entity F0.5, stage 2 → final):

| Segment | Entities | F0.5 |
|---|---|---|
| US | 11,968 | 0.9708 → 0.9769 |
| India | 8,032 | 0.9484 → 0.9599 |
| entities with a non-Latin-script true copy | 2,319 | 0.9486 → 0.9619 |
| singletons | 1,115 | 0.9641 → 0.9641 |
| 1–2 true matches | 4,503 | 0.9323 → 0.9478 |
| 3+ true matches | 14,382 | 0.9709 → 0.9774 |

No segment degrades. India and entities with few copies are the remaining weak spots. (S1 addresses are never empty in the holdout.)

### 18.3 Final v4 test run (in progress, 23:09)

Command: `python -m src.v2.infer --source-dir ../../dataset/test --out-dir ../../output_v4 --stage3 --dump ../../output_v4_dump`

- The per-pair scores and text features are saved, so a later stage-3 change can be re-applied without redoing retrieval.
- The run rebuilds the French index automatically, because its learned profile changed from the smoke-test sample.
- Results will be appended here.

**Outlook on 0.989:** the perfect-classifier ceiling on our candidates is 0.990 (US) / 0.985 (US+India), and France (15%) has no labels. 0.989 overall is not reachable with this approach. The expected leaderboard for v4 is ~0.955–0.965.

---

*(Final validator run, submission packaging in Phase 17 — appended below as
executed.)*
