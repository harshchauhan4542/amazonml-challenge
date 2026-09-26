# Entity Resolution — Summary

Full details: `Entity_Resolution_Architecture.md` (Phases 15-16). Code: `code/business_entity_resolution/src/v2/`.
Unfamiliar term? See the **Glossary** at the end.

## Results

| Metric (entity-level macro F0.5) | Original | v2 (final) |
|---|---|---|
| True matches retrieved by blocking | 63.3% | 96.3% |
| Ceiling (perfect classifier on candidates) | 0.771 | 0.985 |
| 5-fold entity-grouped CV | — | 0.9605 → 0.9671 (stage 3) → **0.9696** (stage 3 + text features) |
| Untouched holdout (20k entities) | 0.7074 | 0.9618 → 0.9680 (stage 3) → **0.9700** (stage 3 + text features) |
| Leaderboard | — | v2 0.93 → v3 **0.949** → v4 pending |
| Candidates per S1 | 60 | **15** (cascade) |
| Full test run | 5-6 h | **57 min** (incl. index builds) |

Final submission: `output/` (v3) — official validator PASS (incl. `--check-ids`).

**v3** adds three things on top of v2:
- **Top-15 cascade:** candidates per S1 cut from 77 to 15.
- **Stage-3 competition model:** each S2/S3 record has one owner, so the model uses competing S1 entities' scores.
- **France fixes.**

**v4** makes unseen-country handling generic and adds text features:
- **Unseen countries are detected from the data**, with no country names in the code.
- **Their legal forms are learned from their own S1 names**, which gave France sarl/sas/eurl/sa/sasu/sci/ei.
- **The country's own name is a decoy word** for every country.
- **Two-knob prior calibration:** the "no match" rate and matches per S1 are set equal to the trained countries'.
- **Stage 3 gains 9 edit-distance features** (Levenshtein, Jaro-Winkler, token-set/sort ratios; rapidfuzz), taking the holdout to 0.9700.
- **Tried and rejected** (measured):
  - `indic-transliteration` romanized worse than `unidecode` + skeleton;
  - a learned area-alias table merged distinct cities.

## Pipeline

1. **Normalization** — `unidecode` transliteration (Devanagari/Bengali names), legal-suffix removal (English + transliterated forms), phone numbers stripped, repeated letters collapsed; consonant "skeleton" for phonetic spellings (`injiniyring` = `engineering`); addresses: abbreviations expanded, US state names to codes, leading zeros stripped.
2. **Blocking (candidate generation)** — per-country TF-IDF indexes on three fields, top-k by exact cosine:
   name (char 3-5 grams), skeleton (char 2-4), **address (words)**, plus exact name match. Address retrieval alone recovers 25% of matches nothing else finds.
3. **Seed expansion** — re-query with the top 3 first-round candidates (the other copies of the same business). Recall 95.2% to 96.8%.
4. **Two-stage classifier** → decision rule → output.

## Machine learning

- **Stage 1:** LightGBM (binary, 63 leaves, lr 0.1, early stopping) on 73 pair features.
- **Stage 2 (stacking):** stage-1 out-of-fold probability + group and context features, trained as two LightGBM variants (gradient-boosted trees and extra-trees).
- **Calibration + ensemble:** isotonic regression on each variant's out-of-fold predictions, then averaged (+0.001 over the best single model).
- **Validation:** entity-grouped 5-fold CV (no entity in both train and validation), plus an untouched holdout.
- **Decision rule (precision-first, tuned for F0.5):** match if `p >= 0.60` and `p >= 0.7 x best p for that entity`.
- **Tried and rejected:** class weights (0.9302 vs 0.9310), top-1 fallback rule, candidate-pool caps (−0.004), formatting-marker features.

## Features (98 in total)

| Group | Features | Why |
|---|---|---|
| Similarity (48) | TF-IDF cosines (name, skeleton, address) to the query and to its best seed; Jaccard on tokens and 2-4 / 3-5 char-grams; exact / prefix / length features; digit-token overlap; rank and gap-to-best in the candidate list | how alike the two records are |
| **Difference (25)** | legal form of each side (Pvt Ltd / LLP / LLC / Inc / ...) and conflict; address numbers shared vs unrelated vs truncated (4277→427); house number equal / related / different; added **decoy words** (north, group, holdings, ... — learned, 0% in true copies) vs **filler words** (dba, services, shri, .com — learned); word substitution; URL / junk / single-token names | separates the generator's **decoy businesses** (one detail changed) from benign copies |
| Group (9) | max / second / ratio / rank / counts / sum of stage-1 probability within the entity's candidates | an entity's matches are judged together |
| Context (8) | similarity of each candidate to the top-3 most probable candidates | a copy resembling a confident copy is likely a match |

Difference features gave the largest single classifier gain: **0.930 → 0.958**.

## Speed optimizations (identical outputs verified)

- Indexes as memory-mapped arrays shared by all worker processes, instead of a 2.7 GB copy per process.
- Numba kernels for retrieval, pair features and **LightGBM scoring** (bit-identical, ~3x faster).
- Compact index rows (2-byte column deltas), so the memory-bound scoring loop reads half the bytes.
- Retrieval computed once per distinct name (36% of test names repeat); round-1 results cached for seed expansion.
- `OPENBLAS_NUM_THREADS=1`: removed ~580 MB of unused buffers per worker that caused paging.
- Lazy loading of S2/S3 data, sequential pre-read of index files, per-record feature inputs precomputed in the index.

## Bias check (holdout, final model)

| Segment | Entities | F0.5 |
|---|---|---|
| US | 11,968 | 0.977 |
| India | 8,032 | 0.960 |
| entities with a non-Latin-script copy | 2,319 | 0.962 |
| singletons | 1,115 | 0.964 |
| 1–2 true matches | 4,503 | 0.948 |
| 3+ true matches | 14,382 | 0.977 |

No segment got worse with the later stages. The remaining weak spots are India and entities with few copies.

## Remaining gap to the 0.985 target

The ceiling itself is ~0.985. Remaining loss:

| Source | Share of remaining loss |
|---|---|
| Retrieved true matches not predicted | 36% |
| Entities with matches but no prediction | 23% |
| Blocking misses | 20% |
| Extra false matches | 15% |
| False matches on true singletons | 5% |

Many residual errors are ambiguous in the labels, for example same-name copies with an empty address.

## Glossary — what the terms mean and what they tell us

### The task

| Term | Meaning | What it tells us |
|---|---|---|
| **S1 / S2 / S3** | The three test sources. S1 records are the queries; S2/S3 records are what we match them to. | For every S1 business, we must list which S2/S3 records are the same business. |
| **Entity** | One S1 business together with all of its true S2/S3 matches. | Scores are computed per entity, then averaged. |
| **Copy** | One of the ~3.5 perturbed versions of a business in S2/S3 (typos, other script, reordered address...). | A good model finds *all* copies, not just the most similar one. |
| **Decoy** | A different business that imitates a real one but changes ONE detail (legal form, unit number, an added word like "north"). | The hardest false matches; a model that only measures similarity falls for them. |
| **Singleton** | An S1 entity with no true match (5.6% of entities). | The model must be able to answer "no match", or it loses the whole entity's score. |

### Scores

| Term | Meaning | What it tells us |
|---|---|---|
| **Precision** | Of the matches we predicted, the share that are correct. | High precision = few false matches. |
| **Recall** | Of the true matches, the share we predicted. | High recall = few missed matches. |
| **F0.5** | Combined precision/recall score that weights **precision twice as much** as recall. | A wrong match hurts more than a missed one, so the model is tuned to be careful. |
| **Macro F0.5 (entity level)** | F0.5 computed for each S1 entity, then averaged over all entities. The competition metric. | Every entity counts equally; an entity with no predictions (or a false one) scores 0. |
| **Pair-level error** | Share of individual (S1, candidate) pairs classified wrongly. | Can look excellent (0.0073) while the competition metric is still 0.71, because it ignores entity structure and matches never retrieved. |
| **Blocking recall** | Share of true matches that reach the classifier at all. | The hard limit: a match not retrieved can never be predicted (was 63%, now 96%). |
| **Ceiling** | The score a *perfect* classifier would get on our candidates. | Separates blocking problems from classifier problems (0.771 → 0.985). |
| **Cross-validation (CV)** | Split training entities into 5 parts; train on 4, score on the 5th, rotate; average. | An honest estimate of the score on unseen data (0.9605). |
| **Entity-grouped CV** | All pairs of one entity stay in the same fold. | Prevents leakage, where the model sees an entity in training and is then scored on it. |
| **Holdout** | 20,000 entities never used for training or tuning, scored once at the end. | The most trustworthy estimate of the test score (0.9618). |
| **Out-of-fold (OOF) prediction** | The prediction for a record made by the CV model that did *not* train on it. | Lets us tune thresholds and train stage 2 without cheating. |

### Retrieval (blocking)

| Term | Meaning | What it tells us |
|---|---|---|
| **Blocking / candidate generation** | Cheaply picking the few plausible S2/S3 records for each S1 record, instead of comparing against all ~10M. | Makes the problem tractable; decides the ceiling. |
| **TF-IDF** | Text vector that gives rare pieces of text more weight than common ones. | "Redbud" says more about a business than "street". |
| **Character n-grams** | Overlapping pieces of text of length n ("dol", "oll", "lli"...). | Robust to typos: "Dollins" and "Dolins" still share most pieces. |
| **Cosine similarity** | 0-1 score of how much two TF-IDF vectors point the same way. | The main "how alike" signal (`comb`, the top feature). |
| **Top-k** | Keep the k most similar records per channel. | Larger k = more recall but more work. |
| **Channel** | One retrieval route: name, skeleton, address, or exact name. | Different channels catch different perturbations. |
| **Skeleton** | Name reduced to its consonants with phonetic spelling normalized. | Matches transliterated names ("knsaltin" ~ "consulting"). |
| **Seed expansion** | A second search using the best first-round candidates as queries. | Finds copies that resemble other copies more than they resemble the S1 record. |
| **Inverted index / posting list** | For each text piece, the list of records containing it. | Lets us fetch candidates without scanning every record. |

### Model

| Term | Meaning | What it tells us |
|---|---|---|
| **LightGBM** | Gradient-boosted decision trees: many small trees, each correcting the previous trees' mistakes. | Strong on tabular features like ours; outputs a match probability per pair. |
| **Extra-trees variant** | LightGBM with randomized split points. | A more random model whose mistakes differ, which helps when averaged. |
| **Learning rate / rounds / early stopping** | Step size per tree; number of trees; stop adding trees once validation stops improving. | lr 0.1 with early stopping matched the 0.05 score in about a third of the time. |
| **Stage 1 / Stage 2 (stacking)** | Stage 1 scores each pair alone; stage 2 re-scores each pair knowing the stage-1 scores of the entity's other candidates. | An entity's matches are copies of one business, so they should be judged together. |
| **Ensemble** | Averaging several models' probabilities. | Cancels part of each model's individual errors (+0.001). |
| **Calibration (isotonic regression)** | Adjusting scores so that "0.8" really means about 80% of such pairs are matches. | Needed before averaging two models whose raw scores mean different things. |
| **Class weights (`scale_pos_weight`)** | Making the rare positive pairs count more in training. | Did not help here; tuning the decision threshold already handles the imbalance. |
| **Threshold `t` / relative threshold `alpha`** | Predict a match if p ≥ t AND p ≥ alpha × (best p for that entity). | `t` controls precision; `alpha` drops weak candidates next to a confident one. |
| **Feature importance (gain)** | How much each feature improved the trees' decisions. | Shows what the model relies on: retrieval similarity first, then number / decoy / legal-form differences. |

### Feature groups

| Term | Meaning | What it tells us |
|---|---|---|
| **Similarity features** | How alike two records are (cosines, Jaccard overlaps, exact/prefix matches). | Finds likely matches, but cannot tell a copy from a decoy. |
| **Difference features** | *How* two records differ: legal-form conflict, unrelated vs truncated numbers, added decoy vs filler words. | The key to rejecting decoys (0.930 → 0.958). |
| **Jaccard** | Shared items ÷ all items of two sets (0-1). | Overlap of tokens, character pieces or numbers. |
| **Decoy / filler words** | Words learned from data: decoy words appear only in impostor records, filler words in true copies. | An added "north" or "holdings" signals a different business; an added "dba" or "services" does not. |
| **Group features** | Stage-1 probability statistics within one entity's candidates (max, rank, how many are confident). | Tells stage 2 whether a candidate is the entity's best option or an outlier. |
| **Context features** | Similarity of a candidate to the entity's most probable candidates. | Pulls in copies that look like confident copies (e.g. the same name in another script). |

### Speed

| Term | Meaning | What it tells us |
|---|---|---|
| **Numba** | Compiles Python loops to machine code. | Retrieval, features and tree scoring run 3-10x faster with identical results. |
| **Memory-mapped (mmap) index** | Index files mapped from disk into memory that all worker processes share. | One copy of the index instead of 14 — the fix for running out of RAM. |
| **Workers** | Parallel processes, each handling a batch of queries. | Throughput stops improving at ~8, because memory bandwidth, not CPU, is the limit. |
