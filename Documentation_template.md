# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** [Your Team Name]
**Team Members:** [List all team members]
**Submission Date:** 27 September 2026

---

## 1. Executive Summary

The pipeline has three parts:
- **Blocking.** Country-partitioned TF-IDF retrieval over three normalized views (name, phonetic name skeleton, address), with a second "seed expansion" round. This retrieves 96% of true matches.
- **Matching.** A two-stage LightGBM matcher. Its 98 features include *difference* features aimed at the data's decoy businesses. Stage 2 is an isotonic-calibrated ensemble.
- **Decision.** A rule tuned for the precision-heavy macro F0.5, with each S1's candidate list cut to 15 before the final model.

A stage-3 competition model then uses the fact that every S2/S3 record belongs to at most one S1 entity.

Scores on US/India: 5-fold entity-grouped CV macro F0.5 **0.9671**, untouched 20k-entity holdout **0.9680**. The original baseline scored 0.7074.

France appears only in the test set. It is handled with French normalization and a label-free threshold calibration.

---

## 2. Methodology

### 2.1 Problem Analysis

- **Duplication:** each S1 business appears in S2/S3 as ~3.5 perturbed copies. 5.6% of S1 entities have no match.
- **Copy perturbations:**
  - typos, accents, case, word reordering;
  - names transliterated into Devanagari/Bengali/Tamil etc. (~5% of names);
  - filler words (dba, aka, formerly, services, center, shri/mr/dr, `.com` handles);
  - junk names that keep the real address;
  - addresses with reordered parts, abbreviations, leading zeros, truncated numbers (4277→427), state name ↔ code swaps, empty addresses.
- **Decoy businesses:** a real business copied with ONE change:
  - a different legal form (LLP vs Pvt Ltd; Private Limited vs Limited);
  - a changed unit/plot number (T29-202 vs 203);
  - an added business or location word (north, downtown, group, holdings, exports, ...).

  Similarity alone cannot separate these.
- **One owner per record:** every S2/S3 record belongs to at most one S1 entity (0 of 7.64M ground-truth records are shared). 26% of S2/S3 records belong to no S1 entity.
- **France** appears only in the test set (15% of test S1). Its records show the same generator patterns, with French legal forms (SARL/SAS/SASU/EURL/SCI), street abbreviations and department/region names.

### 2.2 Solution Strategy

**Approach Type:** Hybrid — multi-channel blocking + two-stage gradient-boosted matcher (+ stage-3 competition model).
**Core Innovation:** decoy-aware "difference" features learned from the data. These cover:
- legal-form conflict;
- unrelated vs truncated number changes;
- added decoy words vs filler words learned from hard negatives vs true copies.

They're combined with group-level stacking, so all of an entity's candidates are judged together.

---

## 3. Candidate Generation (Blocking)

- **Normalization:**
  - `unidecode` transliteration;
  - legal-suffix removal (English, transliterated Indian and French forms);
  - phone-number removal;
  - collapsed repeated letters;
  - consonant skeleton for phonetic spellings ("injiniyring" = "engineering");
  - address keys with expanded abbreviations, US state and French region canonicalization, and stripped leading zeros.
- **Blocking keys** (per country, in memory-mapped inverted indexes):
  - character 3-5-gram TF-IDF on the name key;
  - 2-4-gram TF-IDF on the skeleton;
  - word TF-IDF on the address key;
  - exact name key.

  Each channel returns its exact top-k by cosine, probing the query's rarest n-grams first.
- **Seed expansion:** the top 3 first-round candidates are re-queried to find copies that look more like other copies than like the S1 record. Recall 95.2% → 96.8%.
- **Candidate pairs generated:** the union (~77 per S1, capped at 80) is re-ranked by the stage-1 model. The **top 15 per S1** are the final candidate set: 26.0M pairs for 1,732,544 test S1 entities. On the holdout, the top 15 keep **100%** of the retrieved true matches.
- **How true matches are not lost:**
  - three complementary channels (the address channel alone finds 25% of matches no other channel finds);
  - seed expansion;
  - exact (not approximate) cosine;
  - recall measured on held-out entities at every change (63.3% → 96.3%).

---

## 4. Matching Model

**Features used (98):**
- **Name:** TF-IDF cosines (name, skeleton), token Jaccard, 2-4 / 3-5 char-gram Jaccard, exact/prefix/first-token match, length difference and ratio, skeleton versions of all of these.
- **Address:** TF-IDF cosine, token and char-gram Jaccard, digit-token Jaccard and overlap, exact match, length features, empty flags.
- **Difference (decoy-aware):**
  - legal-form class on both sides, plus same / conflict flags;
  - address numbers shared / unrelated / truncated;
  - house number equal / related / different;
  - decoy-word vs filler-word vs other tokens present on one side only;
  - word substitution, concatenated-name containment, URL/junk name flags.
- **Retrieval context:** similarity to the query and to its best seed, channel flags, rank and gap to the best candidate.
- **Stage 2:** group aggregates of the stage-1 probability, and each candidate's similarity to the entity's top-3 candidates.

**Model type:** LightGBM.
- **Stage 1:** 73 features.
- **Stage 2:** + 17 group/context features. Two variants (standard and extra-trees), isotonic-calibrated on out-of-fold predictions and averaged.
- **Stage 3 (competition, optional):** uses the other S1 entities claiming the same record.

**Threshold selection method:** the rule `p ≥ t and p ≥ α × max p of the entity`, with (t, α) tuned directly for macro F0.5 on out-of-fold predictions (t = 0.60, α = 0.7).

**Validation:** entity-grouped 5-fold CV (an entity's pairs never straddle folds) plus an untouched 20k-entity holdout. Class weighting was tested and rejected (0.9302 vs 0.9310).

---

## 5. Results & Error Analysis

| Stage | macro F0.5 |
|---|---|
| Baseline (name-only blocking, 27 features) | 0.7074 holdout |
| + v2 blocking (ceiling 0.771 → 0.985) | 0.931 CV |
| + difference features | 0.958 CV |
| + stage-2 stacking + isotonic ensemble | 0.9605 CV / 0.9618 holdout |
| + stage-3 competition model (one owner per S2/S3 record) | 0.9671 CV / 0.9680 holdout |
| + edit-distance text features in stage 3 (rapidfuzz) | **0.9696 CV / 0.9700 holdout** |

Leaderboard: v2 0.93, v3 0.949.

**Unseen countries (France) in v4 are handled with no country-specific code:**
- detected from the data;
- legal forms learned from their own S1 names;
- the country name used as a decoy word;
- two-knob prior calibration (empty share and matches per S1 set equal to the trained countries').

- **Final submission (`output/`):**
  - top-15 cascade, stage 3, France threshold calibrated to the US/India predicted match rate (3.29 per S1);
  - 26.0M candidate pairs (15 per S1);
  - official validator PASS, including `--check-ids`;
  - full test inference in 57 min on the laptop CPU, including index builds.
- **France has no labels** (unseen country). The first v2 leaderboard score (0.93) implied France ≈ 0.76, because France over-matched (3.73 predictions per S1). v3 fixes this in three ways:
  - French legal-form and address normalization;
  - stage 3;
  - prior-matched thresholding.

- **Common false positives:** decoys whose single change is subtle (a one-digit unit number, legal form missing on one side). 53% of false matches are copies that belong to *another* S1 entity; stage 3 targets these.
- **Common false negatives:**
  - copies with an empty address and a same-name decoy (label-ambiguous);
  - transliterated copies whose address was cut to door number + city;
  - junk-name copies;
  - blocking misses (3.7% of true matches).

---

## 6. Conclusion

Understanding the data generator mattered more than model choice:
- adding an address retrieval channel and seed expansion raised the recall ceiling from 0.77 to 0.985;
- features describing *how* two records differ (legal form, number changes, decoy words) lifted the matcher from 0.930 to 0.958;
- stacking over an entity's candidates added the rest.

Exact numba kernels, memory-mapped indexes and a 15-candidate cascade keep full test inference to under an hour on a laptop CPU.

---

## Appendix

### A. Code Artefacts

`code/business_entity_resolution/`:
- `src/v2/` holds the final pipeline;
- `README.md` has exact reproduction commands (index build → pairs → training → inference → validation);
- `requirements.txt` pins versions.

Entry point for the submission files:

```
python -m src.v2.infer --source-dir ../../dataset/test --out-dir ../../output
```

### B. Additional Results

Full engineering log with every experiment: `Entity_Resolution_Architecture.md` (Phases 15-16).
Short summary with a glossary: `Entity_Resolution_Summary.md`.
