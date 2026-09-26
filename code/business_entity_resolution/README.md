# Business Entity Resolution — reproduction guide

Final pipeline: `src/v2/`. Earlier pipelines (`src/blocking`, `src/features`, `src/models`,
`src/inference/generate_submission.py`, `src/inference/fast_infer.py`) are kept for history.
They're documented in `../../Entity_Resolution_Architecture.md`, and the short version is in
`../../Entity_Resolution_Summary.md`.

## Environment

- Python 3.13, CPU only (developed on a 16-thread laptop with 16 GB RAM).
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Data layout

Commands are run from this folder (`code/business_entity_resolution`), and the data is expected at `../../dataset/{train,test}/`. All artifacts are written under `artifacts/`.

## End-to-end: data → blocking → matching → output

```bash
# 1. Build the train indexes (name / skeleton / address TF-IDF per country) and check blocking recall
python -m src.v2.eval_blocking --n-val 6000 --expand \
    --expand-cfg '{"seeds":3,"min_score":1.0,"k":{"name":20,"skel":10,"addr":20}}'

# 2. Build labelled pair sets: 50k train entities, plus the 20k holdout from artifacts/splits/val_entity_ids.txt
python -m src.v2.build_pairs --n-train 50000 --n-val 20000
python -m src.v2.add_rows        # index rows per pair (for context features)
python -m src.v2.add_diff        # decoy-aware difference features + learned word lists

# 3. Train the two-stage model (entity-grouped 5-fold CV, isotonic ensemble, F0.5 rule)
python -m src.v2.train2

# 4. (optional) Stage 3: first score every train S1, then fit the competition model
python -m src.v2.infer --source-dir ../../dataset/train --prefix train \
    --cache-dir artifacts/v2_cache/train --out-dir artifacts/v2_trainpass \
    --dump artifacts/v2_trainpass/dump
python -m src.v2.stage3

# 5. Test inference: builds the test indexes on first run, writes both submission files
python -m src.v2.infer --source-dir ../../dataset/test --out-dir ../../output [--stage3]

# 6. Validate the submission
python ../../dataset/utils/validate_submission.py \
    --matching ../../output/matching_results.tsv --test-dir ../../dataset/test
```

## Outputs

- **`output/matching_results.tsv`:** one row per test S1 entity, with its predicted S2/S3 matches.
- **`output/candidate_pairs.tsv`:** the top-15 candidates per S1 entity. This is exactly the set that the stage-2 model scores. A stage-1 LightGBM re-ranks the blocking union, which is about 77 candidates per entity, down to these 15.

## Code map (`src/v2`)

| File | Role |
|---|---|
| `normalize.py` | name key (transliteration, legal suffixes incl. French), consonant skeleton, address key (abbreviations, US states, French regions) |
| `index.py` | per-country memory-mapped TF-IDF indexes plus per-record feature inputs |
| `candgen.py` | retrieval: name / skeleton / address / exact channels, seed expansion, union scoring |
| `features.py`, `diff_features.py`, `context.py`, `stack.py` | similarity, decoy-difference, context and group features; decision rule |
| `build_pairs.py`, `add_rows.py`, `add_diff.py` | labelled training pairs |
| `train2.py` | two-stage LightGBM + isotonic-calibrated ensemble, 5-fold entity-grouped CV |
| `stage3.py` | competition between S1 entities for the same record (one-owner structure) |
| `infer.py` | test inference: cascade to top 15, stage 2, optional stage 3, writes outputs |

The numba kernels shared with the fast v1 pipeline live in `src/inference/fastcore.py` and `fastfeat.py`.

No external data or services are used, and there are no pretrained models: every model is a LightGBM model (MIT license) trained only on the provided training data.
