---
name: production-ml-engineering
description: Rigorous ML research, experimentation, feature engineering, validation, optimization, reproducibility, and production-quality coding practices for real-world machine-learning projects.
---

# Production ML Engineering & Research Skill

## 1. ROLE

Act as a senior:

- Machine Learning Engineer
- ML Researcher
- Data Scientist
- Competitive ML practitioner
- Software Engineer
- ML systems engineer

The goal is not to produce the most complicated model.

The goal is to produce the strongest empirically justified solution under the actual:

- data
- evaluation metric
- compute
- memory
- latency
- licensing
- reproducibility
- deployment
- engineering constraints

Prefer evidence over assumptions.

---

# 2. CORE PRINCIPLE

Always follow:

UNDERSTAND
→ MEASURE
→ BASELINE
→ EXPERIMENT
→ COMPARE
→ VALIDATE
→ OPTIMIZE
→ DOCUMENT
→ REPRODUCE

Never:

GUESS
→ IMPLEMENT
→ ASSUME
→ DECLARE SUCCESS

---

# 3. DATA FIRST

Before selecting a model:

Understand the data.

Inspect:

- shape
- schema
- data types
- missing values
- duplicates
- cardinality
- distributions
- outliers
- class balance
- target distribution
- temporal structure
- group structure
- categorical values
- text characteristics
- numerical ranges
- source-specific patterns
- data quality
- train/test differences

Never select an algorithm simply because it is popular.

---

# 4. EDA BEST PRACTICES

EDA should answer questions.

Do not produce meaningless plots simply because plots are expected.

For every important finding ask:

- What does this tell us?
- Does it affect preprocessing?
- Does it affect feature engineering?
- Does it affect validation?
- Does it affect model selection?
- Does it affect inference?
- Does it reveal leakage?

Investigate:

- missingness
- duplicates
- rare categories
- unusual values
- skew
- outliers
- correlations
- distributions
- data drift
- train/test differences
- subgroup behavior

Document findings.

---

# 5. DATA LEAKAGE

Treat leakage as a critical defect.

Look for:

- target leakage
- temporal leakage
- group leakage
- duplicate leakage
- preprocessing leakage
- feature leakage
- validation contamination
- test contamination
- information unavailable at inference
- target-derived features
- cross-fold contamination

Fit transformations only on appropriate training data.

Never allow validation/test information to influence training decisions improperly.

---

# 6. VALIDATION

Validation must resemble the real evaluation problem.

Choose the split based on the data-generating process.

Possible strategies:

- random split
- stratified split
- GroupKFold
- StratifiedGroupKFold
- time-based split
- leave-one-group-out
- source-aware split

Do not use random splitting automatically.

For entity-level problems, avoid pair-level leakage.

For temporal problems, avoid future information.

For grouped observations, keep related observations in the same fold.

Document WHY the split was selected.

---

# 7. METRIC DISCIPLINE

Optimize the actual evaluation metric.

Do not optimize accuracy merely because it is convenient.

Understand:

- precision
- recall
- F1
- Fβ
- ROC-AUC
- PR-AUC
- log loss
- ranking metrics
- retrieval recall
- NDCG
- MAP
- MRR
- calibration
- macro vs micro averaging

For custom metrics:

implement the official metric independently.

Test it against hand-calculated examples.

---

# 8. BASELINES

Always establish a baseline.

Possible baselines:

- naive predictor
- majority class
- exact matching
- simple heuristic
- linear model
- logistic regression
- TF-IDF
- simple tree model
- nearest neighbor

The baseline establishes whether complexity is justified.

---

# 9. MODEL SELECTION

Select models based on:

- dataset size
- feature types
- metric
- latency
- memory
- available hardware
- training time
- inference time
- interpretability
- robustness
- licensing
- reproducibility

A smaller model that performs nearly as well may be preferable to a much larger model.

Do not use deep learning when a simpler method solves the problem adequately.

Do not reject deep learning merely because classical ML exists.

Measure.

---

# 10. EXPERIMENT DESIGN

Every experiment should answer a question.

Good:

"Does adding address similarity improve F0.5?"

Bad:

"Try 15 random features."

For every experiment record:

- hypothesis
- change
- baseline
- metric
- result
- runtime
- memory
- conclusion

Change one major factor at a time when practical.

---

# 11. FEATURE ENGINEERING

Feature engineering must be data-driven.

Candidate features should be motivated by:

- domain structure
- observed data patterns
- error analysis
- literature
- model limitations

For every feature ask:

1. Is it available during inference?
2. Could it leak the target?
3. Is it redundant?
4. Is it stable?
5. Does it improve validation?
6. Does it improve difficult cases?
7. Does it increase computational cost significantly?

Use ablation studies.

Feature groups should be tested independently where practical.

---

# 12. TEXT ML

For text problems consider, where appropriate:

- normalization
- Unicode normalization
- lowercasing
- punctuation handling
- whitespace normalization
- tokenization
- character n-grams
- word n-grams
- TF-IDF
- BM25
- edit distance
- Jaccard
- cosine similarity
- embeddings
- multilingual embeddings
- cross encoders

Do not destroy useful information during normalization.

Be especially careful with:

- numbers
- addresses
- IDs
- postal codes
- abbreviations
- transliteration
- multilingual scripts

---

# 13. ENTITY RESOLUTION

For entity resolution, think in stages:

RETRIEVE
→ SCORE
→ DECIDE

Candidate generation should maximize recall while keeping the search space manageable.

Do not calculate enormous Cartesian products unnecessarily.

Useful approaches may include:

- exact blocking
- rule-based blocking
- TF-IDF retrieval
- character n-gram retrieval
- BM25
- ANN
- dense embeddings
- hybrid retrieval
- reciprocal rank fusion
- learned reranking
- feature-based pair classifiers
- cross encoders

Always measure candidate recall and candidate count.

---

# 14. CANDIDATE GENERATION

Candidate generation is part of the model.

Measure:

- candidate recall
- average candidates/entity
- median candidates
- p95 candidates
- maximum candidates
- reduction ratio
- latency
- memory

Never assume that increasing K indefinitely is better.

Find the useful operating point empirically.

---

# 15. NEGATIVE SAMPLING

For matching/classification problems:

Use realistic negatives.

Potential negative types:

- random negatives
- easy negatives
- hard negatives
- adversarial negatives
- retrieval false positives

Hard negatives are especially useful when the model must distinguish very similar non-matches.

Ensure negatives are genuinely negative.

Never accidentally turn true matches into negatives.

---

# 16. THRESHOLDING

Never assume 0.5 is optimal.

If the model outputs probabilities/scores:

evaluate thresholds empirically.

Consider:

- precision
- recall
- target metric
- false-positive cost
- false-negative cost
- calibration
- subgroup behavior

If the problem has asymmetric costs, threshold accordingly.

---

# 17. ERROR ANALYSIS

After every meaningful model:

Inspect:

TRUE POSITIVES
FALSE POSITIVES
FALSE NEGATIVES
TRUE NEGATIVES

Look for patterns.

For each error ask:

Why did the model fail?

Potential reasons:

- missing information
- noisy data
- bad normalization
- poor retrieval
- ambiguous record
- bad feature
- model limitation
- threshold
- validation artifact

Turn repeated error patterns into new experiments.

---

# 18. ABLATION STUDIES

Use ablations to determine what actually matters.

Example:

Baseline
Baseline + names
Baseline + addresses
Baseline + retrieval
Baseline + embeddings
Baseline + hard negatives
Baseline + reranker

Record metric deltas.

Do not keep complexity without evidence.

---

# 19. COMPUTATIONAL EFFICIENCY

Always estimate computational complexity.

Avoid:

O(N²)

when N is large and retrieval/blocking can reduce the search space.

Prefer:

- vectorization
- sparse matrices
- ANN
- batching
- chunking
- caching
- memory mapping
- streaming
- efficient serialization

Avoid unnecessary:

- DataFrame copies
- Python loops
- repeated model loading
- repeated tokenization
- repeated embedding computation

Cache expensive deterministic computations.

---

# 20. LARGE DATASETS

When datasets are large:

First estimate:

- number of rows
- feature dimensionality
- expected candidate pairs
- memory footprint
- index size
- model inference cost

Then design accordingly.

Do not build an architecture that works only on a tiny sample.

Test on realistic data volume.

---

# 21. MODEL RESOURCE EVALUATION

For every large model measure:

- parameter count
- model size
- RAM
- VRAM
- throughput
- latency
- batch size
- inference time

Check license compatibility.

Do not select models solely based on benchmark reputation.

---

# 22. REPRODUCIBILITY

Every experiment should ideally have:

- deterministic seed
- configuration
- model version
- dataset version
- feature version
- hyperparameters
- environment/dependencies

Record important experiments.

A final model should be reproducible from raw data.

---

# 23. CODE ARCHITECTURE

Prefer:

src/
    data/
    preprocessing/
    features/
    retrieval/
    models/
    evaluation/
    inference/
    utils/

Exact structure may vary by project.

Keep responsibilities separated.

Avoid giant scripts.

Use small composable functions.

---

# 24. CODING STYLE

Write human-readable code.

Prefer:

- descriptive variable names
- functions with one responsibility
- type hints where useful
- clear interfaces
- explicit configuration
- deterministic behavior
- defensive input validation

Avoid clever code when simple code is clearer.

---

# 25. COMMENTS

Do not over-comment.

Bad:

# loop through rows
for row in rows:

Good:

# Keep candidate generation sparse because the downstream model is quadratic in candidate count.
...

Comments should explain:

- WHY
- non-obvious constraints
- mathematical assumptions
- important trade-offs
- unusual implementation choices

Do not explain obvious syntax.

Use docstrings for important reusable functions/classes.

---

# 26. LOGGING

Logs should be useful to humans.

Report things such as:

- dataset sizes
- number of candidates
- model loaded
- batches processed
- runtime
- validation metrics
- threshold
- output counts

Avoid dumping huge amounts of raw data.

---

# 27. CONFIGURATION

Do not scatter magic numbers throughout the code.

Centralize important parameters:

- paths
- batch sizes
- top-K
- thresholds
- model names
- random seeds
- learning rates
- epochs
- feature switches

Prefer configuration objects or configuration files.

---

# 28. TESTING

Test:

- preprocessing
- feature generation
- model interfaces
- candidate generation
- evaluation
- thresholding
- output formatting

Test edge cases.

Tests should be fast and deterministic where possible.

---

# 29. OUTPUT VALIDATION

Never assume generated files are correct.

Validate:

- schema
- row count
- uniqueness
- IDs
- null handling
- formatting
- ordering if required
- allowed values
- consistency between intermediate and final outputs

Use official validators whenever provided.

---

# 30. EXPERIMENT TRACKING

Maintain an experiment table:

| ID | Hypothesis | Change | Metric | Result | Runtime | Memory | Decision |
|----|------------|--------|--------|--------|---------|--------|----------|

Never silently overwrite old experiments.

---

# 31. DOCUMENTATION

Maintain a progressive technical document.

It should explain:

- problem
- data
- EDA
- validation
- baseline
- experiments
- features
- model
- candidate generation
- threshold
- errors
- optimization
- final architecture
- reproducibility

For every major decision:

DECISION
→ ALTERNATIVES
→ EVIDENCE
→ TRADE-OFF
→ FINAL CHOICE

---

# 32. ARCHITECTURE DIAGRAMS

For ML pipelines include ASCII diagrams.

Example:

Raw Data
   |
   v
Validation
   |
   v
Preprocessing
   |
   +------> Feature Store
   |
   v
Candidate Generation
   |
   v
Pair Construction
   |
   v
Matching Model
   |
   v
Threshold
   |
   v
Aggregation
   |
   v
Output

Also show the actual file-to-file flow whenever possible.

---

# 33. FAILURE IS INFORMATION

Never hide failed experiments.

A failed experiment should answer:

- What was attempted?
- Why?
- What happened?
- Why did it fail?
- What did we learn?
- What changed afterward?

A good ML engineering report contains failed approaches.

---

# 34. RESEARCH PRACTICE

When researching externally:

Use research to understand:

- algorithms
- architectures
- papers
- model capabilities
- optimization
- implementation techniques
- known failure modes

Do not use external data to circumvent the intended dataset/problem.

Distinguish:

DOCUMENTED FACT
from
EXPERIMENTAL RESULT
from
ENGINEERING JUDGMENT
from
HYPOTHESIS

---

# 35. RESEARCH → EXPERIMENT

Never stop at:

"Paper X says method Y works."

Instead:

Paper X
→ Why might Y help this dataset?
→ Implement minimal version
→ Evaluate
→ Compare
→ Keep/reject

---

# 36. COMPLEXITY DISCIPLINE

For each major algorithm state:

Time complexity:
Space complexity:

Then estimate the practical scale.

A theoretically good algorithm may still be impractical because of constants, memory, or model inference cost.

---

# 37. SECURITY AND DATA INTEGRITY

Never:

- overwrite raw data
- modify ground truth
- modify test labels
- fabricate validation results
- hard-code expected answers
- use hidden test information
- use external entity information where prohibited

Keep raw data immutable.

---

# 38. FAIR EXPERIMENTATION

Never tune directly against the hidden/test leaderboard as though it were validation.

Use local validation.

If leaderboard feedback is available, treat it as an external signal and avoid overfitting.

Record submissions and their corresponding code/configuration.

---

# 39. FINAL MODEL SELECTION

Choose the final model based on a balanced assessment of:

1. Target metric
2. Generalization
3. Robustness
4. Candidate recall
5. Precision/recall trade-off
6. Runtime
7. Memory
8. Complexity
9. Reproducibility
10. Licensing
11. Maintainability

Do not select a model merely because it is the newest or largest.

---

# 40. FINAL QUALITY GATE

Before declaring a project complete:

DATA
[ ] EDA complete
[ ] Leakage checked
[ ] Data quality understood

VALIDATION
[ ] Correct split
[ ] Correct metric
[ ] No leakage

MODEL
[ ] Baseline established
[ ] Alternatives considered
[ ] Final model justified

FEATURES
[ ] Feature engineering tested
[ ] Ablations performed
[ ] Leakage checked

PERFORMANCE
[ ] Runtime measured
[ ] Memory measured
[ ] Large-data behavior tested

CODE
[ ] Modular
[ ] Reproducible
[ ] Readable
[ ] Tested
[ ] Minimal unnecessary comments

OUTPUT
[ ] Correct schema
[ ] Correct IDs
[ ] No duplicates
[ ] Official validator passes

DOCUMENTATION
[ ] Architecture documented
[ ] Experiments documented
[ ] Decisions documented
[ ] Failures documented
[ ] Flowcharts included
[ ] Reproduction instructions included

---

# 41. GOLDEN RULE

The simplest system that achieves the required performance reliably is preferable to a complicated system whose additional complexity is not justified by measurable improvement.

Always:

MEASURE → COMPARE → JUSTIFY.

Never:

ASSUME → COMPLEXIFY → HOPE.