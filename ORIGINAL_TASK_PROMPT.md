# Original Task Prompt

This is the exact instruction set given at the start of this project, preserved
verbatim for reference. `Entity_Resolution_Architecture.md` is the progressive
engineering log that resulted from following it.

---

You are the lead ML engineer, ML researcher, competitive ML practitioner, data scientist, and production engineer responsible for solving this entire machine-learning challenge.

Your job is NOT merely to implement the approach already suggested in the research documents.

Your job is to:

1. Understand the challenge completely.
2. Inspect the actual repository and dataset.
3. Perform a serious EDA.
4. Read and critically evaluate the research/report already provided.
5. Research relevant ML/entity-resolution techniques independently where useful.
6. Establish strong baselines.
7. Experiment systematically.
8. Perform feature engineering based on actual evidence from the dataset.
9. Compare alternative approaches empirically.
10. Build the strongest realistic solution that fits the challenge constraints.
11. Iterate on the solution.
12. Test every major change locally.
13. Keep a progressive technical record of everything you do.
14. Produce the exact final submission package required by the challenge.
15. Leave the repository in a clean, reproducible, runnable state.

IMPORTANT:
You are autonomous. Do not wait for me after every step.

If you encounter an ambiguity, investigate it using:
- the challenge files,
- the actual dataset,
- existing code,
- experiments,
- technical documentation,
- academic/technical literature,
- model documentation,
- package documentation,
- publicly available ML research.

However, DO NOT use external data to resolve business identities.

The challenge explicitly prohibits:
- external business/entity lookup,
- commercial entity-resolution APIs,
- government business databases,
- geocoding APIs,
- external business data augmentation,
- any external information that directly helps resolve individual businesses.

You may research ML algorithms, architectures, papers, libraries, model documentation, optimization techniques, etc., but the actual entity-resolution solution must use the provided challenge data.

==================================================
0. FIRST: UNDERSTAND THE REPOSITORY
==================================================

Before writing meaningful code:

- Inspect the complete repository tree.
- Identify all datasets.
- Identify all existing source code.
- Identify utility scripts.
- Identify submission validators.
- Identify documentation templates.
- Identify any existing experiments.
- Identify environment/dependency files.
- Identify previously generated reports.
- Identify the research documents available in the repository.

Do not assume filenames or directory structures.

Use the actual repository structure.

Create an initial understanding of:

DATA
↓
EXISTING CODE
↓
EXISTING RESEARCH
↓
CHALLENGE REQUIREMENTS
↓
EXPECTED OUTPUTS

Do not modify/delete existing important files before understanding them.

==================================================
1. READ ALL PROVIDED MATERIAL
==================================================

Read:

- problem statement
- challenge guidelines
- submission requirements
- documentation template
- existing research report
- existing ML problem guide
- existing code
- dataset description
- validation utilities

The existing research proposes approximately:

Source 1
   ↓
candidate generation / blocking
   ↓
BGE-M3 retrieval
   ↓
hard-negative mining
   ↓
Cross-Encoder reranking
   ↓
threshold optimization
   ↓
matching_results.tsv

Treat this as a research hypothesis.

DO NOT blindly implement it.

Validate whether it is actually appropriate for the observed dataset.

The research may contain incorrect assumptions, oversimplifications, or approaches that are too computationally expensive.

You are responsible for correcting them.

==================================================
2. CREATE THE PROGRESSIVE ENGINEERING REPORT IMMEDIATELY
==================================================

Create:

Entity_Resolution_Architecture.md

This is NOT a final static report.

It is a living engineering/research log.

Update it throughout the entire project.

Every major experiment, discovery, architectural change, feature decision, failure, optimization, and final decision must be recorded.

The report should progressively evolve:

PHASE 0
Repository understanding

PHASE 1
Problem understanding

PHASE 2
Dataset audit

PHASE 3
EDA

PHASE 4
Validation strategy

PHASE 5
Baseline

PHASE 6
Candidate generation experiments

PHASE 7
Feature engineering

PHASE 8
Matching model experiments

PHASE 9
Hard-negative mining

PHASE 10
Threshold optimization

PHASE 11
Ablation studies

PHASE 12
Performance optimization

PHASE 13
Final model

PHASE 14
Test inference

PHASE 15
Submission validation

PHASE 16
Final architecture

PHASE 17
Final submission package

Do NOT erase previous decisions.

If you change your mind:

OLD DECISION
→ WHY IT WAS CHANGED
→ NEW DECISION
→ EXPERIMENT/EVIDENCE SUPPORTING THE CHANGE

The report must therefore tell the complete story of how the solution evolved.

==================================================
3. DOCUMENT EVERY TECHNICAL DECISION
==================================================

For EVERY important decision, record:

Decision:
What was chosen?

Alternatives:
What alternatives were considered?

Reason:
Why was this selected?

Evidence:
What dataset observation / experiment / benchmark supports it?

Trade-offs:
What did we gain?

What did we sacrifice?

Computational cost:
CPU?
GPU?
RAM?
Disk?
Inference time?

Failure modes:
When can this approach fail?

Final status:
KEEP / REJECT / MODIFY / EXPERIMENT FURTHER

Example:

Decision:
Use character n-gram TF-IDF retrieval as one blocking mechanism.

Alternatives:
- word TF-IDF
- BM25
- dense embeddings
- ANN
- exact normalized matching

Reason:
Character n-grams may be robust to spelling variations and transliteration noise.

Evidence:
Validation candidate recall = X%
Average candidates/entity = Y
Runtime = Z seconds

Then record whether this component survives into the final system.

==================================================
4. PERFORM A REAL EDA
==================================================

Do NOT perform superficial pandas.describe() and stop.

Inspect the actual data deeply.

For every source:

- number of rows
- number of columns
- schema
- data types
- missingness
- empty strings
- null patterns
- duplicate rows
- duplicate names
- duplicate addresses
- duplicate name-address combinations
- unique counts
- cardinalities
- country distribution
- name length distribution
- address length distribution
- token counts
- character counts
- unusual Unicode
- scripts
- transliteration patterns
- punctuation
- abbreviations
- legal suffixes
- URLs
- phone numbers if present
- numbers
- postal/PIN codes
- geographic indicators
- source-specific formatting
- exact duplicates
- near duplicates

Investigate the ground truth:

- number of Source 1 entities
- number with zero matches
- number with one match
- number with multiple matches
- S2 vs S3 match distribution
- number of positives
- approximate negative space
- match multiplicity
- source-specific matching patterns

Find edge cases.

Examples:

- same name, different address
- different name, same address
- highly similar names but different businesses
- abbreviated names
- transliterations
- multilingual records
- missing names
- missing addresses
- very short records
- extremely long addresses
- duplicate-looking records
- businesses sharing locations
- chain businesses
- businesses with generic names

Do not invent examples.

Use actual records from the dataset.

Record representative examples in the report.

==================================================
5. DATA LEAKAGE AUDIT
==================================================

Perform an explicit leakage investigation.

Check:

- duplicate entities across splits
- same entity represented through multiple target records
- shared address leakage
- shared business names
- exact duplicate records
- near duplicate records
- source-specific leakage
- ground-truth leakage
- target-derived features
- validation contamination
- candidate-generation contamination
- hard-negative contamination

Do not use random pair-level splitting if it creates entity leakage.

Design a validation strategy appropriate for entity resolution.

Explain the choice.

==================================================
6. FORMALIZE THE PROBLEM
==================================================

Write down:

Input:
X

Target:
Y

Unit of prediction:
Source1 ↔ Source2/Source3 entity pair

Candidate-generation problem:
retrieve likely candidates

Matching problem:
determine whether candidate pairs represent the same entity

Final aggregation:
produce zero, one, or multiple matches per Source 1 entity

Evaluation:
macro F0.5

The solution must explicitly account for singleton Source 1 entities.

==================================================
7. BUILD A BASELINE BEFORE ADVANCED ML
==================================================

Do not jump directly to transformers.

Build progressively stronger baselines.

At minimum investigate appropriate versions of:

1. Exact normalized matching
2. Name similarity
3. Address similarity
4. Combined deterministic scoring
5. TF-IDF / character n-gram retrieval
6. BM25 or equivalent lexical retrieval if useful
7. Dense embedding retrieval if computationally justified
8. Hybrid retrieval

For each baseline measure:

- validation F0.5
- precision
- recall
- candidate recall
- average candidate count
- candidate reduction ratio
- runtime
- memory usage

Record all results.

==================================================
8. CANDIDATE GENERATION IS A FIRST-CLASS MODEL
==================================================

Treat candidate generation as one of the most important components.

The challenge explicitly evaluates the candidate set.

The final candidate_pairs.tsv must represent the candidates actually sent to the final matching model.

Candidate generation must:

maximize true-match recall
while keeping candidate count small.

Investigate multiple candidate-generation strategies.

Possible strategies include:

- exact normalized keys
- character n-gram TF-IDF
- BM25
- lexical fuzzy retrieval
- dense embeddings
- ANN
- multilingual embeddings
- BGE-M3
- multiple retrieval channels
- field-specific retrieval
- name retrieval
- address retrieval
- combined representation
- reciprocal rank fusion
- union/intersection of retrieval channels
- adaptive top-k
- country-aware retrieval where justified
- exact/high-confidence deterministic candidates

Do not implement all of these blindly.

Experiment.

Measure:

Candidate Recall =
number of true matches appearing in candidate set
/
number of true matches

Also measure:

average candidates per Source 1
median candidates
p95 candidates
maximum candidates
candidate reduction ratio
runtime
memory

Optimize the candidate generator based on actual evidence.

==================================================
9. DO NOT ASSUME ONE GLOBAL TOP-K
==================================================

Investigate whether a fixed top-K is appropriate.

Consider:

- adaptive K
- confidence-based candidate expansion
- different K for different record quality
- multiple retrieval channels
- larger K for ambiguous records
- smaller K for high-confidence records

But only retain complexity if validation demonstrates a benefit.

==================================================
10. FEATURE ENGINEERING MUST BE DATA-DRIVEN
==================================================

You are responsible for discovering useful features.

Do not assume all features are useful.

Construct candidate-pair features such as appropriate:

NAME FEATURES
- exact normalized match
- token overlap
- character n-gram similarity
- Jaccard
- cosine similarity
- edit similarity
- Levenshtein-based similarity
- token-set similarity
- token-sort similarity
- prefix/suffix overlap
- abbreviation compatibility
- character length difference
- token count difference

ADDRESS FEATURES
- exact normalized match
- character similarity
- token overlap
- numeric-token overlap
- postal-code overlap
- locality overlap
- state/region overlap
- house/building number overlap
- address length difference
- component overlap

CROSS-FIELD FEATURES
- name similarity
- address similarity
- combined similarity
- country compatibility
- name-address consistency
- retrieval score
- rank from each retrieval system
- agreement between retrieval systems

QUALITY FEATURES
- missingness
- text length
- number of tokens
- Unicode/script indicators
- number density
- punctuation density

Again:

DO NOT assume every feature belongs in the final model.

Perform ablation tests.

For every feature group:

baseline
+
feature group
=
delta F0.5

Keep features that demonstrably improve generalization or robustness.

Remove redundant/noisy features.

==================================================
11. INVESTIGATE MULTIPLE MATCHING MODELS
==================================================

Depending on dataset size and computational resources, evaluate realistic options.

Potential models:

- Logistic Regression
- LightGBM
- XGBoost if appropriate
- Random Forest / ExtraTrees where useful
- shallow neural network
- cross encoder
- multilingual cross encoder
- embedding similarity + classical model
- hybrid feature-based model
- fine-tuned transformer

Do not automatically choose the largest model.

The goal is:

high F0.5
+
high precision
+
good recall
+
reasonable runtime
+
reasonable memory
+
reproducibility

If a classical model performs nearly as well as a transformer at a fraction of the computational cost, document that result.

If a transformer materially improves the validation score, quantify the improvement.

==================================================
12. BGE-M3 / CROSS-ENCODER HYPOTHESIS
==================================================

The provided research proposes:

BGE-M3
→ candidate generation
→ hard negatives
→ BGE reranker / Cross-Encoder
→ threshold optimization

Investigate this seriously.

But verify:

- model availability
- model license
- parameter count
- memory requirements
- inference throughput
- maximum input length
- multilingual behavior
- compatibility with available hardware
- whether fine-tuning is feasible
- whether it actually improves validation performance

If it is too slow or memory-heavy:

find a realistic alternative.

Possible alternatives:

- smaller multilingual encoder
- TF-IDF + tree model
- BM25 + feature model
- embedding similarity + LightGBM
- hybrid lexical/dense retrieval
- two-stage classical ML pipeline

The final choice must be evidence-based.

==================================================
13. HARD NEGATIVE MINING
==================================================

If a learned matching model is used, create realistic hard negatives.

Hard negatives should come from records that look similar but are actually different.

Potential sources:

- top retrieval candidates that are false matches
- same/similar business names but different entities
- same addresses with different businesses
- transliteration collisions
- common chain names
- nearby businesses
- high lexical similarity false positives

Do not accidentally label true matches as negatives.

Track:

positive count
random negative count
hard negative count
hard-negative difficulty
source distribution

Record how the negative dataset was constructed.

==================================================
14. TRAINING DATA CONSTRUCTION
==================================================

Ensure that training pairs are generated without leakage.

Do not generate validation negatives using information unavailable at inference time.

Do not allow validation entities to influence training.

Use an entity-aware validation strategy.

If GroupKFold or another grouping mechanism is appropriate, verify it against the actual dataset structure rather than blindly following the research report.

==================================================
15. THRESHOLD OPTIMIZATION
==================================================

Do NOT blindly use 0.5.

Optimize threshold against the actual challenge metric.

Evaluate:

threshold
precision
recall
F0.5
singleton correctness
false-positive rate
false-negative rate

Also investigate whether one global threshold is appropriate.

Possible alternatives:

- global threshold
- source-specific threshold
- confidence-aware threshold
- candidate-rank-aware threshold
- quality-aware threshold

Only use more complex thresholding if validation supports it.

Remember:

The metric is macro-averaged F0.5 and singleton entities matter.

==================================================
16. ENTITY-LEVEL EVALUATION
==================================================

Do not rely only on pair-level accuracy/F1.

Implement the actual competition-style evaluation.

For every Source 1 entity:

predicted matches
ground-truth matches

Calculate:

precision
recall
F0.5

Then macro-average over Source 1 entities.

Explicitly evaluate:

- singleton accuracy
- multi-match entities
- S2 matches
- S3 matches
- difficult entities
- ambiguous names
- multilingual/transliterated records
- missing fields

Create a detailed validation report.

==================================================
17. ABLATION STUDIES
==================================================

Perform meaningful ablations.

Examples:

A:
exact matching

B:
A + fuzzy features

C:
B + TF-IDF retrieval

D:
C + dense retrieval

E:
D + hybrid retrieval

F:
E + feature-based reranker

G:
F + transformer reranker

H:
G + hard negatives

I:
H + optimized threshold

Only progress when the experiment provides useful evidence.

Record every experiment in Entity_Resolution_Architecture.md.

==================================================
18. COMPUTATIONAL REALISM
==================================================

This is extremely important.

The final solution must be realistic.

Before choosing an architecture, estimate:

N1 = number of Source 1 records
N2 = number of Source 2 records
N3 = number of Source 3 records

Never create the full Cartesian product unless it is demonstrably tiny.

Estimate:

N1 × (N2 + N3)

If too large:

use blocking/retrieval.

For every major component measure:

- wall-clock time
- peak memory
- CPU usage where practical
- GPU usage where practical
- model size
- index size
- candidate count

Use:

- batching
- vectorization
- ANN
- sparse matrices
- efficient serialization
- caching
- multiprocessing/threading only where beneficial
- incremental processing
- memory mapping where appropriate

Avoid unnecessary copies of huge DataFrames.

Avoid loading enormous intermediate objects into memory when streaming/chunking works.

==================================================
19. TESTING
==================================================

Write tests for:

- normalization
- feature extraction
- candidate generation
- candidate recall
- scoring
- thresholding
- output generation
- submission validation

Include edge cases.

At minimum:

- empty names
- empty addresses
- Unicode
- commas
- tabs
- duplicate IDs
- singleton entities
- multiple matches
- no candidates
- candidate IDs outside allowed sources

==================================================
20. FINAL OUTPUT FORMAT
==================================================

The challenge requires:

output/
├── matching_results.tsv
└── candidate_pairs.tsv

matching_results.tsv:

source1_entity_id
matched_entity_ids

candidate_pairs.tsv:

source1_entity_id
candidate_entity_ids

Every Source 1 test entity must appear exactly once.

Empty matches must remain empty.

No duplicate IDs.

Only S2/S3 IDs may be used as matches.

Every final match MUST appear in candidate_pairs.tsv.

Use tab-separated files.

Run the official validator.

Do not consider the pipeline finished until validation passes.

==================================================
21. REQUIRED FINAL SUBMISSION STRUCTURE
==================================================

Produce:

<team_name>_submission.zip

containing:

output/
    matching_results.tsv
    candidate_pairs.tsv

code/
    business_entity_resolution/
        src/
        README.md
        requirements.txt

Documentation_template.md

Additionally maintain:

Entity_Resolution_Architecture.md

The methodology file must satisfy the official challenge requirements.

The larger engineering report can contain the full detailed research/experiment history.

==================================================
22. FLOWCHARTS
==================================================

Entity_Resolution_Architecture.md MUST contain ASCII flowcharts.

At minimum include:

A. Overall architecture

Raw TSV
   ↓
Data Validation
   ↓
Normalization
   ↓
Feature / Representation Generation
   ↓
Candidate Generation
   ↓
Candidate Filtering
   ↓
Pair Feature Generation
   ↓
Matching Model
   ↓
Score Calibration
   ↓
Threshold / Decision Logic
   ↓
Entity-Level Aggregation
   ↓
matching_results.tsv

B. Training flow

Training TSV
   ↓
Ground Truth
   ↓
Positive Pairs
   ↓
Candidate Retrieval
   ↓
Hard Negative Mining
   ↓
Pair Dataset
   ↓
Train Model
   ↓
Validation
   ↓
Threshold Optimization

C. Exact file-to-file flow

Show exactly:

dataset/train/*.tsv
       ↓
which script
       ↓
which intermediate artifact
       ↓
which model
       ↓
which output

and separately:

dataset/test/*.tsv
       ↓
...
       ↓
output/*.tsv

==================================================
23. CODE QUALITY
==================================================

Write clean, human-readable Python.

Prefer:

- small functions
- meaningful names
- modular architecture
- type hints where useful
- clear interfaces
- deterministic seeds where applicable
- configuration separated from logic
- reusable components

Do NOT fill the code with unnecessary comments.

Comments should explain WHY, not obvious WHAT.

Use docstrings for important public functions/classes where useful.

Avoid:

# load dataframe
df = pd.read_csv(...)

Prefer code that is self-explanatory.

==================================================
24. REPRODUCIBILITY
==================================================

The final solution must be reproducible.

README must explain:

1. environment setup
2. dependencies
3. dataset location
4. training
5. validation
6. inference
7. output generation
8. submission validation

Pin dependency versions where practical.

Record model names and versions.

Record important hyperparameters.

Record random seeds.

Record expected resource requirements.

==================================================
25. MODEL LICENSE COMPLIANCE
==================================================

The challenge requires the final model to satisfy the stated license and parameter constraints.

Before finalizing any pretrained model:

VERIFY:

- license
- parameter count
- redistribution/use constraints
- dependency compatibility

Do not assume a model is allowed merely because it is popular.

Record license verification in the report.

==================================================
26. RESEARCH DISCIPLINE
==================================================

When researching an alternative technique:

1. Explain the technique.
2. Explain why it might help THIS dataset.
3. Implement a minimal experiment.
4. Measure it.
5. Compare against the current best.
6. Keep or reject it based on evidence.

Do not endlessly experiment.

Prioritize experiments with high expected value.

==================================================
27. EXPERIMENT TRACK
==================================================

Maintain a table in Entity_Resolution_Architecture.md:

| Experiment | Candidate Method | Model | Features | F0.5 | Precision | Recall | Candidate Recall | Avg Candidates | Runtime | Memory | Decision |
|------------|------------------|-------|----------|------|-----------|--------|------------------|----------------|---------|--------|----------|

Never overwrite previous experiment results.

The report must show the progression.

==================================================
28. FAILURE LOG
==================================================

Maintain:

## Failed Approaches

For each:

- approach
- reason attempted
- result
- failure reason
- computational cost
- lesson learned
- whether any component was retained

Failures are valuable research information.

==================================================
29. FINAL SELF-REVIEW
==================================================

Before declaring completion, perform a complete audit.

Ask:

DATA
- Did I inspect the complete dataset?
- Did I identify edge cases?
- Did I investigate leakage?

EDA
- Is the EDA quantitative?
- Are important findings documented?

VALIDATION
- Does validation resemble the competition?
- Is entity leakage controlled?
- Is F0.5 implemented correctly?

BLOCKING
- Is candidate recall high?
- Is candidate count small?
- Is candidate_pairs.tsv exactly the final model input?

MODEL
- Is the model justified by experiments?
- Is it computationally realistic?
- Is the model license compliant?

FEATURES
- Were features selected through evidence?
- Were ablations performed?

THRESHOLD
- Was threshold optimized using validation?
- Were singleton effects considered?

CODE
- Is it modular?
- Is it reproducible?
- Is it understandable?
- Are comments restrained?

OUTPUT
- Does matching_results.tsv contain every Source 1 test entity?
- Are IDs valid?
- Are there duplicates?
- Are final matches subsets of candidates?

VALIDATOR
- Does the official validator PASS?

DOCUMENTATION
- Does Entity_Resolution_Architecture.md contain the complete progression?
- Are all important technical decisions documented?
- Are flowcharts present?
- Can another engineer reproduce the solution?

==================================================
30. IMPORTANT AUTONOMY RULE
==================================================

Do not stop after implementing the first working solution.

The workflow is:

UNDERSTAND
→ EDA
→ BASELINE
→ EXPERIMENT
→ MEASURE
→ IMPROVE
→ VALIDATE
→ DOCUMENT
→ REPEAT

Continue iterating until:

- improvements become marginal,
- the remaining improvements are not worth their computational cost,
- or the available time/resources make further experimentation unreasonable.

Then finalize the strongest empirically justified solution.

==================================================
31. FINAL RESPONSE
==================================================

When finished, give me a concise human-readable summary containing:

1. Final architecture
2. Why it was selected
3. Best validation F0.5
4. Candidate recall
5. Average candidates per Source 1
6. Important features
7. Final model
8. Threshold
9. Runtime
10. Memory/resource requirements
11. Main experiments performed
12. Main approaches rejected
13. Exact files generated
14. Official validator result
15. Exact command to reproduce the final submission

Do NOT claim something was tested if it was not actually tested.

Do NOT claim a score that was not actually measured.

Do NOT hide failed experiments.

Start now.

First inspect the repository and datasets.

Do not begin by writing the final model.

First understand what you actually have.
