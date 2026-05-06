# ProvenAI Project Handbook

## Purpose of this document

This handbook is the "understand the whole repo" document for ProvenAI. It is meant to help a new teammate, reviewer, or future-you quickly understand:

- what the project is trying to do
- how the proposal maps onto the implemented system
- how the repository is structured
- how data flows through each phase
- what each module is responsible for
- what has been fully implemented versus what is approximated
- where to find the most important artifacts, reports, and commands

This document is intentionally detailed. If you only read one file to understand the project, read this one.

---

## 1. Project in one paragraph

ProvenAI is a research-oriented explainable multi-hop question answering system built around HotpotQA. Its job is not only to answer questions, but also to make the answer traceable. It does this by retrieving evidence documents, generating a citation-aware answer, auditing whether the cited sources align with HotpotQA supporting facts, and then performing ablation-style influence analysis to estimate which retrieved resources actually mattered. The end result is a pipeline that can show the final answer, reasoning chain, citations, source cards, attribution metrics, and influence verdicts in an interactive Streamlit dashboard.

---

## 2. Original research intent vs current implementation

### 2.1 What the proposal aimed for

From `Proposal.pdf` and `Master Project Document (The _Live_ Doc).docx`, the intended research setup was:

- an open-weight 7B to 8B language model
- inference-only use, no fine-tuning
- HotpotQA in the `distractor` setting
- a single-agent architecture for clean traceability
- retrieval-backed answering with explicit evidence tags
- KL-divergence ablation as the central research contribution
- an explainability dashboard for inspecting answers and evidence

### 2.2 What the current repository actually implements

The repository preserves the same overall research direction, but some implementation details differ for local reliability:

- dataset: HotpotQA `distractor` is fully implemented and is the active benchmark
- architecture: still single-agent
- answering backend: the default local backend is `mlx` using `Qwen/Qwen2.5-3B-Instruct`
- retrieval backend: defaults to dense `sentence-transformers/all-MiniLM-L6-v2`
- ablation: the local implementation uses an answer/citation-change influence proxy instead of true token-level KL divergence when MLX does not expose token probabilities
- dashboard: implemented in Streamlit with export and inspection flows

### 2.3 Why this matters

When describing the project, it is accurate to say:

- the project is built to study explainability and resource influence in multi-hop QA
- the proposal targeted KL-based influence analysis
- the current local implementation operationalizes that idea with a faithful proxy under MLX constraints

It is not accurate to say:

- the current local code always runs a true token-level KL divergence engine
- the final shipped implementation is strictly the same as the proposal's "8B on L4 GPU" setup

The right framing is:

- proposal target: 7B to 8B open-weight model on cloud GPU
- implemented local dev path: stable Apple Silicon MLX pipeline using a 3B instruct model, with the rest of the explainability pipeline intact

---

## 3. What the system does end to end

At the highest level, ProvenAI runs through seven phases:

1. Normalize raw HotpotQA cache artifacts into project-owned JSONL files.
2. Build a canonical retrieval corpus and FAISS index.
3. Retrieve documents and generate a citation-aware answer.
4. Audit citations against supporting facts and compute fidelity metrics.
5. Remove retrieved documents one at a time and measure answer influence.
6. Run batch evaluation across many examples and aggregate metrics.
7. Present everything through a dashboard and exportable reports.

The most important design idea is that every major phase produces saved artifacts, so the system is inspectable and reproducible instead of being a black-box interactive app.

---

## 4. Repository map

### 4.1 Top-level files and folders

- `README.md`
  High-level usage instructions and phase-by-phase commands.

- `Proposal.pdf`
  Original proposal artifact.

- `Master Project Document (The _Live_ Doc).docx`
  Expanded planning/progress document, including infrastructure and progress notes.

- `improvements.md`
  Post-implementation improvement plan that drove much of the backend, scaling, and UI work.

- `configs/project.yaml`
  Central runtime configuration.

- `docs/`
  Internal documentation, including the implementation plan, data audit, and now this handbook/report brief.

- `data/`
  Raw, processed, and indexed project data.

- `reports/`
  Saved outputs from phases 3 through 6.

- `scripts/`
  Thin launch scripts for preparation, indexing, verification, auditing, ablation, evaluation, and UI apps.

- `src/provenai/`
  Main Python package.

- `tests/`
  Regression and unit tests across phases.

### 4.2 Main Python package structure

- `src/provenai/data/`
  Dataset discovery, Arrow loading, normalization, and Phase 1 verification.

- `src/provenai/retrieval/`
  Corpus canonicalization, SQLite projection, embeddings, FAISS indexing, diagnostics, and query-time search.

- `src/provenai/models/`
  Answer generation backends and model-output parsing/repair logic.

- `src/provenai/pipelines/`
  Prompt construction, context selection, experiment wrappers, and Phase 3 verification.

- `src/provenai/attribution/`
  Citation parsing and citation-faithfulness auditing.

- `src/provenai/ablation/`
  Influence scoring and verdict assignment for leave-one-out ablation.

- `src/provenai/evaluation/`
  Phase 6 experiment loops, aggregate metrics, and verification.

- `src/provenai/apps/`
  Streamlit UI, Gradio app, and helpers for loading report data.

- `src/provenai/config/`
  Configuration loading and runtime override logic.

- `src/provenai/utils/`
  Shared environment and I/O helpers.

---

## 5. Data model and artifact model

### 5.1 Raw data

The raw dataset already exists under:

- `data/raw/fullwiki-2/...`

Although the directory name references `fullwiki-2`, the actual nested metadata includes both `fullwiki` and `distractor` cache organization. The implementation standardizes on the `distractor` variant.

### 5.2 Processed data outputs

Phase 1 produces:

- `data/processed/hotpotqa_distractor_train_examples.jsonl`
- `data/processed/hotpotqa_distractor_train_evidence.jsonl`
- `data/processed/hotpotqa_distractor_validation_examples.jsonl`
- `data/processed/hotpotqa_distractor_validation_evidence.jsonl`
- `data/processed/hotpotqa_distractor_dev_small.jsonl`
- `data/processed/manifest.json`

### 5.3 Retrieval artifacts

Phase 2 produces, per embedding backend:

- corpus JSONL
- embeddings matrix
- FAISS index
- metadata JSON
- diagnostics JSON
- SQLite projection of the canonical corpus

For example:

- `data/index/hotpotqa_distractor_sentence_transformers_corpus.jsonl`
- `data/index/hotpotqa_distractor_sentence_transformers_corpus.sqlite`
- `data/index/hotpotqa_distractor_sentence_transformers_embeddings.npy`
- `data/index/hotpotqa_distractor_sentence_transformers.faiss`
- `data/index/hotpotqa_distractor_sentence_transformers_metadata.json`
- `data/index/hotpotqa_distractor_sentence_transformers_diagnostics.json`

### 5.4 Report artifacts

Later phases persist outputs under:

- `reports/phase3/`
- `reports/phase4/`
- `reports/phase5/`
- `reports/phase6/`

These are the ground-truth artifacts for reporting and debugging. The UI reads from the same structures the pipeline writes.

---

## 6. Configuration system

All primary settings live in `configs/project.yaml`.

The configuration covers:

- dataset variant and paths
- retrieval backend, index splits, top-k, batch size, FAISS metric
- inference backend, model IDs, generation settings, prompt template
- ablation thresholds and batching
- evaluation split, limit, semantic thresholds, and ablation inclusion

`src/provenai/config/settings.py` provides:

- `load_settings(...)`
  loads YAML config

- `apply_runtime_overrides(...)`
  deep-copies settings and merges temporary UI or CLI overrides without mutating the base YAML

This override mechanism is important because the Streamlit app can now change retrieval depth, embedding backend, model ID, index size, and KL threshold at runtime.

---

## 7. Phase-by-phase architecture

## Phase 1: Data normalization

### Goal

Turn the raw HotpotQA cache into stable project-owned processed files.

### Main files

- `src/provenai/data/prepare.py`
- `src/provenai/data/hotpotqa.py`
- `src/provenai/data/verify.py`
- `scripts/prepare_hotpotqa.py`
- `scripts/verify_phase1.py`

### What happens

1. The code locates the right HotpotQA cache artifacts for the chosen variant.
2. It reads Arrow files with `pyarrow`.
3. It normalizes each example into a stable schema:
   - `example_id`
   - `question`
   - `answer`
   - `supporting_facts`
   - `supporting_fact_titles`
   - `evidence_documents`
   - metadata like split, level, type, and document count
4. It flattens evidence documents for retrieval.
5. It creates a deterministic `dev_small` subset.
6. It writes a reproducibility manifest.

### Why it matters

This is the foundation for the rest of the project. Without Phase 1, everything else depends on unstable cache internals.

---

## Phase 2: Retrieval and indexing

### Goal

Create a searchable evidence layer that can support answer generation and evaluation.

### Main files

- `src/provenai/retrieval/corpus.py`
- `src/provenai/retrieval/embeddings.py`
- `src/provenai/retrieval/indexing.py`
- `src/provenai/retrieval/search.py`
- `src/provenai/retrieval/diagnostics.py`
- `src/provenai/retrieval/build_index.py`
- `src/provenai/retrieval/verify.py`
- `scripts/build_faiss_index.py`
- `scripts/verify_phase2.py`

### What happens

1. Processed evidence rows from the configured splits are loaded.
2. Duplicate documents are canonicalized by title/text fingerprint.
3. Each canonical row stores:
   - `corpus_id`
   - `title`
   - `text`
   - `sentence_count`
   - `supporting_fact_hits`
   - `source_splits`
   - `source_example_ids`
   - `source_doc_ids`
4. Embeddings are generated.
5. A FAISS index is built with inner-product similarity.
6. The corpus is also saved into SQLite so query-time retrieval does not require loading the entire JSONL into memory.
7. Diagnostics optionally compute supporting-fact title recall on a development subset.

### Retrieval backends

There are two embedding backends:

- `hashing`
  deterministic local baseline using scikit-learn hashing

- `sentence_transformers`
  dense retrieval implemented with plain `transformers` mean pooling over `sentence-transformers/all-MiniLM-L6-v2`

### Query-time search

`src/provenai/retrieval/search.py` does hybrid retrieval:

- dense FAISS candidates
- exact title matches from SQLite
- lexical matches from SQLite FTS or title fallback

The results are merged into a reranked top-k set. This is important because it helps with question types where titles are explicit clues.

### Scaling-related implementation choices

The retrieval layer was upgraded beyond the initial plan to support scale:

- dense embeddings replaced the early hashing-only path
- SQLite projection avoids loading the whole corpus in the UI
- query-time assets are cached
- build-time progress logging is implemented
- existing full indexes can be finalized without recomputing embeddings

---

## Phase 3: Question answering and citation-aware generation

### Goal

Generate a final answer using retrieved evidence and structure the output for later analysis.

### Main files

- `src/provenai/pipelines/context_builder.py`
- `src/provenai/pipelines/prompting.py`
- `src/provenai/pipelines/run_experiment.py`
- `src/provenai/pipelines/verify.py`
- `src/provenai/models/llm.py`
- `prompts/qa_citation_prompt.txt`
- `scripts/run_experiment.py`
- `scripts/verify_phase3.py`

### Retrieval modes

The pipeline can use:

- `example_context`
  uses the current HotpotQA example's own evidence documents

- `index_search`
  retrieves from the built FAISS index

Open-query runs always force index search.

### Answer backends

`src/provenai/models/llm.py` supports:

- `oracle_cited`
  returns the gold answer with supporting citations

- `extractive_baseline`
  builds a simple answer from top retrieved document sentences

- `transformers`
  Hugging Face causal LM backend

- `mlx`
  Apple Silicon local inference backend, currently the default local path

### Prompt contract

The prompt requires three structured sections:

- `Final Answer:`
- `Evidence Summary:`
- `Reasoning Chain:`

The project deliberately asks for the final answer first so short or truncated generations are less likely to lose the actual answer.

### Parser robustness

The model parser has been hardened to deal with real-world output issues:

- markdown-styled labels
- sections in unexpected order
- missing final-answer labels
- explanation text accidentally placed in the answer field
- missing citations on the final answer line even when reasoning used citations

The pipeline now repairs malformed outputs and can backfill citations from reasoning/evidence sections when necessary.

### Output

A Phase 3 report includes:

- question
- gold answer if available
- backend
- model name if available
- reasoning chain
- final answer
- citations
- evidence summary
- retrieved documents
- prompt
- runtime overrides
- optional raw model output

---

## Phase 4: Attribution fidelity and citation audit

### Goal

Measure whether the cited evidence matches the expected supporting facts.

### Main files

- `src/provenai/attribution/citations.py`
- `src/provenai/attribution/citation_audit.py`
- `src/provenai/attribution/run_audit.py`
- `src/provenai/attribution/verify.py`
- `scripts/run_attribution_audit.py`
- `scripts/verify_phase4.py`

### How scoring works

The audit compares cited tags against retrieved documents, then maps cited document titles to HotpotQA supporting-fact titles using:

- exact normalized title matching
- semantic title matching via token-set Jaccard similarity

### Key metrics

- exact precision / recall / F1
- semantic precision / recall / F1
- fidelity score
  this is the selected primary score and uses semantic or exact attribution based on config

### Verdicts

- `faithful`
  no unsupported citations and no missed supporting titles

- `mixed`
  both unsupported citations and missed supporting titles

- `over-cited`
  unsupported citations present

- `under-cited`
  supporting titles were missed even though unsupported citations were not present

### Important implementation note

This audit measures alignment to HotpotQA supporting facts, not universal truth. A model can produce a correct answer and still receive a low fidelity score if it cites incomplete or different evidence.

---

## Phase 5: Influence analysis / ablation engine

### Goal

Estimate which retrieved documents truly influenced the answer.

### Main files

- `src/provenai/ablation/engine.py`
- `src/provenai/ablation/verify.py`
- `scripts/run_ablation.py`
- `scripts/verify_phase5.py`

### Current local method

The proposal wanted token-level KL divergence between full-context and ablated runs.

The current local implementation uses an influence proxy because the MLX path does not expose token probabilities in a way the pipeline can use cleanly. The proxy combines:

- answer shift
  based on Jaccard similarity between full and ablated answers

- citation shift
  based on overlap between full and ablated citation sets

The default formula is:

- `0.8 * answer_shift + 0.2 * citation_shift`

### Verdict classes

Each document is classified as:

- `Used`
  cited and high influence

- `Hallucinated`
  cited and low influence

- `Uncited-Influential`
  not cited but high influence

- `Low-Influence`
  not cited and low influence

### Scaling improvements

The engine is no longer only a strict serial loop. It now supports:

- batch execution
- configurable worker counts
- progress reporting

For MLX on local Mac hardware, worker count is intentionally kept conservative for stability.

---

## Phase 6: Evaluation and experiment management

### Goal

Run the pipeline at scale and aggregate metrics over many examples.

### Main files

- `src/provenai/evaluation/runner.py`
- `src/provenai/evaluation/metrics.py`
- `src/provenai/evaluation/verify.py`
- `scripts/run_evaluation.py`
- `scripts/verify_phase6.py`

### What evaluation does

For each example:

1. Run Phase 3 answer generation.
2. Run Phase 4 citation audit.
3. Optionally run Phase 5 ablation.
4. Score answer correctness.
5. Save per-example and aggregate structures.

### Aggregate metrics

- `answer_accuracy`
- `mean_fidelity_score`
- `mean_exact_f1`
- `mean_semantic_f1`
- `mean_influence_proxy_score`
- `verdict_counts`

### Current stored full evaluation

The latest full evaluation artifact in the repo currently reports:

- examples: 7405
- answer accuracy: 0.5353
- mean fidelity score: 0.7155
- mean exact F1: 0.7155
- mean semantic F1: 0.7155

These numbers come from:

- `reports/phase6/latest_evaluation.json`

### Important caveat

By default, evaluation does not run ablation inside every Phase 6 example because that would be too slow and memory-heavy for local MLX usage. So aggregate influence metrics may remain zero unless explicitly enabled.

---

## Phase 7: Applications and dashboard

### Goal

Expose the explainability pipeline through interactive inspection tools.

### Main files

- `src/provenai/apps/streamlit_app.py`
- `src/provenai/apps/gradio_app.py`
- `src/provenai/apps/report_data.py`
- `scripts/launch_dashboard.py`
- `scripts/launch_gradio.py`

### Streamlit app capabilities

The Streamlit app now supports:

- example mode and open-question mode
- runtime model override
- runtime top-k override
- runtime KL threshold override
- runtime embedder selection
- runtime index-size selection
- build/rebuild index from the sidebar
- answer, explanation, and reasoning-chain sections
- citation pills
- source previews and all-doc views
- influence visualization
- evidence chain tab
- export tab for report artifacts and prompt/raw model output

### UI organization

The main navigation tabs are:

- `SOURCES`
- `ALL DOCS`
- `INFLUENCE`
- `EVIDENCE CHAIN`
- `EXPORT`

### Gradio app

The Gradio app is lighter-weight and focuses more on loading the latest saved reports rather than being the main research surface.

---

## 8. Most important files by role

If you want to understand the project quickly, read these in roughly this order:

1. `README.md`
2. `configs/project.yaml`
3. `docs/IMPLEMENTATION_PLAN.md`
4. `src/provenai/data/hotpotqa.py`
5. `src/provenai/retrieval/indexing.py`
6. `src/provenai/retrieval/search.py`
7. `src/provenai/models/llm.py`
8. `src/provenai/attribution/citation_audit.py`
9. `src/provenai/ablation/engine.py`
10. `src/provenai/evaluation/runner.py`
11. `src/provenai/apps/streamlit_app.py`

---

## 9. Core commands

All commands should be run from the repository root after activating the environment.

### Tests

```bash
PYTHONPATH=src pytest -q
```

### Phase 1

```bash
PYTHONPATH=src python scripts/prepare_hotpotqa.py
PYTHONPATH=src python scripts/verify_phase1.py
```

### Phase 2

```bash
PYTHONPATH=src python scripts/build_faiss_index.py
PYTHONPATH=src python scripts/verify_phase2.py
```

### Phase 3

```bash
PYTHONPATH=src python scripts/run_experiment.py
PYTHONPATH=src python scripts/verify_phase3.py
```

### Phase 4

```bash
PYTHONPATH=src python scripts/run_attribution_audit.py
PYTHONPATH=src python scripts/verify_phase4.py
```

### Phase 5

```bash
PYTHONPATH=src python scripts/run_ablation.py
PYTHONPATH=src python scripts/verify_phase5.py
```

### Phase 6

```bash
PYTHONPATH=src python scripts/run_evaluation.py
PYTHONPATH=src python scripts/verify_phase6.py
```

### Phase 7

```bash
PYTHONPATH=src python scripts/launch_dashboard.py
```

---

## 10. Tests and quality coverage

The repository has tests spanning:

- Phase 1 data preparation
- Phase 2 retrieval and indexing
- Phase 3 parsing, runtime overrides, and answer generation helpers
- Phase 4 attribution metrics
- Phase 5 ablation engine
- Phase 6 evaluation logic
- Phase 7 UI helper behavior

Representative files:

- `tests/test_hotpotqa_prepare.py`
- `tests/test_retrieval_phase2.py`
- `tests/test_phase3_pipeline.py`
- `tests/test_phase4_attribution.py`
- `tests/test_phase5_ablation.py`
- `tests/test_phase6_evaluation.py`
- `tests/test_phase7_polish.py`

This matters because many of the trickiest behaviors in the project are not just algorithmic, but interface-boundary problems:

- parser robustness
- citation extraction
- runtime config merging
- retrieval asset handling
- UI helper rendering

---

## 11. Current strengths

- End-to-end pipeline exists and runs locally.
- Data preparation is reproducible.
- Retrieval supports dense embeddings and a full index.
- Open-question search is implemented.
- Citation auditing and fidelity scoring are implemented.
- Influence analysis and verdict assignment are implemented.
- Full-split evaluation over 7,405 examples has already been run.
- Streamlit inspection UI is polished and feature-rich.
- Reports are persisted as JSON for reproducibility.

---

## 12. Current limitations and honest caveats

These are important for both engineering honesty and final reporting.

### 12.1 Influence score is a proxy on local MLX

The proposal emphasizes token-level KL divergence. The current local implementation uses an influence proxy based on answer and citation change. This is the biggest methodological caveat.

### 12.2 Local model differs from proposal target

The proposal discussed an 8B open-weight model on cloud GPU. The local implementation defaults to `Qwen/Qwen2.5-3B-Instruct` via MLX for stability on a Mac. This is a practical engineering choice, not a conceptual shift in project goals.

### 12.3 Citation fidelity is title-based

Semantic title matching improves over exact string matching, but the audit still fundamentally uses HotpotQA supporting-fact titles as the target reference signal.

### 12.4 Answer accuracy is still model-sensitive

The system can retrieve relevant evidence and still answer incorrectly if the generation backend chooses the wrong entity or fails to synthesize multi-hop reasoning correctly.

### 12.5 Full evaluation and interactive quality can diverge

Batch reports reflect saved experiment settings. The live dashboard reflects current runtime overrides and the current built index. If the index or sidebar settings change, interactive results may differ from saved evaluation outputs.

---

## 13. Practical debugging guide

### If retrieval looks wrong

Check:

- `configs/project.yaml`
- `data/index/*_metadata.json`
- `data/index/*_diagnostics.json`
- whether the built index size matches the UI target
- whether the active backend is `hashing` or `sentence_transformers`

### If answer formatting looks wrong

Check:

- `prompts/qa_citation_prompt.txt`
- `src/provenai/models/llm.py`
- `raw_model_output` in exported artifacts

### If fidelity is zero unexpectedly

Check whether the final answer actually contains inline citations. Phase 4 audits the final answer's citations, not just citations mentioned in the reasoning chain.

### If source cards are missing in the UI

That usually means `phase3["citations"]` is empty or unsupported, so the UI has no cited documents to highlight.

### If evaluation metrics look stale

Check the current report under:

- `reports/phase6/latest_evaluation.json`

and compare it to the runtime settings used in the dashboard.

---

## 14. Recommended mental model for the system

The cleanest way to think about ProvenAI is:

- HotpotQA provides the questions, answers, supporting facts, and candidate evidence.
- Retrieval decides which resources the model can see.
- The LLM produces a structured answer plus citations.
- Attribution audit asks whether the cited resources align with the labelled supporting facts.
- Ablation asks whether the retrieved resources actually mattered.
- Evaluation aggregates all of this.
- The dashboard lets a human inspect every layer of the stack.

In short:

**ProvenAI is not just a QA system. It is a QA system plus an evidence accountability layer.**

---

## 15. Where to go next

Depending on your goal:

- If you want to run the system: start with `README.md`.
- If you want to understand evaluation logic: read `src/provenai/evaluation/runner.py`.
- If you want to understand explainability logic: read `src/provenai/attribution/citation_audit.py` and `src/provenai/ablation/engine.py`.
- If you want to improve answer quality: focus on `src/provenai/models/llm.py`, retrieval quality, and prompt design.
- If you want to improve UX: focus on `src/provenai/apps/streamlit_app.py`.
- If you want to write the final project report: read `docs/FINAL_REPORT_BRIEF.md` next.
