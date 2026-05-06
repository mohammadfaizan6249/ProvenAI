# ProvenAI Implementation Plan

## Executive summary

ProvenAI will be implemented as a research-grade, single-agent explainable QA system that answers HotpotQA questions, cites retrieved resources, and audits resource influence through KL-divergence ablation. The current repo already contains compatible HotpotQA raw artifacts, but the first implementation task is to normalize the `distractor` split into a reproducible local data format and build the full experiment stack around it.

## Proposal and master document review

The master project document is internally consistent on the main technical decisions:

- single-agent architecture for traceability
- 7B to 8B open-weight inference-only LLM
- HotpotQA as the core benchmark
- retrieval plus citation-aware answering
- KL-divergence ablation as the main research contribution
- dashboard-based explainability review

The strongest clarification needed before implementation is this:

- the document says the project evaluates on the `distractor` setting, but the repo currently contains raw cache artifacts organized under `fullwiki-2` with nested `distractor` metadata

This is not a blocker. It means we should standardize the project on `distractor` for the first thesis-ready pipeline and treat `fullwiki` as an optional extension track.

## Data readiness assessment

### What is already compatible

- HotpotQA schema supports multi-hop QA.
- Supporting facts are present for attribution and evaluation.
- Context titles and sentences are present for retrieval and evidence serialization.
- The dataset size is adequate for train and validation experiments.

### What should be added or extracted before deeper implementation

1. Extract `distractor` train and validation into `data/processed/` as stable JSONL or Parquet files.
2. Build a canonical evidence table with one row per document or sentence chunk, including question id links where needed.
3. Create a `dev_small` subset of 100 to 500 examples for rapid testing.
4. Add a dataset manifest that records exact split names, counts, and source paths.
5. If the research later needs open retrieval rather than retrieval only from provided contexts, download or snapshot the broader supporting corpus and document that separately.

## Target repository structure

```text
ProvenAI_Repo/
├── README.md
├── pyproject.toml
├── .env.example
├── configs/
│   └── project.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── index/
├── docs/
│   ├── DATA_AUDIT.md
│   └── IMPLEMENTATION_PLAN.md
├── notebooks/
├── prompts/
├── reports/
├── scripts/
│   ├── prepare_hotpotqa.py
│   ├── build_faiss_index.py
│   ├── run_experiment.py
│   └── launch_dashboard.py
├── src/
│   └── provenai/
│       ├── ablation/
│       ├── apps/
│       ├── attribution/
│       ├── config/
│       ├── data/
│       ├── evaluation/
│       ├── models/
│       ├── pipelines/
│       ├── retrieval/
│       └── utils/
└── tests/
```

## Core implementation principles

- Keep the first version single-agent and deterministic where possible.
- Separate experiment orchestration from reusable library code.
- Store every query run as a report artifact with answer, citations, retrieved docs, KL scores, and verdicts.
- Make evaluation reproducible by versioning data manifests and configuration files.
- Ship a Streamlit app first for thesis demos, then Gradio for simpler external sharing.

## Seven-phase action plan

## Phase 1: Data normalization and project bootstrap

Goal: turn the current raw cache into reliable project-owned inputs.

Action items:

- Convert the HotpotQA `distractor` split from Arrow cache to project-owned JSONL or Parquet.
- Build a canonical schema for examples, supporting facts, and evidence documents.
- Create `dev_small`, `validation`, and optional `demo_queries` subsets.
- Add a dataset manifest with counts and provenance.
- Finalize environment setup, dependencies, and config loading.

Deliverables:

- `data/processed/hotpotqa_distractor_*.jsonl`
- `data/processed/manifest.json`
- reproducible preparation script

## Phase 2: Retrieval corpus and FAISS indexing

Goal: create the evidence retrieval layer used by the QA pipeline.

Action items:

- Flatten HotpotQA context documents into retrieval records.
- Decide document-level versus sentence-level retrieval granularity.
- Generate embeddings for evidence chunks.
- Build and persist a FAISS index.
- Add retrieval diagnostics for top-k hit quality and supporting-fact recall.

Deliverables:

- evidence corpus table
- FAISS index files in `data/index/`
- retrieval evaluation notebook or report

## Phase 3: LLM inference and citation-aware answering

Goal: produce final answers with explicit evidence tags.

Action items:

- Implement prompt templates for multi-hop answering with resource tags.
- Wrap the chosen 8B model for local inference.
- Add structured output parsing for final answer, citations, and optional reasoning trace.
- Log prompt, retrieved docs, generation settings, and output metadata.
- Enforce answer formatting that maps citations to retrieved resource ids.

Deliverables:

- inference module
- prompt templates
- baseline answer generation pipeline

## Phase 4: Attribution fidelity and citation auditing

Goal: measure whether cited sources align with evidence and labels.

Action items:

- Implement citation extraction and normalization.
- Add baseline attribution checking using titles and tags.
- Improve fidelity scoring with semantic similarity rather than exact string matching.
- Compare cited resources against HotpotQA supporting facts.
- Produce per-query audit summaries for used, over-cited, and missing evidence.

Deliverables:

- attribution module
- semantic matching evaluation
- fidelity metrics report

## Phase 5: KL-divergence ablation engine

Goal: measure real resource influence and classify evidence behavior.

Action items:

- Re-run inference with each retrieved document removed.
- Capture token-level probabilities for full and ablated runs.
- Compute KL divergence and adaptive thresholds.
- Implement verdict assignment: `Used`, `Hallucinated`, `Uncited-Influential`, `Low-Influence`.
- Benchmark runtime and add early-stop or batching ideas for optimization.

Deliverables:

- ablation engine
- influence classification outputs
- runtime benchmark report

## Phase 6: Evaluation, reporting, and experiment management

Goal: make the system thesis-ready and reproducible.

Action items:

- Define evaluation metrics for answer accuracy, retrieval quality, attribution fidelity, and influence stability.
- Run experiments on `dev_small` and validation splits.
- Save run-level JSON reports and aggregate summaries.
- Add tests for parsing, scoring, and verdict logic.
- Prepare tables and figures for the thesis or final report.

Deliverables:

- experiment runner
- report generator
- regression tests

## Phase 7: Streamlit and Gradio deployment

Goal: expose the system through usable interactive demos.

Action items:

- Build a Streamlit dashboard for research inspection.
- Show final answer, retrieved documents, cited documents, KL scores, verdicts, and supporting facts.
- Add export of JSON reports and experiment summaries.
- Build a lightweight Gradio app for demo sharing.
- Package launch scripts and deployment notes for local machine and cloud GPU use.

Deliverables:

- `src/provenai/apps/streamlit_app.py`
- `src/provenai/apps/gradio_app.py`
- deployment checklist and demo workflow

## Immediate next steps

The best next implementation order is:

1. Finish data preparation for the `distractor` split.
2. Build the evidence corpus plus FAISS index.
3. Implement a thin end-to-end baseline before optimizing attribution.
4. Add KL ablation after the baseline answer path is stable.
5. Build the Streamlit dashboard once real reports exist.

## Risks and mitigations

- Arrow cache reproducibility risk: mitigate by exporting stable processed files.
- Attribution undercount from string matching: mitigate with semantic similarity scoring.
- Ablation runtime cost: mitigate with small dev subsets, batching, and selective ablation.
- Retrieval ambiguity between `distractor` and open-corpus `fullwiki`: mitigate by explicitly fixing scope in configs and reports.

## Definition of a solid first milestone

The project is ready for serious experimentation once the repo can do the following on a validation sample:

- load processed HotpotQA distractor examples
- retrieve top-k evidence
- generate an answer with citations
- compute attribution metrics
- run KL ablation for retrieved resources
- save a JSON report
- display the result in Streamlit

