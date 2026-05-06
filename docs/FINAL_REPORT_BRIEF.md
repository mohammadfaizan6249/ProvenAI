# Final Report Brief for ProvenAI

## Purpose of this document

This file is the "write the final report correctly" brief.

Use it when you want to generate the final academic project report, thesis chapter draft, capstone report, or polished final submission from the repository.

It is designed to prevent two common mistakes:

1. Over-claiming what the current code does.
2. Writing a report that reflects the original proposal but not the implemented system.

This document was prepared after reviewing:

- `Proposal.pdf`
- `Master Project Document (The _Live_ Doc).docx`
- `docs/IMPLEMENTATION_PLAN.md`
- `README.md`
- current code and current saved report artifacts

---

## 1. Proposal review summary

The original proposal was centered on:

- an explainable multi-hop QA system
- single-agent architecture
- HotpotQA `distractor`
- open-weight 7B to 8B model
- inference-only experiments
- explicit citation-aware answering
- KL-divergence ablation as the core contribution
- a dashboard for explainability and evidence inspection

These ideas still define the project.

However, the implemented repository has practical deviations that the final report must acknowledge honestly.

---

## 2. Non-negotiable truth constraints for the final report

These are the most important rules.

### You may say

- The project implements an explainable QA pipeline over HotpotQA.
- The system retrieves evidence, generates citation-aware answers, audits citation fidelity, and performs influence analysis through leave-one-out ablation.
- The project is single-agent and research-oriented.
- The current local system supports both dataset examples and open-ended questions.
- The project includes a Streamlit dashboard for interactive inspection.

### You must qualify carefully

- The proposal targeted token-level KL divergence.
- The local implementation currently uses an influence proxy when running on MLX because token probabilities are not exposed in this pipeline.
- The proposal discussed an 8B model and cloud GPU setup.
- The current local default implementation uses `Qwen/Qwen2.5-3B-Instruct` via MLX on Apple Silicon for stability.

### You should not say without qualification

- "The final system computes true KL divergence for every ablation run."
- "The final deployed implementation is exactly the proposal's 8B-on-L4 setup."
- "High fidelity always implies high answer correctness."
- "The citation audit proves truthfulness."

---

## 3. Proposal vs implementation alignment table

Use this table directly or adapt it into the report.

| Proposal item | Intended meaning | Current implementation status | How to write it honestly |
| --- | --- | --- | --- |
| 7B to 8B open-weight LLM | local/controlled inference without proprietary API dependence | Partially aligned | State that the proposal targeted 7B to 8B models, while the current local implementation defaults to `Qwen/Qwen2.5-3B-Instruct` through MLX for reliability on Apple Silicon. |
| Single-agent architecture | isolate resource influence clearly | Fully aligned | Say the implemented system remains single-agent. |
| HotpotQA distractor | benchmark for multi-hop explainable QA | Fully aligned | Say the implemented pipeline standardizes on HotpotQA `distractor`. |
| Citation-aware answering | answer plus explicit evidence tags | Fully aligned | Say this is implemented in Phase 3. |
| KL-divergence ablation | measure influence by removing documents | Partially aligned | Say the design follows the KL-ablation idea, but the current local implementation uses an answer/citation-change influence proxy under MLX constraints. |
| Explainability dashboard | inspect answer, sources, and influence | Fully aligned | Say the Streamlit app implements this. |

---

## 4. Current project snapshot you can report

As of the current repository state:

### Pipeline status

- Phase 1: implemented
- Phase 2: implemented
- Phase 3: implemented
- Phase 4: implemented
- Phase 5: implemented
- Phase 6: implemented
- Phase 7: implemented

### Current full evaluation artifact

From `reports/phase6/latest_evaluation.json`:

- examples: 7405
- answer_accuracy: 0.5353
- mean_fidelity_score: 0.7155
- mean_exact_f1: 0.7155
- mean_semantic_f1: 0.7155
- mean_influence_proxy_score: 0.0000

Important note:

- `mean_influence_proxy_score` is zero in that saved run because ablation was not included in the evaluation batch by default.

### Current sample latest report artifacts

From the latest saved single-example artifacts:

- Phase 3 backend: `mlx`
- model: `Qwen/Qwen2.5-3B-Instruct`
- example: `Were Scott Derrickson and Ed Wood of the same nationality?`
- latest Phase 4 verdict: `faithful`
- latest Phase 5 summary:
  - documents tested: 10
  - Used: 1
  - Hallucinated: 1
  - Uncited-Influential: 7
  - Low-Influence: 1
  - mean influence proxy score: 0.97

These values come from:

- `reports/phase3/latest_report.json`
- `reports/phase4/latest_audit.json`
- `reports/phase5/latest_ablation.json`
- `reports/phase6/latest_evaluation.json`

---

## 5. Report structure I recommend

Use the final report in roughly this order:

1. Title and abstract
2. Problem statement and motivation
3. Proposal-aligned research goals
4. System design and architecture
5. Dataset and preprocessing
6. Retrieval and indexing
7. Citation-aware generation
8. Attribution fidelity auditing
9. Influence analysis / ablation methodology
10. Implementation details and infrastructure
11. Evaluation setup
12. Results
13. Dashboard and explainability interface
14. Limitations
15. Future work
16. Conclusion

---

## 6. Section-by-section guidance

## 6.1 Abstract

The abstract should say:

- the project studies explainability in multi-hop QA
- it uses HotpotQA and retrieval-backed answering
- it audits both citations and influence
- it introduces or operationalizes ablation-based influence analysis
- it provides an interactive dashboard for inspection

Keep it short and truthful. Mention the influence proxy if you reference ablation strongly.

## 6.2 Introduction / motivation

Focus on:

- LLM answers are often fluent but poorly attributable
- citations alone are not enough
- a model can cite a source without truly using it
- a model can use a source without citing it
- this motivates separate citation auditing and influence analysis

## 6.3 Research objective

Good framing:

"The project investigates how to make multi-hop QA outputs more transparent by jointly analyzing retrieved evidence, explicit citations, and the effect of removing individual resources on the model's output."

## 6.4 System design

Describe the system as a seven-phase pipeline:

- data normalization
- retrieval indexing
- answer generation
- citation audit
- influence analysis
- evaluation
- dashboard

This is one of the strongest structural features of the repo.

## 6.5 Dataset and preprocessing

Write that:

- the benchmark is HotpotQA in the `distractor` setting
- raw Hugging Face Arrow cache artifacts are normalized into project-owned JSONL files
- processed outputs include examples, evidence rows, `dev_small`, and a manifest

Mention key fields:

- question
- answer
- supporting facts
- evidence documents

## 6.6 Retrieval and indexing

Explain that:

- evidence documents are flattened and canonicalized
- duplicate title/text combinations are collapsed into a canonical corpus
- dense embeddings are generated using `sentence-transformers/all-MiniLM-L6-v2`
- FAISS provides vector search
- SQLite provides a row-indexed corpus projection for scalable lookup
- hybrid retrieval combines dense search with lexical and title-based recovery

This is a strong technical section because the scaling work is already implemented.

## 6.7 Citation-aware generation

Describe:

- prompt template with structured sections
- answer backends
- final answer, evidence summary, reasoning chain
- inline citation tags like `[R0]`
- parser repair logic for malformed outputs

If you mention model choice, be explicit:

- proposal target: 7B to 8B open-weight model
- current local default: MLX + Qwen 2.5 3B instruct model

## 6.8 Attribution auditing

Describe:

- exact and semantic title-based matching
- citation extraction
- unsupported citations
- missed supporting titles
- fidelity score
- verdicts: faithful, mixed, over-cited, under-cited

Important interpretation sentence:

"Fidelity in this project measures alignment between cited retrieved resources and HotpotQA supporting facts, not absolute truthfulness."

## 6.9 Influence analysis

Write this carefully.

Recommended wording:

"The original research design proposed token-level KL divergence between full-context and ablated runs. In the current local MLX implementation, the system uses a practical influence proxy based on answer and citation change when a retrieved document is removed."

Then explain:

- one retrieved resource is removed at a time
- the model is rerun
- answer shift and citation shift are measured
- verdicts are assigned:
  - Used
  - Hallucinated
  - Uncited-Influential
  - Low-Influence

Do not oversell this as true KL unless you have run a different backend that actually exposes token-level probabilities and have documented that separately.

## 6.10 Implementation and infrastructure

This section should reconcile proposal and repo honestly.

Suggested wording:

- proposal target: single L4 GPU and 7B to 8B open-weight inference
- implemented local path: Apple Silicon MLX backend for stable development
- project remains inference-only
- no fine-tuning is performed

You can also mention:

- Python package layout under `src/provenai/`
- YAML configuration
- JSON report persistence
- test coverage across phases

## 6.11 Evaluation

Describe:

- full validation-split evaluation support
- answer accuracy
- fidelity metrics
- influence metrics when ablation is enabled

Use the saved aggregate numbers from `reports/phase6/latest_evaluation.json`.

Recommended interpretation:

- answer accuracy is moderate
- fidelity is materially higher than zero, meaning citations often align with supporting facts
- answer quality and attribution quality are related but not identical

## 6.12 Results

This section should include both:

- aggregate results
- one or two detailed qualitative case studies

### Aggregate table

Use the current Phase 6 aggregate metrics.

### Qualitative case study

Use:

- `reports/phase3/latest_report.json`
- `reports/phase4/latest_audit.json`
- `reports/phase5/latest_ablation.json`

This lets you show:

- question
- final answer
- cited docs
- fidelity verdict
- influence verdict distribution

## 6.13 Dashboard

Describe the Streamlit app as the interpretability surface for the project.

Mention features like:

- open question mode
- runtime controls
- answer / explanation / reasoning views
- citation pills
- source previews
- influence visualization
- exportable JSON artifacts

## 6.14 Limitations

Do not skip this section. It is one of the most important parts of an honest report.

Include:

- true KL divergence is not available in the local MLX path
- model size differs from the proposal's preferred 8B setup
- attribution audit is title-based rather than fully semantic over content
- answer correctness can still fail even when retrieval is reasonable
- ablation remains computationally expensive at scale

## 6.15 Future work

Good future-work items:

- run a probability-exposing backend to restore true KL divergence
- compare 3B local vs 7B/8B cloud model variants
- strengthen semantic attribution beyond title matching
- extend to multi-agent workflows
- support real-time streaming ablation updates
- benchmark on additional QA datasets

---

## 7. Files to cite when writing the report

Use these as evidence sources for the final write-up:

### Proposal and planning

- `Proposal.pdf`
- `Master Project Document (The _Live_ Doc).docx`
- `docs/IMPLEMENTATION_PLAN.md`
- `docs/DATA_AUDIT.md`
- `improvements.md`

### System description

- `README.md`
- `configs/project.yaml`
- `src/provenai/data/hotpotqa.py`
- `src/provenai/retrieval/indexing.py`
- `src/provenai/retrieval/search.py`
- `src/provenai/models/llm.py`
- `src/provenai/attribution/citation_audit.py`
- `src/provenai/ablation/engine.py`
- `src/provenai/evaluation/runner.py`
- `src/provenai/apps/streamlit_app.py`

### Results and figures

- `reports/phase3/latest_report.json`
- `reports/phase4/latest_audit.json`
- `reports/phase5/latest_ablation.json`
- `reports/phase6/latest_evaluation.json`

---

## 8. Figures and tables I recommend including

### Figures

1. System architecture diagram
   Data -> retrieval -> answer generation -> citation audit -> ablation -> evaluation -> dashboard

2. Dashboard screenshot
   Use the Streamlit interface showing question, final answer, citations, and influence tabs.

3. Influence classification example
   A simple diagram/table showing one example across Used / Hallucinated / Uncited-Influential / Low-Influence.

### Tables

1. Proposal vs implementation table
2. Repository phase mapping table
3. Aggregate evaluation results
4. One detailed case-study table with retrieved docs, citations, fidelity, and influence verdicts

---

## 9. Ready-to-use final report prompt

If you want to use another LLM to draft the final report, give it this prompt and provide the referenced files.

```text
Write a formal final project report for the ProvenAI repository.

Use the repository materials as the source of truth:
- Proposal.pdf
- Master Project Document (The _Live_ Doc).docx
- docs/IMPLEMENTATION_PLAN.md
- README.md
- configs/project.yaml
- src/provenai/data/hotpotqa.py
- src/provenai/retrieval/indexing.py
- src/provenai/retrieval/search.py
- src/provenai/models/llm.py
- src/provenai/attribution/citation_audit.py
- src/provenai/ablation/engine.py
- src/provenai/evaluation/runner.py
- src/provenai/apps/streamlit_app.py
- reports/phase3/latest_report.json
- reports/phase4/latest_audit.json
- reports/phase5/latest_ablation.json
- reports/phase6/latest_evaluation.json

Important accuracy rules:
- Do not claim that the current local implementation always computes true token-level KL divergence. State that the local MLX implementation uses an answer/citation-change influence proxy for ablation.
- Do not claim that the final local implementation is exactly the original proposal's 8B-on-L4 setup. State that the proposal targeted that setup, while the implemented local default uses Qwen/Qwen2.5-3B-Instruct via MLX for stability.
- Treat fidelity as attribution alignment to HotpotQA supporting facts, not absolute truthfulness.
- Use the actual values from reports/phase6/latest_evaluation.json for aggregate metrics.

Structure the report with:
1. Abstract
2. Introduction
3. Research objective
4. System architecture
5. Dataset and preprocessing
6. Retrieval and indexing
7. Citation-aware generation
8. Attribution fidelity auditing
9. Influence analysis
10. Implementation and infrastructure
11. Evaluation setup
12. Results
13. Dashboard and explainability interface
14. Limitations
15. Future work
16. Conclusion

Use formal academic tone, be precise, and prefer honest caveats over overstated claims.
```

---

## 10. Final checklist before submitting the report

Before finalizing the report, verify all of the following:

- The reported aggregate metrics match `reports/phase6/latest_evaluation.json`.
- Any single-example case study matches the latest saved phase reports you cite.
- The report explicitly distinguishes proposal goals from implemented local constraints.
- The report does not overclaim true KL divergence if the evidence source is the current MLX pipeline.
- The report uses the term "influence proxy" where appropriate.
- The report names HotpotQA `distractor` correctly.
- The report describes the system as single-agent.
- The report includes both strengths and limitations.

---

## 11. Recommended final wording for the core claim

If you need one concise sentence that is both strong and honest, use this:

**ProvenAI is a single-agent explainable multi-hop QA system over HotpotQA that combines retrieval, citation-aware answering, attribution auditing, and ablation-based influence analysis to make model outputs more transparent and inspectable.**

That sentence is faithful to both the proposal and the implemented codebase.
