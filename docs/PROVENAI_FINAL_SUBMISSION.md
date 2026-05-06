# ProvenAI

## Auditable Provenance and Resource Influence Analysis for Explainable Multi-Hop Question Answering

**Complete Project Report Draft**  
**Project:** ProvenAI  
**Prepared by:** `[Your Name]`  
**Program:** `[Your Degree Program]`  
**Institution:** `University of Arizona`  
**Department / School:** `Department of Information Science`  
**Email:** `[your-email@example.com]`  
**Date:** `April 2026`

---

## Abstract

Large language models can now answer complex multi-hop questions with impressive fluency, but fluency alone does not guarantee trustworthiness. In retrieval-augmented question answering systems, citations are often treated as evidence of transparency. In practice, however, citations do not fully reveal whether the cited material was genuinely used, whether uncited material materially influenced the answer, or whether the cited sources align with benchmark evidence. This gap motivates a stronger notion of explainability centered on provenance, attribution fidelity, and measurable resource influence, consistent with broader concerns in explainable NLP and rationale evaluation (DeYoung et al., 2020; Sydorova et al., 2019).

This report presents **ProvenAI**, a single-agent, research-oriented framework for explainable multi-hop question answering built around the HotpotQA distractor benchmark. ProvenAI implements a seven-phase pipeline: dataset normalization, retrieval corpus construction, citation-aware answer generation, attribution fidelity auditing, leave-one-resource-out influence analysis, batch evaluation, and interactive inspection. The system combines dense retrieval, explicit inline citations, support-fact-aware attribution scoring, persisted JSON report artifacts, MCP-based trace capture, and stable resource lineage for auditability.

The current implementation is designed to be both practical and methodologically honest. It supports local inference on Apple Silicon through MLX, uses `Qwen/Qwen2.5-3B-Instruct` as the default local answer-generation model, builds a canonical retrieval corpus of 509,300 unique evidence rows from 973,367 source rows, and evaluates performance over 7,405 validation examples. The latest saved aggregate evaluation reports answer accuracy of 0.5353 and mean attribution fidelity of 0.7155. In addition to citation auditing, ProvenAI includes ablation-based influence analysis that identifies whether retrieved resources were cited and influential, cited but weakly influential, uncited yet influential, or low influence overall. Under the current local MLX path, this phase uses an answer-and-citation change proxy rather than true token-level KL divergence, a distinction that is critical to preserve for academic accuracy.

The primary contribution of ProvenAI is not simply a citation-aware question answering pipeline, but an auditable framework that separates three often conflated concepts: answer correctness, citation faithfulness, and resource influence. By exposing all three as independently measurable layers, the project advances a more rigorous model of transparent retrieval-augmented generation and provides a defensible foundation for future research on provenance-aware large language model systems.

**Keywords:** Explainable AI, Multi-Hop Question Answering, Retrieval-Augmented Generation, Provenance, Attribution Fidelity, Citation Auditing, Influence Analysis, HotpotQA, MCP Tracing, Auditable LLM Systems

---

## Table of Contents

1. Introduction  
2. Background and Related Work  
3. Research Objectives and Problem Formulation  
4. System Architecture  
5. Data Foundation and Preprocessing  
6. Retrieval Corpus Construction and Indexing  
7. Citation-Aware Answer Generation  
8. Attribution Fidelity Auditing  
9. Resource Influence Analysis  
10. MCP Tracing, Resource Lineage, and Interactive Inspection  
11. Experimental Methodology  
12. Experimental Results  
13. Discussion  
14. Limitations  
15. Future Work  
16. Conclusion  
References  
Appendix A. Glossary of Core Terms  
Appendix B. Configuration Snapshot  

---

## 1. Introduction

### 1.1 Motivation

The recent success of large language models has intensified interest in retrieval-augmented question answering, especially for tasks that require combining evidence across multiple documents. Yet the usefulness of these systems in research, education, and high-accountability environments depends on more than answer fluency. Users need to know which resources were retrieved, which were cited, and which actually affected the model's response. These are not identical questions.

Many systems present citations as if citation alone resolves transparency. That assumption is too weak. A model may cite documents that are only loosely relevant. It may omit sources that shaped its answer. It may also produce a correct answer for the wrong reasons, or an incorrect answer that still cites appropriate documents. This problem is especially important in multi-hop question answering, where the final answer often requires linking evidence from more than one source.

### 1.2 Central Thesis

This report argues that explainability in retrieval-augmented question answering should be treated as a layered accountability problem. At minimum, a system should reveal:

- which evidence was made available to the model,
- which evidence was explicitly cited in the answer,
- whether those citations align with expected support,
- and whether the presence or absence of individual resources changes the output.

ProvenAI was built around this thesis. Rather than treating explanation as a post-hoc narrative, it persists structured artifacts at each stage of the pipeline and evaluates transparency with explicit metrics and traceable outputs.

### 1.3 Project Overview

ProvenAI is a single-agent explainable multi-hop question answering system centered on the HotpotQA distractor benchmark. The project standardizes raw dataset artifacts into reproducible local files, builds a searchable evidence corpus, retrieves top-k resources, generates structured citation-aware answers, audits citation fidelity against supporting facts, measures document influence through ablation, and exposes all of these outputs through an interactive Streamlit application. The project also integrates a local Model Context Protocol (MCP) server for retrieval-time trace capture and stable resource lineage.

### 1.4 Report Contributions

This report makes four contributions.

First, it presents the end-to-end architecture of the implemented ProvenAI system, not merely the original proposal.

Second, it clarifies the difference between proposal goals and current local implementation details, especially regarding ablation methodology and model deployment constraints.

Third, it reports concrete dataset, corpus, and evaluation metrics from the repository's current saved artifacts.

Fourth, it frames the project as an auditable provenance system, not only as a question answering model.

---

## 2. Background and Related Work

### 2.1 Multi-Hop Question Answering

Multi-hop question answering requires a system to connect information distributed across multiple documents or evidence spans. Unlike single-document fact lookup, multi-hop QA evaluates whether a model can synthesize intermediate facts into a final answer. This makes the setting especially valuable for explainability research because both evidence selection and evidence composition matter.

HotpotQA is a particularly appropriate benchmark for this purpose because it provides not only questions and answers, but also supporting facts and document context. These labels create a natural substrate for attribution analysis, citation evaluation, and evidence-centered diagnostics (Yang et al., 2018).

### 2.2 Retrieval-Augmented Generation

Retrieval-augmented generation systems aim to improve answer quality by grounding generation in retrieved documents rather than relying solely on parametric memory. This paradigm is attractive because it offers a pathway toward inspectable outputs: the model can, in principle, expose the documents that informed its answer. Dense retrieval and retrieval-augmented generation have become especially influential in this area through dual-encoder retrieval methods and non-parametric memory architectures (Karpukhin et al., 2020; Lewis et al., 2020).

However, retrieval alone does not guarantee accountability. Retrieval determines what the model can see, not what the model uses. A provenance-aware system therefore needs mechanisms to inspect both the retrieval layer and the generation layer.

### 2.3 Explainability in Language Model Systems

Explainability in language model systems has often relied on post-hoc techniques such as attention inspection, saliency approximations, rationale extraction, or natural-language justifications. These methods can be useful, but they do not necessarily provide stable or verifiable evidence of causally important resources. Prior work on rationales and interpretable question answering has repeatedly emphasized that explanation quality and model faithfulness are related but separable concerns (DeYoung et al., 2020; Sydorova et al., 2019).

For provenance-sensitive QA, stronger forms of interpretability are desirable. In particular, systems benefit from:

- explicit evidence identifiers,
- structured answer formatting,
- benchmark-aligned attribution metrics,
- and perturbation-based analysis of resource influence.

### 2.4 Citation-Based Transparency and Its Limits

Citation-based answering is a meaningful step beyond ungrounded generation, but citation is only a surface-level signal. A citation can be supported, unsupported, incomplete, redundant, or strategically placed after generation. It does not by itself guarantee that the cited resource materially influenced the output.

This motivates the central distinction in ProvenAI:

- citation fidelity asks whether cited resources align with expected supporting evidence,
- influence analysis asks whether removing a resource changes the answer,
- and answer correctness asks whether the final answer matches the benchmark target.

These three quantities are related but not interchangeable.

### 2.5 Ablation-Based Influence Analysis

Ablation offers a principled way to evaluate resource importance by rerunning the model after removing one document at a time. In the ideal case, token-level probability distributions can be compared between the full-context and ablated runs, allowing influence to be measured with KL divergence or related signal-shift metrics. In practice, local deployment constraints may make such measurements difficult. This motivation is compatible with rationale-faithfulness work that evaluates whether purported explanatory evidence actually affects model behavior (DeYoung et al., 2020).

ProvenAI adopts the ablation design goal from the proposal, while the current local implementation operationalizes it with an answer-and-citation change proxy under MLX constraints. This still preserves the core experimental intuition: if removing a document materially changes the output, that document likely mattered.

### 2.6 Provenance and Auditability

Recent AI system design increasingly emphasizes lineage, traceability, and auditability. In the context of QA, provenance includes not just the final cited resource titles, but the process by which retrieval, answer construction, and evidence references were assembled. ProvenAI extends the usual retrieval-augmented pipeline by treating provenance artifacts as first-class outputs. Through MCP tracing and stable resource identity, the system can connect answer tokens and citation tags back to concrete retrieval resources and trace events. In this sense, the project is closer to explainable, evidence-accountable QA than to citation-only retrieval augmentation.

### 2.7 Gap Analysis

The gap addressed by ProvenAI is therefore not the absence of citations in QA systems, but the absence of a unified framework that jointly measures:

- answer correctness,
- citation alignment to labelled supporting evidence,
- and document-level influence under ablation.

ProvenAI addresses that gap with a reproducible seven-phase pipeline and persistent artifacts that support both quantitative evaluation and qualitative inspection.

---

## 3. Research Objectives and Problem Formulation

### 3.1 Research Objective

The core research objective of ProvenAI is to investigate how multi-hop question answering outputs can be made more transparent by jointly analyzing retrieval provenance, explicit citations, attribution fidelity, and resource influence.

### 3.2 Research Questions

The project is organized around four practical research questions.

1. Can a retrieval-augmented question answering system produce structured answers with explicit evidence citations over a multi-hop benchmark?
2. Do the system's citations align with the supporting facts expected by the benchmark?
3. Can the system distinguish between cited resources and genuinely influential resources?
4. Can these transparency signals be exposed through reproducible artifacts and an auditable inspection interface?

### 3.3 Problem Formulation

Given a question `q`, a retrieval system selects a ranked set of evidence resources `R = {r1, r2, ..., rk}`. A language model then generates a final answer `a`, an evidence summary, and optional reasoning steps with inline citation tags referring to resources in `R`. The transparency problem is to determine:

- whether `a` is correct with respect to the benchmark answer,
- whether the cited resources correspond to expected supporting facts,
- and whether each resource `ri` materially influences the generated output.

### 3.4 Scope and Boundaries

The current project scope is intentionally focused.

- Benchmark: HotpotQA distractor setting.
- Architecture: single-agent, inference-only.
- Primary explainability mechanisms: citations, attribution audit, ablation, trace maps.
- Primary deployment path: local Apple Silicon MLX backend.
- Interactive interface: Streamlit dashboard, with a lighter Gradio app also present.

The system does not currently train or fine-tune models, does not claim universal truth verification, and does not yet restore the proposal's ideal token-level KL divergence under the local MLX execution path.

### 3.5 Conceptual Definitions

For clarity, the report uses the following definitions.

- **Provenance:** the chain connecting a final answer to the retrieved resources and trace events that made the answer possible.
- **Attribution fidelity:** the degree to which cited retrieved resources align with HotpotQA supporting-fact titles.
- **Influence:** the extent to which removing a resource changes the generated answer or its citation pattern.
- **Auditability:** the ability to inspect, replay, and evaluate these signals through persisted artifacts.

---

## 4. System Architecture

### 4.1 Architectural Summary

ProvenAI is implemented as a seven-phase pipeline:

1. Data normalization
2. Retrieval corpus construction and indexing
3. Citation-aware answer generation
4. Attribution fidelity auditing
5. Resource influence analysis
6. Batch evaluation
7. Interactive inspection

This phase-based organization is one of the strongest design features of the repository because it makes the system decomposable, testable, and reportable.

### 4.2 End-to-End Data Flow

```mermaid
flowchart TD
    A["Raw HotpotQA Arrow Cache"] --> B["Phase 1: Normalized JSONL + Manifest"]
    B --> C["Phase 2: Canonical Corpus + Embeddings + FAISS + SQLite"]
    C --> D["Phase 3: Retrieval + Prompting + Citation-Aware Generation"]
    D --> E["Phase 4: Citation Audit Against Supporting Facts"]
    D --> F["Phase 5: Leave-One-Resource-Out Ablation"]
    E --> G["Phase 6: Aggregate Evaluation"]
    F --> G
    D --> H["MCP TraceMap + Resource Lineage"]
    H --> I["Phase 7: Streamlit Inspection Interface"]
    G --> I
```

### 4.3 Reproducibility Strategy

Each major phase writes artifacts to disk. This is an important methodological choice because it converts explainability from an ephemeral UI experience into a reproducible research pipeline. Processed data, indices, reports, audits, ablation summaries, evaluation aggregates, and trace files are all persisted under project-owned directories.

### 4.4 Configuration and Runtime Control

Project behavior is driven by `configs/project.yaml`, with runtime overrides layered on top when the dashboard or scripts need temporary changes. This allows the system to remain reproducible while still supporting interactive exploration of settings such as retrieval depth, model target, ablation threshold, embedding backend, and index size.

### 4.5 Proposal Alignment

The architecture remains aligned with the original research intent in several important respects:

- the system remains single-agent,
- it remains inference-only,
- it uses HotpotQA distractor as the core benchmark,
- it uses retrieval-backed citation-aware answering,
- and it preserves ablation-based resource influence analysis as a central interpretability mechanism.

The main deviations are practical rather than conceptual: the local default model differs from the proposal's larger target model, and the local ablation implementation uses an influence proxy instead of true token-level KL divergence.

### 4.6 Proposal vs Implementation

| Proposal Item | Intended Meaning | Current Implementation Status | Honest Reporting Language |
| --- | --- | --- | --- |
| 7B to 8B open-weight LLM | stronger local or cloud inference path | partially aligned | The proposal targeted larger open-weight models, while the local implementation defaults to MLX with `Qwen/Qwen2.5-3B-Instruct` for stability. |
| Single-agent architecture | clear traceability | fully aligned | ProvenAI remains single-agent. |
| HotpotQA distractor benchmark | controlled multi-hop evaluation | fully aligned | The implemented pipeline standardizes on HotpotQA distractor. |
| Citation-aware answering | answer plus explicit evidence tags | fully aligned | Implemented in Phase 3. |
| KL-divergence ablation | measure resource influence | partially aligned | The design follows KL-style ablation, but the current local MLX path uses an answer-and-citation change influence proxy. |
| Explainability dashboard | inspect answer, sources, and influence | fully aligned | Implemented in Streamlit and backed by saved artifacts. |

---

## 5. Data Foundation and Preprocessing

### 5.1 Raw Data Source

The project uses HotpotQA raw artifacts already present in the repository under `data/raw/fullwiki-2/...`. Although the directory naming includes `fullwiki-2`, the nested metadata includes a compatible `distractor` organization, and the implemented pipeline standardizes on the distractor variant for thesis-ready experiments.

### 5.2 Need for Phase 1 Normalization

The raw dataset is stored in Hugging Face Arrow cache form. This format is suitable for experimentation but not ideal for long-term reproducibility. Phase 1 therefore converts the selected split into stable, project-owned JSONL outputs and a manifest that records provenance and counts.

### 5.3 Normalized Artifacts

The processed data manifest reports the following dataset scale:

| Quantity | Value |
| --- | ---: |
| Train examples | 90,447 |
| Validation examples | 7,405 |
| Total examples | 97,852 |
| Train evidence documents | 899,667 |
| Validation evidence documents | 73,700 |
| Total evidence documents | 973,367 |
| `dev_small` examples | 250 |
| Random seed | 42 |

These numbers matter because they show that the system is not a toy pipeline. It is built on a substantial benchmark-sized corpus while still preserving deterministic local subsets for fast iteration.

### 5.4 Canonical Example Schema

Each processed example includes stable fields such as:

- `example_id`
- `question`
- `answer`
- `supporting_facts`
- `supporting_fact_titles`
- `evidence_documents`
- split metadata

This schema enables later phases to connect question-level artifacts with retrieval, attribution, and evaluation logic.

### 5.5 Preprocessing Significance

Phase 1 is more than a one-time data cleanup step. It is the foundation that makes the rest of the system inspectable. Without explicit manifests, normalized examples, and deterministic subsets, later explainability claims would rest on unstable cache internals rather than project-owned artifacts.

---

## 6. Retrieval Corpus Construction and Indexing

### 6.1 Motivation

Retrieval is the first major decision layer in ProvenAI because it determines which evidence the model can access. Since the project's goal is not only answer quality but also provenance accountability, the retrieval layer must produce stable, identifiable, and inspectable resources.

### 6.2 Corpus Canonicalization

Phase 2 loads processed evidence rows from the configured splits, canonicalizes duplicate title-text pairs, and assigns stable identifiers to each corpus row. This produces a canonical retrieval space over which the answering and auditing pipeline operates.

The current dense index metadata reports:

| Corpus Statistic | Value |
| --- | ---: |
| Source rows | 973,367 |
| Canonical rows | 509,300 |
| Duplicates removed | 464,067 |
| Average sentence count | 3.7166 |
| Index limit applied | 509,300 |

This compression is significant. It reduces redundancy while preserving a large retrieval space, and it enables more meaningful provenance tracking because duplicate content does not fragment identity across many equivalent rows.

### 6.3 Sentence-Level Chunking

The active configuration uses sentence-aware chunking. This is a useful compromise between full-document retrieval and overly small token-level chunking. It preserves local evidence granularity without losing the relation between a resource and its document title.

### 6.4 Embeddings and FAISS

The default dense retrieval backend is `sentence_transformers`, configured around `sentence-transformers/all-MiniLM-L6-v2`. Embeddings are stored as NumPy arrays and indexed with FAISS using inner-product similarity. The retrieval configuration uses:

- `top_k = 10`
- sentence-level chunking enabled
- index splits `train` and `validation`
- FAISS metric `inner_product`

### 6.5 SQLite Projection

In addition to the FAISS index, the canonical corpus is projected into SQLite. This is an important engineering decision because it enables efficient query-time lookup and hybrid retrieval behaviors without loading the entire JSONL corpus into memory. It also improves dashboard responsiveness and scales better for interactive use.

### 6.6 Hybrid Query-Time Search

Query-time retrieval combines dense search with title-aware and lexical recovery paths. This is useful in HotpotQA because some questions contain explicit entity names, making title matches particularly informative. The results are then merged into a final top-k set passed to answer generation.

### 6.7 Retrieval Diagnostics

The retrieval layer includes diagnostics for supporting-fact recall, though the currently saved dense diagnostics file reports that diagnostics were skipped for that build. This should be described honestly in the report: the infrastructure exists, but the present artifact does not include dense recall estimates for the saved index snapshot.

---

## 7. Citation-Aware Answer Generation

### 7.1 Goal of Phase 3

Phase 3 converts retrieved evidence into a structured answer. It is designed not merely to produce a final answer string, but to produce an answer that can be audited. For this reason, the system uses explicit resource tags such as `[R0]` and `[R1]`, along with structured sections for final answer, evidence summary, and reasoning chain.

### 7.2 Retrieval Modes

The pipeline supports two main retrieval modes:

- `example_context`, which uses the current benchmark example's own evidence documents,
- `index_search`, which retrieves from the built FAISS index.

Open-question mode always uses index search. For the current configuration, the active retrieval mode is `index_search`.

### 7.3 Answer Backends

The answer-generation layer supports multiple backends:

- `oracle_cited`
- `extractive_baseline`
- `transformers`
- `mlx`

The current local default is the MLX backend with `Qwen/Qwen2.5-3B-Instruct`. A separate Hugging Face transformers path remains available and is configured with `Qwen/Qwen2.5-1.5B-Instruct` in the current YAML, but it is not the default local route.

### 7.4 Prompt Design

The active prompt instructs the model to:

- answer using only retrieved resources,
- place the final answer first,
- include a short evidence summary,
- include a short reasoning chain,
- cite resources inline,
- avoid citing unused resources,
- and avoid copying raw resource headers into the answer.

For yes/no questions, the prompt explicitly requires the final answer to begin with `Yes` or `No`. This is an important detail because later evaluation logic depends on lightweight answer normalization.

### 7.5 Parser Robustness

Model outputs are often malformed in practice. ProvenAI therefore includes repair logic for missing sections, unexpected ordering, weak citation completeness, and partial formatting failures. This is more important than it may first appear: in an auditable system, robustness at the interface between model output and structured report generation is essential.

### 7.6 Current Example Output

The latest saved Phase 3 report shows the following question:

**Question:** Were Scott Derrickson and Ed Wood of the same nationality?

The saved final answer is:

`Scott Derrickson is American [R1], while Ed Wood is American [R0]. Therefore, they are of the same nationality.`

This is a useful example because it demonstrates the project's intended structure: the answer is concise, cites two resources inline, and grounds the final conclusion in multi-source evidence.

### 7.7 What Phase 3 Produces

A Phase 3 report stores:

- the question,
- gold answer if available,
- backend,
- model name,
- final answer,
- citations,
- evidence summary,
- reasoning chain,
- retrieved documents,
- prompt,
- runtime overrides,
- and optional raw model output.

This artifact becomes the input to later attribution and ablation phases.

---

## 8. Attribution Fidelity Auditing

### 8.1 Motivation

A cited answer is not necessarily a faithful answer. The purpose of Phase 4 is to measure how well the answer's cited documents align with the benchmark's supporting-fact titles.

This phase is important because it distinguishes apparent transparency from benchmark-aligned grounding. A system might cite plausible documents while missing required support. It might also omit an expected title entirely while still producing a fluent answer.

### 8.2 Citation Extraction and Alignment

The audit first extracts citation tags from the Phase 3 final answer, then maps those tags back to the retrieved documents. The cited document titles are compared with HotpotQA supporting-fact titles using:

- exact normalized title matching,
- and semantic title matching based on token-set Jaccard similarity.

The default semantic threshold in the current configuration is `0.34`.

### 8.3 Metrics

Phase 4 computes:

- exact precision, recall, and F1,
- semantic precision, recall, and F1,
- unsupported citation rate,
- selected fidelity score.

The selected fidelity score is semantic F1 under the current configuration.

### 8.4 Verdicts

Each audit is summarized with one of four verdicts:

- `faithful`
- `mixed`
- `over-cited`
- `under-cited`

These are simple but useful labels because they make example-level inspection easier in both the saved reports and the dashboard.

### 8.5 Important Interpretation

Attribution fidelity in ProvenAI measures alignment between cited retrieved resources and HotpotQA supporting-fact titles. It does **not** prove universal factual truth. This distinction is essential. A response may be factually correct but weakly aligned to benchmark support, or benchmark-faithful but still suboptimal in wording or completeness.

### 8.6 Example Audit

For the latest saved case study, the citation audit reports:

- cited tags: `R1`, `R0`
- supporting-fact titles: `Ed Wood`, `Scott Derrickson`
- exact precision: `1.0`
- exact recall: `1.0`
- semantic precision: `1.0`
- semantic recall: `1.0`
- verdict: `faithful`

This is a clean example of supported citation behavior.

---

## 9. Resource Influence Analysis

### 9.1 Why Citation Is Not Enough

Citations indicate what the answer claims to use, not necessarily what the model depended on. A model may cite a document that has little effect on the answer. Conversely, it may rely on a document while failing to cite it. Phase 5 addresses this by asking what happens when each document is removed.

### 9.2 Original Research Intent

The original proposal framed resource influence in terms of token-level KL divergence between a full-context generation and an ablated generation. This is a strong and conceptually appealing design because it links influence to distributional output change rather than only surface answer difference.

### 9.3 Current Local Implementation

The current local MLX path does not expose token probabilities in a form that the pipeline can directly use for KL computation. As a result, the implemented Phase 5 engine uses an **influence proxy** rather than true token-level KL divergence.

This is the report's most important methodological caveat, and it should always be stated explicitly.

### 9.4 Influence Proxy

For each retrieved document, the system:

1. removes that document from the context,
2. reruns answer generation,
3. compares the ablated answer with the full answer,
4. compares the ablated citation set with the full citation set,
5. computes a weighted influence score.

The current proxy score is:

`0.8 * answer_shift + 0.2 * citation_shift`

Answer shift is based on Jaccard similarity between the original and ablated answer, while citation shift is based on set overlap between original and ablated citation tags.

### 9.5 Thresholding and Verdict Classes

After computing influence scores across the documents for an example, the system sets a threshold equal to the maximum of:

- the median influence score for that example,
- and the configured floor `kl_floor = 0.05`.

It then assigns one of four verdicts:

- `Used`: cited and high influence
- `Hallucinated`: cited and low influence
- `Uncited-Influential`: not cited but high influence
- `Low-Influence`: not cited and low influence

This taxonomy is one of the most distinctive ideas in ProvenAI because it shows that citation and influence can diverge in structured ways.

### 9.6 Example Ablation Case

The latest saved ablation report for the Scott Derrickson / Ed Wood example tests 10 documents and reports:

| Verdict | Count |
| --- | ---: |
| Used | 1 |
| Hallucinated | 1 |
| Uncited-Influential | 7 |
| Low-Influence | 1 |

The mean influence proxy score for that example is `0.97`.

This case study is especially revealing. Although the Phase 4 audit marks the answer as fully faithful, the ablation analysis shows that many uncited resources still influence generation behavior. That tension is exactly the kind of phenomenon ProvenAI was built to surface.

### 9.7 Interpretation

Phase 5 should therefore be understood as a practical influence-analysis layer rather than as definitive causal proof. Even as a proxy, however, it provides a valuable distinction between resources that are visible, resources that are cited, and resources that actually change the output.

---

## 10. MCP Tracing, Resource Lineage, and Interactive Inspection

### 10.1 MCP Foundation

Beyond retrieval and generation, ProvenAI includes a real MCP server foundation. This adds:

- dataset-backed MCP tools and resources,
- persisted JSON-RPC tracing,
- stable resource UUIDs and URIs,
- trace graphs linking requests and returned resources,
- and answer-to-resource lineage summaries.

This is a major contribution because it turns provenance into an inspectable systems property rather than only an analytic idea.

### 10.2 Trace-Enabled Retrieval

The current configuration enables `use_for_phase3_context: true`, meaning that the dashboard routes Phase 3 retrieval through the MCP server rather than only calling local retrieval functions directly. This gives interactive runs real traceable `tool/call` behavior and makes provenance inspection more faithful to the system's operational flow.

### 10.3 Exposed MCP Surface

The current server exposes tools such as:

- `get_example`
- `get_supporting_facts`
- `get_example_evidence_document`
- `get_evidence_document`
- `search_hotpotqa`
- `get_trace_session_status`
- `get_trace_graph`

It also exposes resources for server metadata, manifest access, example retrieval, supporting facts, evidence documents, and trace graph inspection.

### 10.4 Trace Maps and Resource Lineage

For each Phase 3 report, ProvenAI builds a trace map that links:

- the question,
- the final answer,
- citation tags,
- retrieved documents,
- reasoning-only citations,
- and stable resource identities.

This layer is important because it makes answer provenance explicit in machine-readable form. It also allows later phases to summarize cited resource UUIDs, unsupported resource identities, and answer-resource lineage in a way that is robust to UI formatting.

### 10.5 Streamlit Dashboard

The Streamlit application is the primary human-facing interpretability interface. It supports:

- example mode and open-question mode,
- runtime model override,
- runtime top-k override,
- runtime ablation threshold override,
- embedding backend selection,
- index size selection,
- build or rebuild index from the sidebar,
- answer, explanation, and reasoning-chain views,
- source previews,
- influence visualization,
- evidence-chain inspection,
- and exportable report artifacts.

The main navigation tabs are:

- `SOURCES`
- `ALL DOCS`
- `INFLUENCE`
- `EVIDENCE CHAIN`
- `EXPORT`

### 10.6 Why the Interface Matters

The dashboard is not merely a demo layer. It is where the project's accountability model becomes practically useful. A human reviewer can move from answer text to citations, from citations to source cards, from source cards to trace maps, and from trace maps to ablation verdicts. That is a substantially stronger explainability workflow than a final-answer-only QA interface.

---

## 11. Experimental Methodology

### 11.1 Evaluation Scope

Phase 6 performs batched evaluation over a selected example set. Under the current configuration, evaluation uses:

- `experiment_source: split`
- `experiment_split: validation`
- `experiment_limit: 0`

The value `0` means the full configured split is evaluated. Therefore, the latest saved evaluation covers all 7,405 validation examples.

### 11.2 Runtime Configuration

The current default configuration includes:

| Setting | Value |
| --- | --- |
| Dataset variant | `distractor` |
| Retrieval top-k | `10` |
| Embedding backend | `sentence_transformers` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Inference backend | `mlx` |
| Default MLX model | `Qwen/Qwen2.5-3B-Instruct` |
| Transformers model path | `Qwen/Qwen2.5-1.5B-Instruct` |
| Max citations | `2` |
| Prompt document char limit | `900` |
| Answer-change threshold | `0.82` |
| Semantic similarity threshold | `0.34` |
| Ablation in evaluation | `false` |

### 11.3 Answer Accuracy

The current answer-accuracy check is a lightweight normalized comparison rather than a full official benchmark scorer. It normalizes citations away, lowercases text, and applies yes/no heuristics and substring-style comparisons. This makes the metric practical for current pipeline evaluation, but it should be described honestly as a simplified correctness measure.

### 11.4 Attribution Metrics

Attribution fidelity is measured through the Phase 4 outputs:

- exact F1,
- semantic F1,
- selected fidelity score,
- verdict labels,
- unsupported citation rate.

### 11.5 Influence Metrics

When ablation is enabled, the evaluation layer can also aggregate:

- mean influence proxy score,
- total verdict counts across the evaluated set.

However, the current default evaluation disables ablation inside Phase 6 because repeated MLX reruns would be too slow and memory-intensive on local hardware.

### 11.6 Threats to Validity

Several methodological threats should be recognized:

- answer accuracy uses a lightweight heuristic metric,
- fidelity uses title alignment rather than full content-level entailment,
- influence uses a proxy rather than token-level KL divergence under the local MLX path,
- and interactive runs may differ from saved evaluation artifacts if runtime overrides change retrieval or model settings.

These do not invalidate the project, but they shape how its results should be interpreted.

---

## 12. Experimental Results

### 12.1 Aggregate Validation Results

The latest saved full evaluation artifact reports the following aggregate metrics over 7,405 validation examples:

| Metric | Value |
| --- | ---: |
| Examples | 7,405 |
| Answer accuracy | 0.5353 |
| Mean fidelity score | 0.7155 |
| Mean exact F1 | 0.7155 |
| Mean semantic F1 | 0.7155 |
| Mean influence proxy score | 0.0000 |

The zero value for aggregate influence proxy score does **not** mean the system lacks influence behavior. It reflects the fact that ablation was disabled during the batch evaluation run.

### 12.2 Reading the Aggregate Metrics

Three high-level observations follow from these results.

First, answer accuracy is moderate rather than high. This is consistent with the difficulty of multi-hop QA and with the use of a local 3B model rather than the larger proposal target.

Second, attribution fidelity is materially above zero and substantially stronger than chance-level citation behavior. This suggests that the system often cites resources that align with benchmark support, even though answer correctness remains imperfect.

Third, the separation between answer accuracy and citation fidelity is empirically important. A system can be moderately correct while still showing a stronger grounding signal than accuracy alone would imply.

### 12.3 Qualitative Case Study

The latest saved per-example artifacts provide a detailed case study:

**Question:** Were Scott Derrickson and Ed Wood of the same nationality?

**Gold answer:** `yes`

**Saved Phase 3 final answer:** `Scott Derrickson is American [R1], while Ed Wood is American [R0]. Therefore, they are of the same nationality.`

**Phase 4 verdict:** `faithful`

**Phase 5 documents tested:** `10`

**Phase 5 mean influence proxy score:** `0.97`

**Phase 5 verdict counts:** `Used = 1`, `Hallucinated = 1`, `Uncited-Influential = 7`, `Low-Influence = 1`

### 12.4 Why the Case Study Matters

This example demonstrates a core strength of ProvenAI. If the analysis stopped at the citation audit, the answer would appear completely transparent: it cites the right supporting titles and receives perfect fidelity metrics. But the ablation results reveal that seven uncited resources still register as influential. In other words, the answer is faithful at the citation layer yet more entangled at the influence layer.

That is exactly the kind of result that justifies the project's design philosophy. Citation-aware generation alone would not surface this discrepancy.

### 12.5 Failure Examples

The saved evaluation artifact also contains examples where answer correctness fails despite apparently reasonable retrieval and citation behavior. For instance, some answers echo retrieved content without resolving the actual target entity cleanly, and some outputs remain blank or under-cited. These failure modes show that the pipeline can preserve useful audit signals even when generation quality is imperfect.

### 12.6 Summary of Results

The current results support a balanced conclusion:

- the system is already capable of structured citation-aware multi-hop QA at scale,
- attribution auditing provides meaningful benchmark-aligned diagnostics,
- ablation surfaces nontrivial divergence between citation and influence,
- but answer quality remains limited by model scale, prompt behavior, and retrieval-to-synthesis challenges.

---

## 13. Discussion

### 13.1 Main Finding

The most important finding from ProvenAI is that answer correctness, citation fidelity, and resource influence should be evaluated separately. The project demonstrates that these quantities do not collapse into one another.

### 13.2 Why Citation Fidelity Does Not Guarantee Correctness

A model may cite the right documents and still answer incorrectly if it fails to synthesize the evidence, chooses the wrong entity, or generates an incomplete response. This is visible in the evaluation artifacts, where fidelity is stronger than answer accuracy.

### 13.3 Why Correctness Does Not Fully Explain Resource Use

Even when the final answer is correct, the influence analysis may reveal dependence on uncited documents or surprisingly weak dependence on cited documents. This matters because a correct answer can still have a weak or misleading explanation layer.

### 13.4 Significance of the Influence Taxonomy

The verdict classes `Used`, `Hallucinated`, `Uncited-Influential`, and `Low-Influence` provide a compact language for discussing evidence behavior. They turn vague concerns about "trust" into analyzable categories:

- some citations are genuinely important,
- some are decorative or weakly causal,
- some influential resources are omitted,
- and some retrieved resources are largely irrelevant.

This taxonomy is practically useful for model debugging, prompt tuning, and future interpretability research.

### 13.5 System-Level Explainability

Another important contribution is that ProvenAI treats explainability as a system property rather than as a single scoring function. The project combines:

- a reproducible data foundation,
- a traceable retrieval layer,
- structured generation,
- benchmark-aware citation auditing,
- perturbation-based influence analysis,
- and an interactive inspection surface.

This integrated approach is stronger than relying on any one component alone.

### 13.6 What the Results Do and Do Not Show

The results show that ProvenAI can expose useful evidence-accountability signals over a substantial benchmark and that those signals reveal meaningful divergence between apparent and actual grounding.

The results do **not** show that the current local implementation has solved transparent QA in a final sense, nor that citations prove truthfulness, nor that influence proxy scores are equivalent to token-level KL divergence. A strong report must preserve these boundaries.

---

## 14. Limitations

### 14.1 Influence Score Is a Proxy on Local MLX

The proposal's strongest methodological idea was token-level KL-divergence ablation. The current local implementation uses an answer-and-citation change proxy because MLX generation does not expose the token probabilities needed for direct KL computation in this pipeline. This is the project's largest methodological limitation.

### 14.2 Local Model Differs from Proposal Target

The proposal discussed a larger 7B to 8B open-weight setup on stronger hardware. The current local implementation defaults to `Qwen/Qwen2.5-3B-Instruct` via MLX for stability on Apple Silicon. This likely constrains answer quality and may also affect citation behavior and ablation sensitivity.

### 14.3 Attribution Audit Is Title-Centered

The current attribution audit compares cited document titles against HotpotQA supporting-fact titles using exact and token-set semantic matching. This is useful and defensible for the benchmark, but it does not perform full content-level entailment or evidence-semantic verification.

### 14.4 Answer Accuracy Metric Is Lightweight

The Phase 6 accuracy calculation uses normalized heuristic comparison rather than official span-level evaluation across all answer types. It is adequate for current system tracking, but it is not a final benchmark-grade scoring method.

### 14.5 Evaluation and Interactive Runs Can Diverge

Saved evaluation outputs reflect the settings used when those reports were generated. The live dashboard permits runtime overrides and index rebuilds. If a user changes model target, retrieval depth, or index size, interactive behavior may differ from the saved evaluation metrics.

### 14.6 Cost of Ablation

Leave-one-resource-out ablation remains computationally expensive, especially when repeated across many examples and multiple retrieved documents. This is why full evaluation disables ablation by default under the local MLX execution path.

---

## 15. Future Work

### 15.1 Restore True Token-Level Influence Estimation

The highest-priority methodological extension is to run a backend that exposes token probabilities cleanly enough to compute true KL divergence or a comparable distributional influence score. This would bring the implementation closer to the original proposal and strengthen the causal interpretation of ablation.

### 15.2 Compare Model Scales and Hardware Paths

The project should be extended with controlled comparisons between the current local 3B MLX path and larger 7B or 8B open-weight models on stronger hardware. This would help determine whether improvements in answer quality also improve citation fidelity and influence alignment.

### 15.3 Stronger Attribution Semantics

Future work could augment title-based fidelity scoring with sentence-level semantic alignment, textual entailment checks, or evidence coverage analysis over the cited content itself rather than only over titles.

### 15.4 Retrieval and Re-Ranking Improvements

The retrieval layer could be extended with hybrid dense-sparse scoring, re-ranking, adaptive chunking, or query reformulation. Since answer quality depends heavily on the quality of available evidence, improvements here could produce downstream gains across multiple metrics.

### 15.5 Multi-Dataset Evaluation

Although HotpotQA is a strong benchmark for this project, future work should evaluate whether the provenance and influence framework transfers to other multi-hop or retrieval-grounded QA datasets. This would test the generality of the system's accountability model.

### 15.6 Human-Centered Utility Studies

An important next step is to test whether the dashboard and lineage outputs actually improve human trust calibration, debugging speed, or evidence review quality. ProvenAI currently offers strong machine-readable inspection artifacts; future work should study their value for human decision-making.

### 15.7 Richer MCP Ecosystem Integration

The MCP layer could be extended with additional providers, cross-repository provenance tracking, or richer graph visualizations. This would strengthen ProvenAI's role as not just a QA pipeline but a broader provenance-aware LLM research platform.

---

## 16. Conclusion

ProvenAI is a single-agent explainable multi-hop question answering system that combines retrieval, citation-aware generation, attribution auditing, ablation-based influence analysis, persisted experiment artifacts, MCP trace capture, and interactive inspection. Its central contribution is conceptual as much as technical: it treats answer correctness, citation fidelity, and resource influence as distinct layers of transparency that must be measured separately.

The implemented system demonstrates that this layered approach is practical. It processes the full HotpotQA distractor benchmark into reproducible local artifacts, builds a large canonical retrieval corpus, runs evaluation over 7,405 validation examples, and exposes evidence-accountability signals that citation-only systems would miss. The current results show moderate answer accuracy, substantially stronger attribution fidelity, and highly informative example-level divergence between cited and influential resources.

At the same time, the report has emphasized the project's limits honestly. The present local implementation uses an influence proxy rather than true token-level KL divergence, defaults to a smaller model than the proposal originally targeted, and evaluates attribution through title-level support alignment rather than full factual verification. These are real caveats, but they do not reduce the value of the project. Instead, they define a clear and credible research trajectory.

In its current state, ProvenAI already provides a strong academic foundation for provenance-aware question answering research. Its most important lesson is simple: transparent QA requires more than answers and more than citations. It requires auditable connections between retrieved evidence, cited evidence, and influential evidence. ProvenAI is a concrete step toward that standard.

---

## References

### Scholarly References

DeYoung, Jay, Sarthak Jain, Nazneen Fatema Rajani, Eric Lehman, Caiming Xiong, Richard Socher, and Byron C. Wallace. 2020. *ERASER: A Benchmark to Evaluate Rationalized NLP Models*. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, 4443-4458. Association for Computational Linguistics. https://aclanthology.org/2020.acl-main.408/

Karpukhin, Vladimir, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih. 2020. *Dense Passage Retrieval for Open-Domain Question Answering*. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing, 6769-6781. Association for Computational Linguistics. https://aclanthology.org/2020.emnlp-main.550/

Lewis, Patrick, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Kuttler, Mike Lewis, Wen-tau Yih, Tim Rocktaschel, Sebastian Riedel, and Douwe Kiela. 2020. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems 33. https://nlp.cs.ucl.ac.uk/publications/2020-05-retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks/

Li, Ruosen, and Xinya Du. 2023. *Leveraging Structured Information for Explainable Multi-hop Question Answering and Reasoning*. Findings of the Association for Computational Linguistics: EMNLP 2023, 6779-6789. Association for Computational Linguistics. https://aclanthology.org/2023.findings-emnlp.452/

Nishida, Kosuke, Kyosuke Nishida, Masaaki Nagata, Atsushi Otsuka, Itsumi Saito, Hisako Asano, and Junji Tomita. 2019. *Answering while Summarizing: Multi-task Learning for Multi-hop QA with Evidence Extraction*. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, 2335-2345. Association for Computational Linguistics. https://aclanthology.org/P19-1225/

Sydorova, Alona, Nina Poerner, and Benjamin Roth. 2019. *Interpretable Question Answering on Knowledge Bases and Text*. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, 4943-4951. Association for Computational Linguistics. https://aclanthology.org/P19-1488/

Yang, Zhilin, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. 2018. *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, 2369-2380. Association for Computational Linguistics. https://aclanthology.org/D18-1259/

### Repository and Implementation Sources

The implementation-specific claims in this report are grounded in the current repository artifacts, including:

- `README.md`
- `docs/IMPLEMENTATION_PLAN.md`
- `docs/PROJECT_HANDBOOK.md`
- `docs/FINAL_REPORT_BRIEF.md`
- `docs/DATA_AUDIT.md`
- `docs/MCP_FOUNDATION.md`
- `configs/project.yaml`
- `data/processed/manifest.json`
- `data/index/hotpotqa_distractor_sentence_transformers_metadata.json`
- `reports/phase3/latest_report.json`
- `reports/phase4/latest_audit.json`
- `reports/phase5/latest_ablation.json`
- `reports/phase6/latest_evaluation.json`
- `src/provenai/data/hotpotqa.py`
- `src/provenai/retrieval/indexing.py`
- `src/provenai/retrieval/search.py`
- `src/provenai/models/llm.py`
- `src/provenai/attribution/citation_audit.py`
- `src/provenai/ablation/engine.py`
- `src/provenai/evaluation/runner.py`
- `src/provenai/apps/streamlit_app.py`
- `src/provenai/mcp/lineage.py`

---

## Appendix A. Glossary of Core Terms

**Attribution fidelity:** The degree to which cited retrieved resources align with HotpotQA supporting-fact titles.

**Canonical corpus:** The deduplicated retrieval corpus built from normalized evidence rows.

**Citation tag:** A reference token such as `[R0]` or `[R1]` used to connect answer text back to retrieved resources.

**Influence proxy:** The current local ablation score computed from answer change and citation change after removing a resource.

**MCP:** Model Context Protocol, used here to expose retrieval tools, resources, tracing, and lineage.

**Provenance:** The chain connecting a final answer to the resources and trace events that contributed to it.

**Resource lineage:** The stable mapping from answer citations and trace events back to retrieved resources with persistent identities.

**Supporting fact:** Benchmark-provided evidence title or span used as the target reference signal for attribution auditing.

---

## Appendix B. Configuration Snapshot

The current configuration reflected in this report includes:

| Key | Value |
| --- | --- |
| Project name | `ProvenAI` |
| Task | `explainable_multi_hop_qa` |
| Dataset variant | `distractor` |
| MCP tracing enabled | `true` |
| MCP retrieval for Phase 3 | `true` |
| Dev subset size | `250` |
| Random seed | `42` |
| Retrieval top-k | `10` |
| Embedding backend | `sentence_transformers` |
| FAISS metric | `inner_product` |
| Inference backend | `mlx` |
| Prompt template | `prompts/qa_citation_prompt.txt` |
| Retrieval mode | `index_search` |
| Max citations | `2` |
| MLX model | `Qwen/Qwen2.5-3B-Instruct` |
| Transformers model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Answer change threshold | `0.82` |
| Semantic similarity threshold | `0.34` |
| Include ablation in evaluation | `false` |

---

## Source Note

This report is grounded in the ProvenAI implementation, configuration, saved artifacts, and the scholarly sources listed above.
