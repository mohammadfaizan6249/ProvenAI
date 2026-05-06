# ProvenAI

## Auditable Provenance and Resource Influence Analysis for Explainable Multi-Hop Question Answering

**Key Innovation:** ProvenAI is designed to move beyond surface-level citations by jointly modeling retrieval provenance, citation faithfulness, and document influence, enabling a question-answering system to show not only *what it cited*, but also *what materially affected the answer*.

**Doctoral-Level Report Draft**  
**Project:** ProvenAI  
**Prepared by:** `[Your Name]`  
**Program:** `[Your Degree Program]`  
**Institution:** `University of Arizona`  
**Email:** `[your-email@example.com]`  
**Website:** `[optional-website.com]`  
**Department / School:** `Department of Information Science`  
**Date:** `April 2026`

> *Transparency requires more than explanation; it requires verifiable provenance.*

---

## Abstract

Large language models have become increasingly capable at answering complex multi-hop questions, yet their outputs remain difficult to trust in high-stakes or research-oriented settings because fluent answers can conceal weak evidence grounding, incomplete attribution, or unsupported reasoning. In many retrieval-augmented systems, citations are treated as a sufficient proxy for explainability. However, cited evidence is not always genuinely influential, and influential evidence is not always explicitly cited. This mismatch creates a critical gap between apparent transparency and actual model behavior.

This report presents **ProvenAI**, a research-oriented framework for explainable multi-hop question answering that treats provenance, attribution, and influence as distinct but related dimensions of interpretability. Built on the HotpotQA distractor benchmark, ProvenAI implements a seven-phase pipeline that normalizes dataset artifacts, constructs a canonical retrieval corpus, retrieves evidence with dense indexing, generates citation-aware answers, audits citation fidelity against supporting facts, performs leave-one-resource-out influence analysis, and exposes the resulting evidence trail through an interactive inspection interface. The system further incorporates MCP-based tracing and stable resource lineage so that retrieval, answer generation, and evidence usage can be examined as an auditable process rather than as an opaque final output.

The current implementation operationalizes explainability through saved artifacts and measurable diagnostics rather than narrative claims alone. Evaluation artifacts in the repository show batch-level answer accuracy, citation fidelity metrics, and ablation summaries over the validation split, while single-example reports demonstrate how supported citations, unsupported citations, and uncited-but-influential resources can be distinguished in practice. This design makes ProvenAI especially suitable for studying a central research question in explainable retrieval-augmented generation: whether a system can reveal not only which sources were retrieved and cited, but which sources genuinely shaped the model's answer.

ProvenAI contributes a practical and academically defensible architecture for auditable question answering. Its primary significance lies in separating answer correctness from citation faithfulness, and citation faithfulness from resource influence, thereby offering a more rigorous account of model transparency than citation-only approaches. The framework provides a strong foundation for future work on token-level influence estimation, richer semantic attribution, and broader provenance-aware evaluation of large language model systems.

**Keywords:** Explainable AI, Multi-Hop Question Answering, Retrieval-Augmented Generation, Provenance, Attribution Fidelity, Citation Auditing, Influence Analysis, HotpotQA, MCP Tracing, Auditable LLM Systems

---

## Suggested Table of Contents

**1. Introduction**  
**1.1** The Trust Problem in Retrieval-Augmented Question Answering  
**1.2** Why Citations Alone Are Not Enough  
**1.3** ProvenAI: Provenance-Centered Explainability for Multi-Hop QA  
**1.4** Research Objectives and Guiding Questions  
**1.5** Contributions of the Project

**2. Background and Related Work**  
**2.1** Multi-Hop Question Answering  
**2.2** Retrieval-Augmented Generation  
**2.3** Explainability in Language Model Systems  
**2.4** Citation-Based Transparency and Its Limitations  
**2.5** Ablation-Based Influence Analysis  
**2.6** Provenance, Lineage, and Auditability in AI Pipelines  
**2.7** Gap Analysis

**3. Problem Formulation and Research Scope**  
**3.1** Problem Definition  
**3.2** Assumptions and System Boundaries  
**3.3** Benchmark Selection: HotpotQA Distractor Setting  
**3.4** Definitions of Provenance, Fidelity, and Influence  
**3.5** Thesis Position and Conceptual Framework

**4. System Architecture**  
**4.1** End-to-End Pipeline Overview  
**4.2** Seven-Phase Design of ProvenAI  
**4.3** Data Flow Across Pipeline Stages  
**4.4** Artifact Persistence and Reproducibility Strategy  
**4.5** MCP Foundation, Trace Capture, and Resource Lineage  
**4.6** Design Rationale and Architectural Tradeoffs

**5. Data Foundation and Preprocessing**  
**5.1** Dataset Overview  
**5.2** Raw Artifact Discovery and Normalization  
**5.3** Canonical Example Schema  
**5.4** Evidence Serialization and Supporting Fact Extraction  
**5.5** Development Subsets, Manifests, and Reproducibility Controls

**6. Retrieval Corpus Construction and Indexing**  
**6.1** Canonical Corpus Formation  
**6.2** Sentence-Level Chunking Strategy  
**6.3** Dense Embedding Generation  
**6.4** FAISS Index Construction  
**6.5** SQLite Corpus Projection and Lookup Design  
**6.6** Retrieval Diagnostics and Supporting-Fact Recall Considerations

**7. Citation-Aware Answer Generation**  
**7.1** Prompt Design Principles  
**7.2** Structured Output Constraints  
**7.3** Evidence Tagging and Citation Formatting  
**7.4** Local Inference Backends and Model Selection  
**7.5** Generation Logging and Report Serialization

**8. Attribution Fidelity Auditing**  
**8.1** Motivation for Attribution Auditing  
**8.2** Citation Extraction and Normalization  
**8.3** Exact and Semantic Alignment Against Supporting Facts  
**8.4** Fidelity Metrics and Verdict Logic  
**8.5** Failure Modes: Unsupported, Missing, and Under-Cited Evidence

**9. Resource Influence Analysis**  
**9.1** Why Influence Must Be Measured Separately from Citation  
**9.2** Leave-One-Resource-Out Ablation Framework  
**9.3** Proposal Target: KL-Divergence-Based Influence  
**9.4** Current Implementation: Answer/Citation-Change Influence Proxy  
**9.5** Verdict Categories: Used, Hallucinated, Uncited-Influential, Low-Influence  
**9.6** Methodological Strengths and Limitations

**10. Experimental Methodology**  
**10.1** Evaluation Goals  
**10.2** Configuration and Runtime Environment  
**10.3** Validation Split Setup  
**10.4** Metrics for Answer Quality  
**10.5** Metrics for Attribution Fidelity  
**10.6** Metrics for Influence Analysis  
**10.7** Threats to Validity

**11. Experimental Results**  
**11.1** Aggregate Validation Performance  
**11.2** Answer Accuracy Analysis  
**11.3** Citation Fidelity Results  
**11.4** Influence Analysis Results  
**11.5** Example-Level Case Studies  
**11.6** Interpreting Agreement and Tension Between Accuracy, Fidelity, and Influence

**12. Provenance Tracing and Interactive Inspection**  
**12.1** MCP Trace Logging  
**12.2** Trace Graphs and Resource Lineage Views  
**12.3** Streamlit Dashboard Design  
**12.4** Explainability Workflow for Human Inspection  
**12.5** Practical Value for Research Demonstration and Auditing

**13. Discussion**  
**13.1** What ProvenAI Demonstrates  
**13.2** Why Citation Faithfulness Does Not Guarantee Correctness  
**13.3** Why Correctness Does Not Fully Explain Resource Use  
**13.4** Comparison with Citation-Only QA Systems  
**13.5** Broader Implications for Transparent LLM Systems

**14. Limitations**  
**14.1** Local Hardware and Model Constraints  
**14.2** Proxy Influence Scoring Versus True Token-Level KL Divergence  
**14.3** Dataset-Specific Limitations  
**14.4** Retrieval and Prompt Sensitivity  
**14.5** Generalization Constraints

**15. Future Work**  
**15.1** True Token-Probability Influence Estimation  
**15.2** Stronger Models and Cross-Hardware Replication  
**15.3** Hybrid Retrieval and Re-Ranking  
**15.4** Expanded Semantic Attribution Metrics  
**15.5** Cross-Dataset Provenance Evaluation  
**15.6** Human-Centered Studies of Explainability Utility

**16. Conclusion**  

**References**  

**Appendix A. Glossary of Core Terms**  
**Appendix B. Configuration Snapshot**  
**Appendix C. Example Report Artifact**  
**Appendix D. Additional Evaluation Tables**

---

## Report Preparation Notes

- Generate the final Table of Contents automatically in Word or LaTeX so page numbers stay correct.
- Keep the wording about influence analysis honest: the current local implementation uses an influence proxy under MLX constraints rather than full token-level KL divergence.
- If you want a stronger doctoral framing, write the report around the central claim that **auditable provenance requires separating retrieval, citation, and influence into independently measurable layers**.
