<div align="center">

# ProvenAI

### Auditable Provenance and Resource Influence Analysis for Explainable Multi-Hop QA

Transparent AI answers. Measurable source influence. Trust you can audit.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Streamlit](https://img.shields.io/badge/Streamlit-Local%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](#run-the-dashboard-locally)
[![HotpotQA](https://img.shields.io/badge/HotpotQA-Multi--Hop-00A6D6?style=for-the-badge)](data/README.md)
[![MCP](https://img.shields.io/badge/MCP-Traceable%20Tools-7C3AED?style=for-the-badge)](docs/MCP_FOUNDATION.md)
[![Tests](https://img.shields.io/badge/Pytest-Tested-22C55E?style=for-the-badge)](tests)

<a href="deliverables/poster/final%20poster.pdf">
  <img src="deliverables/poster/final-poster-preview.png" alt="ProvenAI final poster preview" width="900">
</a>

**[Open the final poster PDF](deliverables/poster/final%20poster.pdf)** ·
**[Read the final report](docs/PROVENAI_FINAL_SUBMISSION.md)** ·
**[View demo HTML](deliverables/provenai_report.html)** ·
**[View demo PDF](deliverables/ProvenAI%20App.pdf)** ·
**[Review the MCP foundation](docs/MCP_FOUNDATION.md)**

</div>

## Project Snapshot

ProvenAI is a research-oriented explainable question-answering system for auditing how retrieved resources influence an LLM's final answer. It combines HotpotQA evidence retrieval, citation-aware answer generation, citation faithfulness checks, MCP-style tracing, and leave-one-resource-out influence analysis.

The goal is simple: show not only what the answer cites, but what actually changed or supported the answer.

| Capability | What ProvenAI Verifies |
| --- | --- |
| Evidence retrieval | Which HotpotQA resources were retrieved for a question |
| Citation-aware generation | Whether final answers include traceable evidence tags |
| Citation audit | Whether cited resources support the answer |
| Resource influence | Which documents affected the answer when removed |
| MCP tracing | Which tools, resources, prompts, and outputs were involved |
| Dashboard review | One interface for answer, evidence, audit, ablation, and trace maps |

## How It Works

```mermaid
flowchart LR
    A["HotpotQA Question"] --> B["Retrieve Evidence"]
    B --> C["Generate Cited Answer"]
    C --> D["Audit Citation Faithfulness"]
    D --> E["Ablate Retrieved Resources"]
    E --> F["Classify Influence"]
    F --> G["Explainable Output"]

    B -.-> H["MCP Resource Trace"]
    C -.-> H
    D -.-> H
    E -.-> H
```

## Quickstart

Run commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

Run the test suite:

```bash
PYTHONPATH=src pytest -q
```

## Run The Dashboard Locally

GitHub shows `app.py` as source code. To use the interactive dashboard, run Streamlit locally and open the URL it prints.

```bash
PYTHONPATH=src python3 scripts/launch_dashboard.py
```

You can also launch Streamlit directly:

```bash
PYTHONPATH=src python3 -m streamlit run app.py
```

Inside the dashboard you can:

- choose a HotpotQA example or ask an open question
- use the default `mlx` backend for local generation, or switch to `extractive_baseline` for a faster demo run
- run retrieval and cited answer generation
- run citation auditing
- run resource influence analysis from the `INFLUENCE` tab
- export combined JSON, phase reports, and a portable HTML run report from the `EXPORT` tab

To create a PDF from an exported run report, open the downloaded HTML file in a browser and use **Print** or **Save as PDF**.

## Research Pipeline

| Phase | Command | Output |
| --- | --- | --- |
| Phase 1: Prepare data | `PYTHONPATH=src python3 scripts/prepare_hotpotqa.py` | Processed HotpotQA examples, evidence, and manifest |
| Phase 1: Verify data | `PYTHONPATH=src python3 scripts/verify_phase1.py` | Data preparation checks |
| Phase 2: Build index | `PYTHONPATH=src python3 scripts/build_faiss_index.py` | FAISS index, corpus, embeddings, metadata |
| Phase 2: Verify retrieval | `PYTHONPATH=src python3 scripts/verify_phase2.py` | Retrieval diagnostics |
| Phase 3: Run experiment | `PYTHONPATH=src python3 scripts/run_experiment.py` | Cited QA reports |
| Phase 3: Verify generation | `PYTHONPATH=src python3 scripts/verify_phase3.py` | Answer and citation checks |
| Phase 4: Audit citations | `PYTHONPATH=src python3 scripts/run_attribution_audit.py` | Citation faithfulness audit |
| Phase 4: Verify attribution | `PYTHONPATH=src python3 scripts/verify_phase4.py` | Attribution metrics checks |
| Phase 5: Run ablation | `PYTHONPATH=src python3 scripts/run_ablation.py` | Resource influence classifications |
| Phase 5: Verify ablation | `PYTHONPATH=src python3 scripts/verify_phase5.py` | Influence analysis checks |
| Phase 6: Evaluate | `PYTHONPATH=src python3 scripts/run_evaluation.py` | Evaluation summary |
| Phase 6: Verify evaluation | `PYTHONPATH=src python3 scripts/verify_phase6.py` | End-to-end evaluation checks |

Generated data, model indexes, reports, caches, and local environments are intentionally ignored by Git. The repository keeps only source code, tests, documentation, configuration, data placeholders, and final deliverables.

## MCP Foundation

ProvenAI includes a real MCP foundation with dataset-backed resources, tool calls, stable resource identities, JSON-RPC tracing, persisted trace logs, and trace graph outputs. The dashboard routes Phase 3 retrieval through the MCP server, so interactive runs use actual tool traffic instead of only in-process calls.

Run the MCP server:

```bash
PYTHONPATH=src python3 scripts/run_mcp_server.py
```

When the server starts, MCP traces are written under `reports/mcp_traces/`.

## Repository Map

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit app entry point |
| `src/provenai/` | Core ProvenAI package |
| `src/provenai/retrieval/` | Corpus, embeddings, indexing, and search |
| `src/provenai/models/` | Answer generation backends |
| `src/provenai/attribution/` | Citation extraction and faithfulness audit |
| `src/provenai/ablation/` | Leave-one-resource-out influence engine |
| `src/provenai/mcp/` | MCP resources, tools, identity, lineage, and tracing |
| `src/provenai/evaluation/` | Evaluation runner and metrics |
| `scripts/` | Pipeline and verification commands |
| `tests/` | Unit and integration tests |
| `docs/` | Reports, project notes, and implementation documentation |
| `deliverables/poster/` | Final poster PDF and README preview image |

## Key Documents

- [Final submission](docs/PROVENAI_FINAL_SUBMISSION.md)
- [Complete report](docs/PROVENAI_COMPLETE_REPORT.md)
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md)
- [Data audit](docs/DATA_AUDIT.md)
- [MCP foundation notes](docs/MCP_FOUNDATION.md)

## Validation

Run the local test suite with:

```bash
PYTHONPATH=src python3 -m pytest -q
```

Current result:

```text
85 passed, 7 skipped
```

## Project Info

Graduate capstone project for the University of Arizona Department of Information Science.

**Project by:** Mohammad Faizan  
**Project professor:** Dalal Alharthi
