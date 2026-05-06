# Data Audit

## Documents reviewed

- `Proposal.pdf`
- `Master Project Document (The _Live_ Doc).docx`
- `data/raw/fullwiki-2/.../dataset_info.json`
- `data/raw/fullwiki-2/.../distractor/.../dataset_info.json`

## Compatibility verdict

The dataset already present in the repository is compatible with the project direction described in the master project document:

- The project is built around HotpotQA for multi-hop QA.
- The preferred evaluation setting is `distractor`.
- The cached data includes both `fullwiki` and nested `distractor` metadata.
- The dataset schema contains the fields needed to start: `question`, `answer`, `supporting_facts`, and `context`.

## Important caveat

The current raw data is stored as Hugging Face Arrow cache artifacts, not as a clean project-owned dataset export. That means the repo can start implementation immediately, but data loading and reproducibility will be cleaner if the first build step converts the chosen split into stable local outputs such as:

- JSONL question-answer records
- normalized evidence documents
- retrieval corpus tables
- dev and test manifests

## Additional raw data recommended

The current raw data is enough to begin the first version of the project, but a few additions will make the implementation stronger:

1. A normalized export of the `distractor` split.
2. A small curated development subset for fast iteration and dashboard demos.
3. Optional full Wikipedia or HotpotQA fullwiki evidence corpus if experiments will compare closed-context retrieval versus open-corpus retrieval.
4. Model cards and experiment metadata snapshots for the chosen LLM and embedding model.

## What is not strictly required on day one

- Extra labels beyond HotpotQA supporting facts
- Human annotations for influence classes
- Additional QA datasets

These can be added later if the thesis expands beyond HotpotQA.

