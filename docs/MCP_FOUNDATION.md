# ProvenAI MCP Foundation

Phases 1 through 5 introduce a real MCP server foundation, a dataset-backed HotpotQA provider, persisted JSON-RPC tracing, stable resource lineage, and report/dashboard explainability integration. The interactive dashboard now routes Phase 3 retrieval through the live local MCP server.

## What is implemented now

- a new `provenai.mcp` package
- a runnable MCP server entrypoint at `scripts/run_mcp_server.py`
- static introspection tools
- static resources for server metadata, tool catalog, resource catalog, and the processed HotpotQA manifest
- dataset-backed `tool/call` handlers for examples, supporting facts, evidence docs, and retrieval
- dataset-backed `resource/read` handlers for examples, supporting facts, and evidence docs
- JSON-RPC request/response tracing persisted to `reports/mcp_traces/`
- audit logs for `tools/call` and `resources/read` interactions
- a trace-status tool plus a trace metadata resource for replay/debugging
- deterministic resource UUIDs, URIs, and trace tags for MCP-returned HotpotQA artifacts
- a persisted trace graph that links MCP requests, search queries, and returned resources
- Phase 3/4/5 reports with answer-to-resource lineage
- Streamlit TraceMap views for lineage inspection during interactive runs
- Streamlit Phase 3 retrieval that uses real MCP `tool/call` traffic for open questions and dataset-example context selection

## Current scope

The current server is intentionally scoped to processed HotpotQA assets. Example selection still loads from local processed JSONL for the UI picker, but once you run a query the dashboard now uses the MCP server for retrieval and example-context reads.

## Run command

```bash
PYTHONPATH=src python3 scripts/run_mcp_server.py
```

The default transport is `stdio`, which is the intended starting point for local MCP host integrations.

## Exposed tools

- `ping`
- `get_phase1_status`
- `get_dataset_manifest_summary`
- `get_example`
- `get_supporting_facts`
- `get_example_evidence_document`
- `get_evidence_document`
- `search_hotpotqa`
- `get_trace_session_status`
- `get_trace_graph`

## Exposed resources

- `provenai://foundation/server`
- `provenai://foundation/tools`
- `provenai://foundation/resources`
- `provenai://foundation/tracing`
- `provenai://foundation/trace-graph`
- `hotpotqa://manifest`
- `hotpotqa://example/{example_id}`
- `hotpotqa://supporting-facts/{example_id}`
- `hotpotqa://example-evidence/{example_id}/{doc_index}`
- `hotpotqa://evidence/{corpus_id}`
- `hotpotqa://evidence/{backend}/{corpus_id}`
