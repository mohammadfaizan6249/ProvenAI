"""Interactive Streamlit app for running and inspecting ProvenAI."""

from __future__ import annotations

import html
import json
from pathlib import Path
import re

from provenai.attribution.citation_audit import audit_report
from provenai.ablation.engine import build_ablation_report
from provenai.config.settings import apply_runtime_overrides, load_settings
from provenai.evaluation.runner import build_open_query_report, build_phase3_report
from provenai.retrieval.corpus import load_jsonl


_CURATED_EXAMPLE_IDS: dict[str, list[str]] = {
    "dev_small": [
        "5ae26197554299495565da51",  # Taylor Swift
        "5a82c51055429966c78a6a8d",  # Michael Jackson
        "5a7349125542994cef4bc505",  # Jackie Chan
        "5a84de5f5542991dd0999e07",  # Jackson, Mississippi
        "5ab5c8c5554299637185c60d",  # Russia / historical figures
    ],
    "validation": [
        "5ab3b0bf5542992ade7c6e39",  # Guns N Roses / Arnold Schwarzenegger
        "5adddccd5542997dc7907069",  # Apple
        "5ae73c065542991e8301cc18",  # Eminem / Rihanna
        "5ab5ed505542997d4ad1f255",  # The Beatles
        "5a7f113d55429934daa2fcbe",  # Reggie Jackson
        "5ae37c765542992f92d822d4",  # James Gunn / Shakespeare
        "5adffe7155429906c02daa9e",  # When Harry Met Sally
        "5adbfbd555429947ff173893",  # Kelly Osbourne
    ],
}


def main() -> None:
    """Launch the interactive research app."""
    import pandas as pd
    import streamlit as st

    settings = load_settings()
    from provenai.retrieval.build_index import build_phase2_index

    processed_dir = Path(settings["paths"]["processed_data_dir"])
    index_dir = Path(settings["paths"]["index_dir"])
    variant = settings["project"]["dataset_variant"]

    st.set_page_config(page_title="ProvenAI App", layout="wide")
    _inject_streamlit_styles(st)
    st.markdown(_build_app_header_html(), unsafe_allow_html=True)

    if "index_build" not in st.session_state:
        st.session_state["index_build"] = None

    st.sidebar.markdown(_build_sidebar_header_html(), unsafe_allow_html=True)
    query_mode = st.sidebar.radio(
        "Query Mode",
        options=["Example", "Open Question"],
        index=0,
        help="Use dataset examples for labeled evaluation or ask a free-text question against the FAISS index.",
    )
    source = st.sidebar.selectbox(
        "Example Source",
        options=["dev_small", "validation"],
        index=1,
        help="Use dev_small for quick runs or validation for a larger pool.",
    )
    example_collection = st.sidebar.selectbox(
        "Example Collection",
        options=["Featured", "All"],
        index=0,
        disabled=query_mode == "Open Question",
        help="Featured shows a curated set of more recognizable HotpotQA questions; All shows the full source split.",
    )
    available_embedding_backends = _discover_embedding_backends(index_dir, variant)
    current_embedding_backend = "hashing" if "hashing" in available_embedding_backends else settings["retrieval"]["embedding_backend"]
    if current_embedding_backend not in available_embedding_backends:
        available_embedding_backends.append(current_embedding_backend)
    selected_embedding_backend = st.sidebar.selectbox(
        "Embedding Target",
        options=available_embedding_backends,
        index=available_embedding_backends.index(current_embedding_backend),
        help="Uses already-built index artifacts for the selected retrieval backend.",
    )
    active_index_metadata = _load_index_metadata(index_dir, variant, selected_embedding_backend)
    index_size_max = _resolve_index_size_max(index_dir, variant, selected_embedding_backend)
    index_size_min = min(index_size_max, 1000)
    current_index_size = int(
        _active_index_target(active_index_metadata)
        or settings["retrieval"].get("max_corpus_rows", 0)
        or index_size_max
    )
    index_size_override = st.sidebar.slider(
        "Index Size",
        min_value=index_size_min,
        max_value=index_size_max,
        value=min(max(current_index_size, index_size_min), index_size_max),
        step=_index_size_step(index_size_max),
        help="How many canonical corpus documents to include when building the FAISS index.",
    )
    top_k_override = st.sidebar.slider(
        "Top-K Docs",
        min_value=1,
        max_value=20,
        value=int(settings["retrieval"]["top_k"]),
        help="How many retrieved documents to pass into answer generation.",
    )
    available_answer_backends = ["extractive_baseline", "oracle_cited", "mlx", "transformers"]
    current_answer_backend = "mlx"
    if current_answer_backend not in available_answer_backends:
        available_answer_backends.append(current_answer_backend)
    selected_answer_backend = st.sidebar.selectbox(
        "Answer Backend",
        options=available_answer_backends,
        index=available_answer_backends.index(current_answer_backend),
        key="answer_backend_choice_v2",
        help=(
            "`extractive_baseline` is fastest for demos. `mlx` and `transformers` use local model inference "
            "when the required model dependencies are installed."
        ),
    )
    kl_threshold_override = st.sidebar.slider(
        "KL Threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(settings["ablation"]["kl_floor"]),
        step=0.01,
        help="Runtime override for the ablation influence threshold floor.",
    )
    model_setting_key = _resolve_model_setting_key(selected_answer_backend)
    model_id_override = st.sidebar.text_input(
        "Model ID",
        value=str(settings["inference"].get(model_setting_key, "")) if model_setting_key else "",
        disabled=model_setting_key is None,
        help="Overrides the active inference model target for this run only.",
    )
    include_ablation = st.sidebar.checkbox(
        "Run Ablation With Main Run",
        value=False,
        disabled=query_mode == "Open Question",
        help="Ablation requires a labeled dataset example and is disabled for ad hoc questions.",
    )
    if source == "dev_small":
        examples = load_jsonl(processed_dir / f"hotpotqa_{variant}_dev_small.jsonl")
    else:
        examples = load_jsonl(processed_dir / f"hotpotqa_{variant}_validation_examples.jsonl")
    display_examples = _select_dashboard_examples(
        examples=examples,
        source=source,
        collection=example_collection.lower(),
    )

    example_labels = [
        _build_example_option_label(example, index=idx, featured=example["example_id"] in set(_CURATED_EXAMPLE_IDS.get(source, [])))
        for idx, example in enumerate(display_examples)
    ]
    selected_label = st.selectbox(
        "Choose an example",
        options=example_labels,
        disabled=query_mode == "Open Question",
    )
    selected_index = example_labels.index(selected_label)
    example = display_examples[selected_index]
    open_question = st.text_area(
        "Ask a question",
        value="",
        placeholder="Who wrote The Hobbit and what nationality was he?",
        disabled=query_mode == "Example",
        help="This runs open-book retrieval against the Phase 2 FAISS index.",
    )

    if "last_run" not in st.session_state:
        st.session_state["last_run"] = None

    runtime_overrides = {
        "retrieval": {
            "top_k": int(top_k_override),
            "embedding_backend": selected_embedding_backend,
        },
        "ablation": {
            "kl_floor": float(kl_threshold_override),
        },
        "inference": {
            "backend": selected_answer_backend,
        },
    }
    if model_setting_key and model_id_override.strip():
        runtime_overrides["inference"][model_setting_key] = model_id_override.strip()

    index_runtime_overrides = {
        "retrieval": {
            "embedding_backend": selected_embedding_backend,
            "max_corpus_rows": int(index_size_override),
        }
    }
    if st.sidebar.button("Build / Rebuild Index"):
        progress_messages: list[str] = []
        with st.sidebar:
            with st.status("Building retrieval index...", expanded=True) as status:
                try:
                    artifacts = build_phase2_index(
                        settings,
                        runtime_overrides=index_runtime_overrides,
                        progress_callback=lambda message: _record_index_progress(
                            progress_messages,
                            status,
                            message,
                        ),
                    )
                except Exception as exc:
                    status.update(label="Index build failed", state="error", expanded=True)
                    st.session_state["index_build"] = {
                        "ok": False,
                        "backend": selected_embedding_backend,
                        "messages": progress_messages,
                        "error": str(exc),
                    }
                else:
                    status.update(label="Index build complete", state="complete", expanded=False)
                    st.session_state["index_build"] = {
                        "ok": True,
                        "backend": selected_embedding_backend,
                        "messages": progress_messages,
                        "artifacts": artifacts,
                    }
        st.rerun()

    index_build = st.session_state.get("index_build")
    if index_build:
        with st.sidebar:
            if index_build["ok"]:
                st.success(
                    f"Index ready for `{index_build['backend']}` with "
                    f"{index_build['artifacts']['corpus_rows']} corpus rows."
                )
                st.caption(
                    "Index size target: "
                    f"{_format_int(index_build['artifacts'].get('index_limit_applied', index_build['artifacts']['corpus_rows']))}"
                )
                st.caption(
                    "Recall: "
                    f"{index_build['artifacts']['retrieval_metrics']['mean_supporting_fact_title_recall']:.4f}"
                )
            else:
                st.error(f"Index build failed: {index_build['error']}")
            st.caption(f"Sidebar index size target: {_format_int(index_size_override)} docs")
            if index_build.get("messages"):
                st.caption("Latest build steps:")
                for message in index_build["messages"][-5:]:
                    st.write(f"- {message}")
    elif active_index_metadata:
        with st.sidebar:
            st.caption(
                "Active built index: "
                f"{_format_int(_active_corpus_rows(active_index_metadata))} docs"
            )
            if _active_index_target(active_index_metadata) != int(index_size_override):
                st.warning(
                    "Selected index size does not match the built index yet. "
                    "Click `Build / Rebuild Index` to apply the new size."
                )

    run_label = "Ask ProvenAI" if query_mode == "Open Question" else "Run ProvenAI"
    if st.button(run_label, type="primary"):
        if query_mode == "Open Question" and not open_question.strip():
            st.warning("Enter a question before running open-book retrieval.")
        else:
            with st.spinner("Running answer generation and retrieval..."):
                run_settings = apply_runtime_overrides(settings, runtime_overrides)
                if query_mode == "Open Question":
                    phase3 = build_open_query_report(
                        open_question,
                        settings,
                        runtime_overrides=runtime_overrides,
                    )
                    phase4 = None
                    phase5 = None
                    active_example = None
                else:
                    phase3 = build_phase3_report(
                        example,
                        settings,
                        runtime_overrides=runtime_overrides,
                    )
                    phase4 = audit_report(
                        phase3,
                        semantic_threshold=float(run_settings["evaluation"]["semantic_similarity_threshold"]),
                        use_semantic_attribution=bool(
                            run_settings["evaluation"].get("use_semantic_attribution", True)
                        ),
                    )
                    phase5 = (
                        build_ablation_report(phase3, run_settings)
                        if include_ablation
                        else None
                    )
                    active_example = example
                st.session_state["last_run"] = {
                    "example": active_example,
                    "phase3": phase3,
                    "phase4": phase4,
                    "phase5": phase5,
                    "run_settings": run_settings,
                }

    run = st.session_state["last_run"]
    if not run:
        st.info("Choose an example or enter an open question, then run ProvenAI.")
        return

    phase3 = run["phase3"]
    phase4 = run["phase4"]
    phase5 = run["phase5"]
    trace_map = phase3.get("trace_map", {})
    run_settings = run.get("run_settings", settings)
    is_open_query = phase3.get("query_mode") == "open_query"
    cited_docs = _select_retrieved_docs_by_tag(phase3["retrieved_docs"], phase3["citations"])
    active_index_rows = _active_corpus_rows(active_index_metadata)
    active_index_target = _active_index_target(active_index_metadata)
    if active_index_metadata and active_index_target != int(index_size_override):
        st.warning(
            "The current run is using an older built index. "
            f"Active index size: {_format_int(active_index_rows)} docs. "
            f"Requested size: {_format_int(index_size_override)} docs. "
            "Rebuild the index to apply the new target."
        )
    st.markdown(
        _build_run_overview_html(
            phase3=phase3,
            phase4=phase4,
            run_settings=run_settings,
            index_size=active_index_rows,
            is_open_query=is_open_query,
        ),
        unsafe_allow_html=True,
    )

    top_left, top_right = st.columns([2, 1])
    with top_left:
        st.subheader("Question")
        st.markdown(_build_question_card_html(phase3["question"]), unsafe_allow_html=True)
        st.subheader("Final Answer")
        st.markdown(
            _build_answer_card_html(
                final_answer=phase3["final_answer"],
                fidelity_score_percent=(phase4["fidelity_score_percent"] if phase4 else None),
                verdict=(phase4["verdict"] if phase4 else None),
                is_open_query=is_open_query,
            ),
            unsafe_allow_html=True,
        )
        st.subheader("Explanation")
        st.markdown(_build_explanation_card_html(phase3["evidence_summary"]), unsafe_allow_html=True)
        st.subheader("Reasoning Chain")
        if phase3.get("reasoning_chain"):
            for index, step in enumerate(phase3["reasoning_chain"], start=1):
                st.markdown(_build_reasoning_step_html(index, step), unsafe_allow_html=True)
        else:
            st.markdown(
                _build_empty_state_card_html("No structured reasoning chain was returned."),
                unsafe_allow_html=True,
            )
    with top_right:
        st.subheader("Key Metrics")
        metric_cards = [
            ("Retrieval Mode", "Open Book" if is_open_query else "Example"),
            ("Context Transport", str(phase3.get("context_transport", "local")).upper()),
            ("Top-K Docs", str(int(run_settings["retrieval"]["top_k"]))),
            ("Embedder", str(run_settings["retrieval"]["embedding_backend"])),
            ("Index Size", _format_int(active_index_rows)),
        ]
        if phase4:
            metric_cards.extend(
                [
                    ("Fidelity Score", f"{phase4['fidelity_score_percent']:.2f}%"),
                    ("Audit Verdict", str(phase4["verdict"])),
                    ("Semantic F1", f"{phase4['metrics']['semantic_f1']:.4f}"),
                ]
            )
        else:
            metric_cards.extend(
                [
                    ("Fidelity Score", "N/A"),
                    ("Audit Verdict", "N/A"),
                    ("Semantic F1", "N/A"),
                ]
            )
        metric_cards.append(("Citations", str(len(phase3["citations"]))))
        if phase5:
            metric_cards.append(("Ablation Docs", str(phase5["summary"]["documents_tested"])))
        for label, value in metric_cards:
            st.markdown(_build_metric_card_html(label, value), unsafe_allow_html=True)
        st.subheader("Citation Pills")
        if cited_docs:
            st.markdown(_build_citation_pill_row_html(cited_docs), unsafe_allow_html=True)
            st.caption("Click a pill to jump to its source preview below.")
        else:
            st.markdown(
                _build_empty_state_card_html("This answer does not currently include inline citations."),
                unsafe_allow_html=True,
            )

    sources_tab, all_docs_tab, influence_tab, chain_tab, trace_tab, export_tab = st.tabs(
        ["SOURCES", "ALL DOCS", "INFLUENCE", "EVIDENCE CHAIN", "TRACE MAP", "EXPORT"]
    )

    with sources_tab:
        if is_open_query:
            st.caption("Open question retrieval is using the FAISS corpus rather than the selected example context.")
        else:
            st.write("Gold answer:", phase3["gold_answer"])
            st.write("Supporting fact titles:", ", ".join(phase3["supporting_fact_titles"]))
        st.write("Citations:", ", ".join(phase3["citations"]) if phase3["citations"] else "none")
        if cited_docs:
            st.subheader("Cited Source Previews")
            for document in cited_docs:
                st.markdown(_build_source_card_html(document, cited=True), unsafe_allow_html=True)
        else:
            st.markdown(
                _build_empty_state_card_html("No source cards are highlighted yet because the answer has no citations."),
                unsafe_allow_html=True,
            )

    with all_docs_tab:
        docs_df = pd.DataFrame(phase3["retrieved_docs"])
        st.subheader("Retrieved Documents")
        st.dataframe(
            docs_df[["tag", "title", "score", "supporting_fact_hits", "sentence_count"]],
            width="stretch",
        )
        st.subheader("Document Previews")
        for document in phase3["retrieved_docs"]:
            st.markdown(
                _build_source_card_html(document, cited=document["tag"] in phase3["citations"]),
                unsafe_allow_html=True,
            )

    with influence_tab:
        if phase5:
            st.markdown(
                _build_influence_summary_card_html(
                    phase5["summary"]["verdict_counts"],
                    phase5["summary"]["mean_influence_proxy_score"],
                    phase5["threshold_score"],
                ),
                unsafe_allow_html=True,
            )
            st.caption(phase5["scoring_note"])
            execution = phase5.get("execution", {})
            if execution:
                st.caption(
                    "Execution: "
                    f"batch_size={execution.get('batch_size')} | workers={execution.get('parallel_workers')}"
                )
            for row in phase5["ablation_rows"]:
                st.markdown(_build_influence_row_html(row, phase5["threshold_score"]), unsafe_allow_html=True)
            st.subheader("Audit Snapshot")
            if phase4:
                metrics_df = pd.DataFrame(_build_audit_metric_rows(phase4["metrics"]))
                st.dataframe(metrics_df, width="stretch")
                st.write(
                    "Unsupported citations:",
                    ", ".join(phase4["unsupported_citation_tags"]) if phase4["unsupported_citation_tags"] else "none",
                )
                st.write(
                    "Missed supporting titles:",
                    ", ".join(phase4["missed_supporting_titles"]) if phase4["missed_supporting_titles"] else "none",
                )
            else:
                st.info("Audit metrics are only available for labeled dataset examples.")
        elif is_open_query:
            st.info("Ablation is disabled for open questions because there is no backing labeled example.")
        else:
            st.info("Ablation was not run yet for this example.")
            if st.button("Run Ablation Now"):
                with st.status("Running ablation for the current example...", expanded=True) as status:
                    messages: list[str] = []
                    phase5 = build_ablation_report(
                        phase3,
                        run_settings,
                        progress_callback=lambda message: _record_ablation_progress(messages, status, message),
                    )
                    status.update(label="Ablation complete", state="complete", expanded=False)
                    st.session_state["last_run"]["phase5"] = phase5
                st.rerun()

    with chain_tab:
        st.subheader("Reasoning Steps")
        if phase3.get("reasoning_chain"):
            for index, step in enumerate(phase3["reasoning_chain"], start=1):
                st.markdown(_build_reasoning_step_html(index, step), unsafe_allow_html=True)
        else:
            st.markdown(
                _build_empty_state_card_html("No structured reasoning chain was returned."),
                unsafe_allow_html=True,
            )
        st.subheader("Evidence Chain")
        answer_lineage = phase3.get("answer_resource_lineage", [])
        if answer_lineage:
            for lineage_item in answer_lineage:
                st.markdown(_build_trace_lineage_card_html(lineage_item), unsafe_allow_html=True)
        else:
            evidence_chain_docs = cited_docs or phase3["retrieved_docs"][: min(3, len(phase3["retrieved_docs"]))]
            if evidence_chain_docs:
                for document in evidence_chain_docs:
                    st.markdown(_build_chain_link_card_html(document), unsafe_allow_html=True)
            else:
                st.markdown(
                    _build_empty_state_card_html("No evidence chain is available for this run."),
                    unsafe_allow_html=True,
                )

    with trace_tab:
        st.subheader("TraceMap Summary")
        if trace_map:
            st.markdown(_build_trace_map_summary_card_html(trace_map), unsafe_allow_html=True)
            lineage_rows = _build_trace_lineage_rows(trace_map.get("answer_resource_lineage", []))
            if lineage_rows:
                st.subheader("Answer-To-Resource Lineage")
                st.dataframe(pd.DataFrame(lineage_rows), width="stretch")
            else:
                st.markdown(
                    _build_empty_state_card_html("No answer-to-resource lineage is available for this run."),
                    unsafe_allow_html=True,
                )
            if trace_map.get("nodes"):
                st.subheader("TraceMap Nodes")
                st.dataframe(pd.DataFrame(trace_map["nodes"]), width="stretch")
            if trace_map.get("edges"):
                st.subheader("TraceMap Edges")
                st.dataframe(pd.DataFrame(trace_map["edges"]), width="stretch")
        else:
            st.markdown(
                _build_empty_state_card_html("TraceMap data is not available for this run."),
                unsafe_allow_html=True,
            )

    with export_tab:
        st.subheader("Export Artifacts")
        export_bundle = {
            "phase3": phase3,
            "phase4": phase4,
            "phase5": phase5,
            "run_settings": run_settings,
        }
        st.download_button(
            "Download Combined Run JSON",
            data=json.dumps(export_bundle, indent=2, ensure_ascii=True),
            file_name=f"{phase3['example_id']}_provenai_export.json",
            mime="application/json",
            width="stretch",
        )
        st.download_button(
            "Download Run Report HTML",
            data=_build_run_report_html(export_bundle),
            file_name=f"{phase3['example_id']}_provenai_report.html",
            mime="text/html",
            width="stretch",
        )
        st.download_button(
            "Download Phase 3 Report",
            data=json.dumps(phase3, indent=2, ensure_ascii=True),
            file_name=f"{phase3['example_id']}_phase3.json",
            mime="application/json",
            width="stretch",
        )
        if phase4:
            st.download_button(
                "Download Audit Report",
                data=json.dumps(phase4, indent=2, ensure_ascii=True),
                file_name=f"{phase3['example_id']}_phase4.json",
                mime="application/json",
                width="stretch",
            )
        if phase5:
            st.download_button(
                "Download Influence Report",
                data=json.dumps(phase5, indent=2, ensure_ascii=True),
                file_name=f"{phase3['example_id']}_phase5.json",
                mime="application/json",
                width="stretch",
            )
        st.subheader("Prompt")
        st.code(phase3["prompt"], language="text")
        if phase3.get("raw_model_output"):
            st.subheader("Raw Model Output")
            st.code(str(phase3["raw_model_output"]), language="text")


def _build_run_report_html(export_bundle: dict[str, object]) -> str:
    """Build a portable HTML report for the current dashboard run."""
    phase3 = export_bundle["phase3"]
    phase4 = export_bundle.get("phase4")
    phase5 = export_bundle.get("phase5")
    run_settings = export_bundle.get("run_settings", {})

    assert isinstance(phase3, dict)
    assert phase4 is None or isinstance(phase4, dict)
    assert phase5 is None or isinstance(phase5, dict)
    assert isinstance(run_settings, dict)

    title = f"ProvenAI Report - {phase3.get('example_id', 'run')}"
    retrieved_docs = phase3.get("retrieved_docs", [])
    citations = phase3.get("citations", [])
    reasoning_chain = phase3.get("reasoning_chain", [])
    escaped_question = html.escape(str(phase3.get("question", "")))
    escaped_answer = _render_citations_for_report(str(phase3.get("final_answer", "")))
    escaped_summary = html.escape(str(phase3.get("evidence_summary", "")))

    metrics_rows = [
        ("Backend", str(phase3.get("backend", ""))),
        ("Model", str(phase3.get("model_name", "N/A"))),
        ("Retrieval Mode", str(phase3.get("retrieval_mode", phase3.get("query_mode", "")))),
        ("Context Transport", str(phase3.get("context_transport", "local"))),
        ("Citations", ", ".join(str(tag) for tag in citations) if citations else "None"),
    ]
    retrieval_settings = run_settings.get("retrieval", {}) if isinstance(run_settings, dict) else {}
    if isinstance(retrieval_settings, dict):
        metrics_rows.extend(
            [
                ("Top-K Docs", str(retrieval_settings.get("top_k", "N/A"))),
                ("Embedder", str(retrieval_settings.get("embedding_backend", "N/A"))),
            ]
        )
    if phase4:
        metrics_rows.extend(
            [
                ("Fidelity Score", f"{float(phase4['fidelity_score_percent']):.2f}%"),
                ("Audit Verdict", str(phase4["verdict"])),
                ("Semantic F1", f"{float(phase4['metrics']['semantic_f1']):.4f}"),
            ]
        )
    if phase5:
        metrics_rows.extend(
            [
                ("Influence Threshold", f"{float(phase5['threshold_score']):.4f}"),
                ("Ablation Docs", str(phase5["summary"]["documents_tested"])),
                (
                    "Mean Influence Proxy",
                    f"{float(phase5['summary']['mean_influence_proxy_score']):.4f}",
                ),
            ]
        )

    metrics_html = "\n".join(
        "<tr>"
        f"<th>{html.escape(label)}</th>"
        f"<td>{html.escape(value)}</td>"
        "</tr>"
        for label, value in metrics_rows
    )
    reasoning_html = (
        "\n".join(
            f"<li>{html.escape(str(step))}</li>"
            for step in reasoning_chain
        )
        if reasoning_chain
        else "<li>No structured reasoning chain was returned.</li>"
    )
    docs_html = _build_retrieved_docs_report_html(
        retrieved_docs if isinstance(retrieved_docs, list) else [],
        set(str(tag) for tag in citations),
    )
    audit_html = _build_audit_report_html(phase4)
    influence_html = _build_influence_report_html(phase5)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #172033;
      --muted: #647086;
      --blue: #0b58d0;
      --teal: #008c95;
      --red: #b91c1c;
      --gold: #b7791f;
      --paper: #ffffff;
      --line: #d8dfeb;
      --wash: #f5f8fc;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--wash);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.55;
    }}
    main {{
      width: min(1120px, calc(100% - 32px));
      margin: 32px auto;
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: hidden;
      box-shadow: 0 18px 60px rgba(23, 32, 51, 0.08);
    }}
    header {{
      padding: 34px 38px;
      color: white;
      background: linear-gradient(135deg, #072b72 0%, #0b58d0 42%, #0097a7 100%);
    }}
    h1, h2, h3 {{ margin: 0; line-height: 1.15; }}
    h1 {{ font-size: 34px; letter-spacing: 0; }}
    h2 {{
      margin-top: 32px;
      padding-bottom: 8px;
      border-bottom: 2px solid var(--line);
      font-size: 22px;
    }}
    h3 {{ margin-top: 18px; font-size: 17px; }}
    .subtitle {{ margin: 10px 0 0; color: rgba(255,255,255,0.86); }}
    .content {{ padding: 32px 38px 42px; }}
    .question {{
      margin-top: 18px;
      padding: 18px 20px;
      border-left: 5px solid var(--blue);
      background: #eef5ff;
      border-radius: 10px;
      font-size: 18px;
      font-weight: 700;
    }}
    .answer {{
      padding: 20px;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: white;
      font-size: 18px;
    }}
    .citation {{
      display: inline-block;
      margin: 0 2px;
      padding: 1px 7px;
      border-radius: 999px;
      background: #dff7fb;
      color: #006977;
      font-weight: 800;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 14px;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      width: 230px;
      color: var(--muted);
      font-weight: 700;
    }}
    .doc, .influence {{
      margin-top: 14px;
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: #fff;
    }}
    .doc.cited {{ border-color: #54c2d0; background: #f0fcfe; }}
    .tag {{
      display: inline-block;
      margin-right: 8px;
      color: white;
      background: var(--blue);
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 800;
    }}
    .muted {{ color: var(--muted); }}
    .verdict {{
      display: inline-block;
      margin-left: 8px;
      padding: 2px 9px;
      border-radius: 999px;
      background: #eef2ff;
      color: #3730a3;
      font-size: 12px;
      font-weight: 800;
    }}
    .bar {{
      height: 10px;
      margin: 10px 0 4px;
      border-radius: 999px;
      background: #e8edf5;
      overflow: hidden;
    }}
    .fill {{
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #0b58d0, #00a6a6);
    }}
    footer {{
      padding: 20px 38px;
      background: #f7f9fc;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: 13px;
    }}
    @media print {{
      body {{ background: white; }}
      main {{
        width: 100%;
        margin: 0;
        border: 0;
        border-radius: 0;
        box-shadow: none;
      }}
      .doc, .influence, table {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>ProvenAI Run Report</h1>
      <p class="subtitle">Evidence retrieval, citation audit, and resource influence summary</p>
    </header>
    <section class="content">
      <h2>Question</h2>
      <div class="question">{escaped_question}</div>

      <h2>Final Answer</h2>
      <div class="answer">{escaped_answer}</div>

      <h2>Evidence Summary</h2>
      <p>{escaped_summary}</p>

      <h2>Run Metrics</h2>
      <table>{metrics_html}</table>

      <h2>Reasoning Chain</h2>
      <ol>{reasoning_html}</ol>

      {audit_html}
      {influence_html}

      <h2>Retrieved Documents</h2>
      {docs_html}
    </section>
    <footer>
      Generated by the ProvenAI dashboard. Open this file in a browser and use Print or Save as PDF for a PDF copy.
    </footer>
  </main>
</body>
</html>
"""


def _render_citations_for_report(text: str) -> str:
    """Escape answer text and style inline citation tags."""
    parts: list[str] = []
    cursor = 0
    for match in re.finditer(r"\[R\d+\]", text):
        parts.append(html.escape(text[cursor : match.start()]))
        tag = html.escape(match.group(0))
        parts.append(f"<span class='citation'>{tag}</span>")
        cursor = match.end()
    parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def _build_retrieved_docs_report_html(docs: list[object], cited_tags: set[str]) -> str:
    """Render retrieved document previews for the portable report."""
    if not docs:
        return "<p class='muted'>No retrieved documents were available for this run.</p>"
    cards = []
    for raw_doc in docs:
        if not isinstance(raw_doc, dict):
            continue
        tag = str(raw_doc.get("tag", ""))
        cited_class = " cited" if tag in cited_tags else ""
        title = html.escape(str(raw_doc.get("title", "Untitled source")))
        text = html.escape(_truncate_text(str(raw_doc.get("text", "")), 700))
        score = raw_doc.get("score", "N/A")
        cards.append(
            f"<article class='doc{cited_class}'>"
            f"<h3><span class='tag'>{html.escape(tag)}</span>{title}</h3>"
            f"<p class='muted'>Score: {html.escape(str(score))}</p>"
            f"<p>{text}</p>"
            "</article>"
        )
    return "\n".join(cards) if cards else "<p class='muted'>No document previews were available.</p>"


def _build_audit_report_html(phase4: dict[str, object] | None) -> str:
    """Render citation audit metrics for the portable report."""
    if not phase4:
        return "<h2>Citation Audit</h2><p class='muted'>Citation audit is only available for labeled dataset examples.</p>"
    metrics = phase4.get("metrics", {})
    metrics = metrics if isinstance(metrics, dict) else {}
    rows = [
        ("Verdict", str(phase4.get("verdict", "N/A"))),
        ("Fidelity Score", f"{float(phase4.get('fidelity_score_percent', 0.0)):.2f}%"),
        ("Exact Precision", f"{float(metrics.get('exact_precision', 0.0)):.4f}"),
        ("Exact Recall", f"{float(metrics.get('exact_recall', 0.0)):.4f}"),
        ("Exact F1", f"{float(metrics.get('exact_f1', 0.0)):.4f}"),
        ("Semantic F1", f"{float(metrics.get('semantic_f1', 0.0)):.4f}"),
        (
            "Unsupported Citations",
            ", ".join(str(tag) for tag in phase4.get("unsupported_citation_tags", [])) or "None",
        ),
        (
            "Missed Supporting Titles",
            ", ".join(str(title) for title in phase4.get("missed_supporting_titles", [])) or "None",
        ),
    ]
    table = "\n".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(value)}</td></tr>"
        for label, value in rows
    )
    return f"<h2>Citation Audit</h2><table>{table}</table>"


def _build_influence_report_html(phase5: dict[str, object] | None) -> str:
    """Render influence analysis rows for the portable report."""
    if not phase5:
        return (
            "<h2>Influence Analysis</h2>"
            "<p class='muted'>Influence analysis was not run for this dashboard result.</p>"
        )
    summary = phase5.get("summary", {})
    summary = summary if isinstance(summary, dict) else {}
    verdict_counts = summary.get("verdict_counts", {})
    verdict_counts = verdict_counts if isinstance(verdict_counts, dict) else {}
    threshold = float(phase5.get("threshold_score", 0.0))
    rows = phase5.get("ablation_rows", [])
    rows = rows if isinstance(rows, list) else []
    counts = ", ".join(
        f"{label}: {count}"
        for label, count in verdict_counts.items()
    ) or "No verdict counts available"
    row_html = []
    for raw_row in rows:
        if not isinstance(raw_row, dict):
            continue
        score = float(raw_row.get("influence_proxy_score", 0.0))
        width = min(max(score, 0.0), 1.0) * 100
        row_html.append(
            "<article class='influence'>"
            f"<h3><span class='tag'>{html.escape(str(raw_row.get('tag', '')))}</span>"
            f"{html.escape(str(raw_row.get('title', 'Untitled source')))}"
            f"<span class='verdict'>{html.escape(str(raw_row.get('verdict', 'N/A')))}</span></h3>"
            f"<div class='bar'><div class='fill' style='width:{width:.1f}%'></div></div>"
            f"<p class='muted'>Influence proxy: {score:.4f} | threshold: {threshold:.4f} | "
            f"answer shift: {float(raw_row.get('answer_shift', 0.0)):.4f} | "
            f"citation shift: {float(raw_row.get('citation_shift', 0.0)):.4f}</p>"
            "</article>"
        )
    return (
        "<h2>Influence Analysis</h2>"
        f"<p>{html.escape(counts)}</p>"
        f"<p class='muted'>{html.escape(str(phase5.get('scoring_note', '')))}</p>"
        + ("\n".join(row_html) if row_html else "<p class='muted'>No influence rows were available.</p>")
    )


def _truncate_text(text: str, limit: int) -> str:
    """Trim long text blocks for cleaner app display."""
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _inject_streamlit_styles(st_module: object) -> None:
    """Inject a compact visual system for answer and citation cards."""
    st_module.markdown(
        """
        <style>
        :root {
            --provenai-paper: #fffdf8;
            --provenai-paper-2: #f7f1e7;
            --provenai-ink: #1f1913;
            --provenai-muted: #6f5b45;
            --provenai-accent: #1d5c63;
            --provenai-accent-soft: #d7ebe9;
            --provenai-gold: #c28a2c;
            --provenai-line: #d7d2c7;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(29, 92, 99, 0.08), transparent 28%),
                radial-gradient(circle at top right, rgba(194, 138, 44, 0.10), transparent 22%),
                linear-gradient(180deg, #fcfaf5 0%, #f6f0e6 48%, #f2eadf 100%);
            color: var(--provenai-ink);
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }
        div[data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(255, 251, 244, 0.96) 0%, rgba(243, 233, 218, 0.98) 100%);
            border-right: 1px solid rgba(125, 98, 68, 0.12);
        }
        div[data-testid="stSidebar"] > div {
            padding-top: 1.2rem;
        }
        .stSelectbox label,
        .stTextArea label,
        .stTextInput label,
        .stRadio label,
        .stCheckbox label,
        .stSlider label,
        .stNumberInput label,
        .stMultiSelect label {
            color: var(--text-color) !important;
        }
        .stSelectbox label p,
        .stTextArea label p,
        .stTextInput label p,
        .stRadio label p,
        .stCheckbox label p,
        .stSlider label p,
        .stNumberInput label p,
        .stMultiSelect label p {
            color: var(--text-color) !important;
            opacity: 0.96;
        }
        .stSelectbox [data-baseweb="select"] > div,
        .stMultiSelect [data-baseweb="select"] > div,
        .stTextArea textarea,
        .stTextInput input,
        .stNumberInput input {
            background: var(--secondary-background-color) !important;
            color: var(--text-color) !important;
            border-color: color-mix(in srgb, var(--text-color) 14%, transparent) !important;
        }
        .stSelectbox [data-baseweb="select"] * {
            color: var(--text-color) !important;
        }
        .stTextArea textarea,
        .stTextInput input,
        .stNumberInput input {
            -webkit-text-fill-color: var(--text-color) !important;
            caret-color: var(--text-color) !important;
        }
        .stTextArea textarea::placeholder,
        .stTextInput input::placeholder,
        .stNumberInput input::placeholder {
            color: var(--text-color) !important;
            opacity: 0.55;
        }
        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(180deg, #1d5c63 0%, #18484e 100%);
            color: #fffaf1;
            border: none;
            border-radius: 999px;
            padding: 0.6rem 1rem;
            font-weight: 700;
            box-shadow: 0 10px 24px rgba(29, 92, 99, 0.22);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: linear-gradient(180deg, #236d75 0%, #1d5c63 100%);
            color: #fffaf1;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            padding: 0.35rem;
            border-radius: 999px;
            background: rgba(255, 248, 237, 0.92);
            border: 1px solid rgba(125, 98, 68, 0.12);
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.55rem 1rem;
            color: var(--provenai-muted);
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            font-size: 0.76rem;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(180deg, #1d5c63 0%, #18484e 100%) !important;
            color: #fff9ef !important;
        }
        @keyframes provenai-fade-up {
            from {
                opacity: 0;
                transform: translateY(10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        .provenai-card {
            border: 1px solid #d7d2c7;
            border-radius: 18px;
            background: linear-gradient(180deg, #fffdf8 0%, #f6f0e6 100%);
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 30px rgba(65, 44, 25, 0.08);
            margin-bottom: 0.85rem;
            animation: provenai-fade-up 0.32s ease;
        }
        .provenai-card.answer {
            border-color: #d7b98a;
            background: linear-gradient(180deg, #fff7eb 0%, #f7ead6 100%);
        }
        .provenai-card.question {
            background: linear-gradient(180deg, #fcfaf5 0%, #f4efe5 100%);
        }
        .provenai-kicker {
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #7a5a35;
            margin-bottom: 0.55rem;
            font-weight: 700;
        }
        .provenai-answer-text, .provenai-body-text {
            color: #1f1913;
            line-height: 1.75;
            font-size: 1rem;
        }
        .provenai-answer-text {
            font-size: 1.12rem;
            font-weight: 600;
        }
        .provenai-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.8rem;
        }
        .provenai-badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.28rem 0.7rem;
            font-size: 0.82rem;
            font-weight: 700;
            background: #e7efe7;
            color: #1f5c39;
        }
        .provenai-badge.neutral {
            background: #ece6dc;
            color: #6a563e;
        }
        .provenai-step {
            display: grid;
            grid-template-columns: 2rem 1fr;
            gap: 0.8rem;
            align-items: start;
        }
        .provenai-step-number {
            width: 2rem;
            height: 2rem;
            border-radius: 999px;
            background: #1d5c63;
            color: #fff8ef;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            margin-top: 0.05rem;
        }
        .citation-pill {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 0.12rem 0.5rem;
            margin: 0 0.15rem;
            border-radius: 999px;
            background: #1d5c63;
            color: #fff8ef !important;
            text-decoration: none !important;
            font-weight: 700;
            font-size: 0.83rem;
            box-shadow: inset 0 -1px 0 rgba(255, 255, 255, 0.15);
        }
        .citation-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }
        .source-card {
            border: 1px solid #ddd3c2;
            border-radius: 16px;
            background: #fffdf9;
            padding: 0.9rem 1rem;
            margin-bottom: 0.8rem;
        }
        .source-card.cited {
            border-left: 6px solid #1d5c63;
            background: linear-gradient(180deg, #fffdf9 0%, #f3f7f6 100%);
        }
        .source-meta {
            font-size: 0.82rem;
            color: #695641;
            margin-top: 0.45rem;
        }
        .provenai-hero {
            position: relative;
            overflow: hidden;
            border-radius: 28px;
            padding: 1.45rem 1.55rem;
            margin-bottom: 1.2rem;
            background:
                radial-gradient(circle at top right, rgba(255, 222, 174, 0.28), transparent 22%),
                linear-gradient(135deg, #173e43 0%, #1d5c63 55%, #a96b1f 100%);
            color: #fffaf1;
            box-shadow: 0 22px 44px rgba(34, 49, 51, 0.20);
        }
        .provenai-hero-title {
            font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, Georgia, serif;
            font-size: 2.15rem;
            line-height: 1.05;
            margin: 0 0 0.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .provenai-hero-copy {
            max-width: 52rem;
            color: rgba(255, 250, 241, 0.88);
            line-height: 1.65;
            font-size: 1rem;
        }
        .provenai-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 0.95rem;
        }
        .provenai-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.34rem 0.7rem;
            border-radius: 999px;
            background: rgba(255, 250, 241, 0.14);
            border: 1px solid rgba(255, 250, 241, 0.16);
            color: #fffaf1;
            font-size: 0.8rem;
            font-weight: 700;
            backdrop-filter: blur(6px);
        }
        .provenai-overview {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.75rem;
            margin: 0 0 1rem;
        }
        .provenai-overview-card {
            border-radius: 18px;
            border: 1px solid rgba(125, 98, 68, 0.12);
            background: linear-gradient(180deg, rgba(255, 251, 244, 0.94) 0%, rgba(243, 234, 221, 0.94) 100%);
            padding: 0.85rem 0.95rem;
            box-shadow: 0 10px 26px rgba(65, 44, 25, 0.06);
            animation: provenai-fade-up 0.32s ease;
        }
        .provenai-overview-label {
            color: var(--provenai-muted);
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .provenai-overview-value {
            color: var(--provenai-ink);
            font-size: 1rem;
            line-height: 1.45;
            font-weight: 700;
        }
        .provenai-sidebar-card {
            border: 1px solid rgba(255, 250, 241, 0.10);
            border-radius: 20px;
            padding: 0.95rem 1rem;
            margin: 0 0 1rem;
            background: linear-gradient(180deg, #20464b 0%, #1d5c63 100%);
            color: #fffaf1;
            box-shadow: 0 18px 36px rgba(29, 92, 99, 0.18);
        }
        .provenai-sidebar-card .title {
            font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, Georgia, serif;
            font-size: 1.2rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .provenai-sidebar-card .copy {
            color: rgba(255, 250, 241, 0.82);
            line-height: 1.55;
            font-size: 0.9rem;
        }
        .provenai-metric-card {
            border-radius: 16px;
            border: 1px solid rgba(125, 98, 68, 0.16);
            background: linear-gradient(180deg, rgba(255, 251, 244, 0.92) 0%, rgba(242, 233, 220, 0.94) 100%);
            padding: 0.9rem 1rem 0.95rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 10px 24px rgba(65, 44, 25, 0.06);
            animation: provenai-fade-up 0.32s ease;
        }
        .provenai-metric-label {
            color: #7a6042;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
            opacity: 1;
        }
        .provenai-metric-value {
            color: #1f1913;
            font-size: 2rem;
            line-height: 1.1;
            font-weight: 700;
            letter-spacing: -0.02em;
            word-break: break-word;
        }
        .provenai-metric-value.compact {
            font-size: 1.3rem;
            line-height: 1.25;
            letter-spacing: 0;
        }
        .influence-summary {
            border-color: #d8c8ac;
            background: linear-gradient(180deg, #fff8ee 0%, #f4ead8 100%);
        }
        .influence-row {
            border: 1px solid #ddd3c2;
            border-radius: 16px;
            background: #fffdf9;
            padding: 0.9rem 1rem;
            margin-bottom: 0.8rem;
        }
        .influence-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.8rem;
            margin-bottom: 0.5rem;
        }
        .influence-title {
            font-size: 1rem;
            font-weight: 700;
            color: #1f1913;
        }
        .influence-verdict {
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .verdict-used { color: #1f6b45; }
        .verdict-hallucinated { color: #9c3c2f; }
        .verdict-uncited-influential { color: #8a5a00; }
        .verdict-low-influence { color: #6b6760; }
        .influence-bar-shell {
            width: 100%;
            height: 12px;
            border-radius: 999px;
            background: #ece4d7;
            overflow: hidden;
            margin: 0.65rem 0 0.5rem;
        }
        .influence-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        .fill-used { background: linear-gradient(90deg, #2b8a57 0%, #79c28f 100%); }
        .fill-hallucinated { background: linear-gradient(90deg, #a94130 0%, #d77867 100%); }
        .fill-uncited-influential { background: linear-gradient(90deg, #b88200 0%, #ebc45c 100%); }
        .fill-low-influence { background: linear-gradient(90deg, #7f7b72 0%, #bdb8af 100%); }
        .influence-meta {
            font-size: 0.83rem;
            color: #64523f;
            line-height: 1.6;
        }
        .chain-link-card {
            border-left: 5px solid #1d5c63;
            background: linear-gradient(180deg, #f8fbfb 0%, #eef5f5 100%);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_question_card_html(question: str) -> str:
    """Render the question inside a styled card."""
    return (
        "<div class='provenai-card question'>"
        "<div class='provenai-kicker'>Question</div>"
        f"<div class='provenai-body-text'>{html.escape(question)}</div>"
        "</div>"
    )


def _build_app_header_html() -> str:
    """Render the app hero header."""
    chips = "".join(
        f"<span class='provenai-chip'>{label}</span>"
        for label in (
            "Explainable QA",
            "Dense Retrieval",
            "Citation Fidelity",
            "Influence Auditing",
        )
    )
    return (
        "<div class='provenai-hero'>"
        "<div class='provenai-kicker' style='color: rgba(255, 250, 241, 0.72);'>Research Workspace</div>"
        "<div class='provenai-hero-title'>ProvenAI</div>"
        "<div class='provenai-hero-copy'>"
        "Run retrieval, generation, attribution, and influence analysis in one place. "
        "The interface is tuned for inspection: answer first, evidence second, source influence always visible."
        "</div>"
        f"<div class='provenai-chip-row'>{chips}</div>"
        "</div>"
    )


def _build_sidebar_header_html() -> str:
    """Render a compact sidebar intro panel."""
    return (
        "<div class='provenai-sidebar-card'>"
        "<div class='title'>Control Deck</div>"
        "<div class='copy'>"
        "Tune retrieval size, answer settings, and ablation thresholds live, then rebuild or run from the same sidebar."
        "</div>"
        "</div>"
    )


def _build_run_overview_html(
    phase3: dict[str, object],
    phase4: dict[str, object] | None,
    run_settings: dict[str, object],
    index_size: int,
    is_open_query: bool,
) -> str:
    """Render a premium overview band for the current run."""
    inference_settings = run_settings["inference"]
    model_name = (
        inference_settings.get("mlx_model_name")
        or inference_settings.get("transformers_model_name")
        or "N/A"
    )
    cards = [
        ("Mode", "Open Book" if is_open_query else "Dataset Example"),
        ("Backend", str(phase3["backend"])),
        ("Model", _compact_label(str(model_name))),
        ("Retrieved Docs", _format_int(len(phase3["retrieved_docs"]))),
        ("Citations", _format_int(len(phase3["citations"]))),
        ("Top-K / Index", f"{int(run_settings['retrieval']['top_k'])} / {_format_int(index_size)}"),
    ]
    if phase4:
        cards.append(("Fidelity", f"{float(phase4['fidelity_score_percent']):.1f}%"))
    return "<div class='provenai-overview'>" + "".join(
        (
            "<div class='provenai-overview-card'>"
            f"<div class='provenai-overview-label'>{html.escape(label)}</div>"
            f"<div class='provenai-overview-value'>{html.escape(value)}</div>"
            "</div>"
        )
        for label, value in cards
    ) + "</div>"


def _build_metric_card_html(label: str, value: str) -> str:
    """Render a readable metric card with an explicit label and value."""
    compact = " compact" if len(value) > 16 else ""
    return (
        "<div class='provenai-metric-card'>"
        f"<div class='provenai-metric-label'>{html.escape(label)}</div>"
        f"<div class='provenai-metric-value{compact}'>{html.escape(value)}</div>"
        "</div>"
    )


def _build_audit_metric_rows(metrics: dict[str, object]) -> list[dict[str, str]]:
    """Convert audit metrics into a display-safe table for Streamlit."""
    return [
        {
            "metric": _humanize_metric_label(key),
            "value": _format_metric_value(value),
        }
        for key, value in metrics.items()
    ]


def _humanize_metric_label(metric_name: str) -> str:
    """Convert snake_case metric keys into readable labels."""
    return metric_name.replace("_", " ").title()


def _format_metric_value(value: object) -> str:
    """Serialize metric values to Arrow-safe strings for dataframe display."""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _build_answer_card_html(
    final_answer: str,
    fidelity_score_percent: float | None,
    verdict: str | None,
    is_open_query: bool,
) -> str:
    """Render the main answer surface with badges and citation pills."""
    badges: list[str] = []
    if fidelity_score_percent is not None:
        badges.append(f"<span class='provenai-badge'>Fidelity {fidelity_score_percent:.1f}%</span>")
    if verdict:
        badges.append(f"<span class='provenai-badge neutral'>{html.escape(verdict)}</span>")
    if is_open_query:
        badges.append("<span class='provenai-badge neutral'>Open Query</span>")
    badges_html = f"<div class='provenai-badges'>{''.join(badges)}</div>" if badges else ""
    return (
        "<div class='provenai-card answer'>"
        "<div class='provenai-kicker'>Final Answer</div>"
        f"{badges_html}"
        f"<div class='provenai-answer-text'>{_render_text_with_citation_pills(final_answer)}</div>"
        "</div>"
    )


def _build_explanation_card_html(explanation: str) -> str:
    """Render the explanation/evidence summary card."""
    return (
        "<div class='provenai-card'>"
        "<div class='provenai-kicker'>Explanation</div>"
        f"<div class='provenai-body-text'>{_render_text_with_citation_pills(_truncate_text(explanation, 320))}</div>"
        "</div>"
    )


def _build_reasoning_step_html(index: int, step: str) -> str:
    """Render one reasoning-chain step with citation pills preserved."""
    return (
        "<div class='provenai-card'>"
        "<div class='provenai-step'>"
        f"<div class='provenai-step-number'>{index}</div>"
        f"<div class='provenai-body-text'>{_render_text_with_citation_pills(step)}</div>"
        "</div>"
        "</div>"
    )


def _build_empty_state_card_html(message: str) -> str:
    """Render a muted empty-state card."""
    return (
        "<div class='provenai-card'>"
        "<div class='provenai-body-text'>"
        f"{html.escape(message)}"
        "</div>"
        "</div>"
    )


def _build_citation_pill_row_html(cited_docs: list[dict[str, object]]) -> str:
    """Render a jump row for cited documents."""
    pills = "".join(_build_citation_anchor(str(document["tag"])) for document in cited_docs)
    return f"<div class='citation-pill-row'>{pills}</div>"


def _build_source_card_html(document: dict[str, object], cited: bool = False) -> str:
    """Render a retrieved document preview card."""
    score = document.get("score")
    score_text = f"{float(score):.4f}" if isinstance(score, (int, float)) else "N/A"
    classes = "source-card cited" if cited else "source-card"
    return (
        f"<div id='source-{str(document['tag']).lower()}' class='{classes}'>"
        f"<div class='provenai-kicker'>{html.escape(str(document['tag']))}</div>"
        f"<div class='provenai-answer-text'>{html.escape(str(document['title']))}</div>"
        f"<div class='provenai-body-text'>{html.escape(_truncate_text(str(document['text']), 420))}</div>"
        "<div class='source-meta'>"
        f"score={score_text} | sentences={int(document.get('sentence_count', 0))} | "
        f"supporting_fact_hits={int(document.get('supporting_fact_hits', 0))}"
        "</div>"
        "</div>"
    )


def _build_chain_link_card_html(document: dict[str, object]) -> str:
    """Render a compact evidence-chain node card."""
    return (
        f"<div id='source-{str(document['tag']).lower()}' class='source-card chain-link-card'>"
        f"<div class='provenai-kicker'>Evidence Node {html.escape(str(document['tag']))}</div>"
        f"<div class='provenai-answer-text'>{html.escape(str(document['title']))}</div>"
        f"<div class='provenai-body-text'>{html.escape(_truncate_text(str(document['text']), 260))}</div>"
        "</div>"
    )


def _build_trace_lineage_card_html(lineage_item: dict[str, object]) -> str:
    """Render one answer-to-resource lineage card."""
    relation = str(lineage_item.get("relation", "grounds_answer")).replace("_", " ")
    title = str(lineage_item.get("title") or lineage_item.get("resource_uri") or lineage_item.get("tag"))
    subtitle_parts = [
        f"tag={lineage_item.get('tag')}",
        f"trace={lineage_item.get('trace_tag') or 'N/A'}",
        f"uuid={lineage_item.get('resource_uuid') or 'N/A'}",
    ]
    return (
        "<div class='source-card chain-link-card'>"
        f"<div class='provenai-kicker'>{html.escape(relation.title())}</div>"
        f"<div class='provenai-answer-text'>{html.escape(title)}</div>"
        f"<div class='source-meta'>{html.escape(' | '.join(subtitle_parts))}</div>"
        "</div>"
    )


def _select_retrieved_docs_by_tag(
    retrieved_docs: list[dict[str, object]],
    tags: list[str],
) -> list[dict[str, object]]:
    """Return retrieved docs in citation order."""
    docs_by_tag = {str(document["tag"]): document for document in retrieved_docs}
    return [docs_by_tag[tag] for tag in tags if tag in docs_by_tag]


def _build_trace_lineage_rows(answer_resource_lineage: list[dict[str, object]]) -> list[dict[str, str]]:
    """Convert answer lineage into a dataframe-friendly table."""
    rows: list[dict[str, str]] = []
    for item in answer_resource_lineage:
        related_resources = item.get("related_resources", [])
        rows.append(
            {
                "tag": str(item.get("tag", "")),
                "title": str(item.get("title", "")),
                "resource_uuid": str(item.get("resource_uuid", "")),
                "resource_uri": str(item.get("resource_uri", "")),
                "trace_tag": str(item.get("trace_tag", "")),
                "relation": str(item.get("relation", "")),
                "related_resources": str(len(related_resources) if isinstance(related_resources, list) else 0),
                "resolved": "true" if bool(item.get("resolved")) else "false",
            }
        )
    return rows


def _build_trace_map_summary_card_html(trace_map: dict[str, object]) -> str:
    """Render a compact TraceMap summary banner."""
    summary = trace_map.get("summary", {})
    return (
        "<div class='provenai-card influence-summary'>"
        "<div class='provenai-kicker'>TraceMap</div>"
        "<div class='provenai-answer-text'>"
        f"{_format_int(int(summary.get('cited_resource_count', 0)))} cited resources | "
        f"{_format_int(int(summary.get('retrieved_resource_count', 0)))} retrieved resources | "
        f"{_format_int(int(summary.get('related_resource_count', 0)))} related resources"
        "</div>"
        "<div class='source-meta'>"
        f"unresolved citations={int(summary.get('unresolved_citation_count', 0))} | "
        f"reasoning-only citations={int(summary.get('reasoning_only_citation_count', 0))}"
        "</div>"
        "</div>"
    )


def _render_text_with_citation_pills(text: str) -> str:
    """Replace citation tags with styled anchor pills inside escaped text."""
    parts: list[str] = []
    start = 0
    for match in re.finditer(r"\[(R\d+)\]", text):
        parts.append(html.escape(text[start : match.start()]))
        parts.append(_build_citation_anchor(match.group(1)))
        start = match.end()
    parts.append(html.escape(text[start:]))
    return "".join(parts).replace("\n", "<br>")


def _build_citation_anchor(tag: str) -> str:
    """Render one citation pill anchor."""
    safe_tag = html.escape(tag)
    return f"<a class='citation-pill' href='#source-{tag.lower()}'>[{safe_tag}]</a>"


def _build_influence_summary_card_html(
    verdict_counts: dict[str, int],
    mean_influence_proxy_score: float,
    threshold_score: float,
) -> str:
    """Render the top-level influence summary banner."""
    summary_text = _summarize_verdict_counts(verdict_counts)
    return (
        "<div class='provenai-card influence-summary'>"
        "<div class='provenai-kicker'>Influence Summary</div>"
        f"<div class='provenai-answer-text'>{html.escape(summary_text)}</div>"
        f"<div class='source-meta'>Mean KL-style influence proxy = {mean_influence_proxy_score:.4f} | "
        f"threshold = {threshold_score:.4f}</div>"
        "</div>"
    )


def _build_influence_row_html(row: dict[str, object], threshold_score: float) -> str:
    """Render one influence analysis row with a verdict-colored bar."""
    verdict = str(row["verdict"])
    verdict_slug = _verdict_slug(verdict)
    score = float(row["influence_proxy_score"])
    width = max(4.0, min(score, 1.0) * 100.0)
    return (
        "<div class='influence-row'>"
        "<div class='influence-header'>"
        f"<div class='influence-title'>{html.escape(str(row['tag']))} · {html.escape(str(row['title']))}</div>"
        f"<div class='influence-verdict verdict-{verdict_slug}'>{html.escape(verdict)}</div>"
        "</div>"
        "<div class='influence-bar-shell'>"
        f"<div class='influence-bar-fill fill-{verdict_slug}' style='width:{width:.1f}%'></div>"
        "</div>"
        "<div class='influence-meta'>"
        f"Influence proxy={score:.4f} | threshold={threshold_score:.4f} | "
        f"cited={bool(row['cited'])} | answer_changed={bool(row['answer_changed'])}"
        "</div>"
        "</div>"
    )


def _summarize_verdict_counts(verdict_counts: dict[str, int]) -> str:
    """Convert verdict counts into a readable headline."""
    labels = [
        ("Used", "genuinely used"),
        ("Hallucinated", "hallucinated"),
        ("Uncited-Influential", "uncited but influential"),
        ("Low-Influence", "low-influence"),
    ]
    parts = [
        f"{int(verdict_counts.get(key, 0))} {label}"
        for key, label in labels
        if int(verdict_counts.get(key, 0)) > 0
    ]
    return ", ".join(parts) if parts else "No influence verdicts are available yet."


def _verdict_slug(verdict: str) -> str:
    """Convert a verdict label into a CSS-friendly slug."""
    return verdict.lower().replace(" ", "-")


def _record_index_progress(messages: list[str], status: object, message: str) -> None:
    """Store and display index-build progress messages."""
    messages.append(message)
    if hasattr(status, "write"):
        status.write(message)


def _record_ablation_progress(messages: list[str], status: object, message: str) -> None:
    """Store and display ablation progress messages."""
    messages.append(message)
    if hasattr(status, "write"):
        status.write(message)


def _discover_embedding_backends(index_dir: Path, variant: str) -> list[str]:
    """List retrieval backends with metadata artifacts available on disk."""
    backends = []
    prefix = f"hotpotqa_{variant}_"
    suffix = "_metadata.json"
    for path in sorted(index_dir.glob(f"{prefix}*{suffix}")):
        name = path.name
        if name.startswith(prefix) and name.endswith(suffix):
            backends.append(name[len(prefix) : -len(suffix)])
    return backends or ["hashing"]


def _resolve_index_size_max(index_dir: Path, variant: str, backend: str) -> int:
    """Estimate a reasonable upper bound for the Index Size slider."""
    metadata_path = index_dir / f"hotpotqa_{variant}_{backend}_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        corpus_stats = metadata.get("corpus_stats", {})
        full_canonical_rows = int(
            corpus_stats.get("full_canonical_rows")
            or corpus_stats.get("canonical_rows")
            or 0
        )
        if full_canonical_rows > 0:
            return full_canonical_rows
    return 50000


def _load_index_metadata(index_dir: Path, variant: str, backend: str) -> dict[str, object] | None:
    """Load metadata for the active built index when present."""
    metadata_path = index_dir / f"hotpotqa_{variant}_{backend}_metadata.json"
    if not metadata_path.exists():
        return None
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _active_index_target(metadata: dict[str, object] | None) -> int:
    """Return the configured corpus limit of the active built index."""
    if not metadata:
        return 0
    corpus_stats = metadata.get("corpus_stats", {})
    if isinstance(corpus_stats, dict):
        return int(corpus_stats.get("index_limit_applied") or corpus_stats.get("canonical_rows") or 0)
    return 0


def _active_corpus_rows(metadata: dict[str, object] | None) -> int:
    """Return the actual number of corpus rows in the active built index."""
    if not metadata:
        return 0
    corpus_stats = metadata.get("corpus_stats", {})
    if isinstance(corpus_stats, dict):
        return int(corpus_stats.get("canonical_rows") or 0)
    return 0


def _index_size_step(index_size_max: int) -> int:
    """Choose a readable slider step for index-size controls."""
    if index_size_max <= 5000:
        return 100
    if index_size_max <= 25000:
        return 500
    return 1000


def _format_int(value: int) -> str:
    """Render integer counts for UI labels."""
    return f"{int(value):,}"


def _compact_label(value: str, limit: int = 32) -> str:
    """Shorten long labels for compact dashboard chips."""
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _select_dashboard_examples(
    examples: list[dict[str, object]],
    source: str,
    collection: str,
) -> list[dict[str, object]]:
    """Return curated featured examples or the full list with featured items first."""
    curated_ids = _CURATED_EXAMPLE_IDS.get(source, [])
    examples_by_id = {str(example["example_id"]): example for example in examples}
    featured_examples = [examples_by_id[example_id] for example_id in curated_ids if example_id in examples_by_id]
    if collection == "featured" and featured_examples:
        return featured_examples
    if not featured_examples:
        return examples
    featured_ids = {str(example["example_id"]) for example in featured_examples}
    remaining_examples = [example for example in examples if str(example["example_id"]) not in featured_ids]
    return [*featured_examples, *remaining_examples]


def _build_example_option_label(example: dict[str, object], index: int, featured: bool) -> str:
    """Render a readable example label for the dashboard picker."""
    prefix = "[Featured] " if featured else ""
    return f"{index}: {prefix}{str(example['question'])[:90]}"


def _resolve_model_setting_key(backend: str) -> str | None:
    """Choose which config key should receive the Model ID runtime override."""
    if backend == "mlx":
        return "mlx_model_name"
    if backend == "transformers":
        return "transformers_model_name"
    return None


if __name__ == "__main__":
    main()
