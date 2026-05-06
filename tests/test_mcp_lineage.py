from provenai.mcp.lineage import build_mcp_attribution_summary, build_trace_map


def test_build_trace_map_links_citations_to_resources() -> None:
    trace_map = build_trace_map(
        question="Who is Scott Derrickson?",
        final_answer="Scott Derrickson is a director [R0].",
        citations=["R0"],
        retrieved_docs=[
            {
                "tag": "R0",
                "title": "Scott Derrickson",
                "resource_uuid": "uuid-r0",
                "resource_uri": "hotpotqa://evidence/backend/r0",
                "trace_tag": "PVR-R0",
                "related_resources": [
                    {
                        "resource_uuid": "uuid-example-1",
                        "resource_uri": "hotpotqa://example/example_1",
                        "trace_tag": "PVR-E1",
                        "resource_kind": "hotpotqa_example",
                        "relation": "retrieved_from_example",
                    }
                ],
            }
        ],
        reasoning_chain=["Read [R0]."],
        evidence_summary="Grounded in [R0].",
    )

    assert trace_map["summary"]["cited_resource_count"] == 1
    assert trace_map["answer_resource_lineage"][0]["resource_uuid"] == "uuid-r0"
    assert ("citation:R0", "uuid-r0", "grounds_answer") in {
        (edge["source"], edge["target"], edge["relation"]) for edge in trace_map["edges"]
    }


def test_build_mcp_attribution_summary_uses_stable_resource_ids() -> None:
    summary = build_mcp_attribution_summary(
        [
            {
                "tag": "R0",
                "resource_uuid": "uuid-r0",
                "resource_uri": "hotpotqa://evidence/backend/r0",
                "trace_tag": "PVR-R0",
            }
        ],
        unsupported_citation_tags=[],
    )

    assert summary["cited_resource_uuids"] == ["uuid-r0"]
    assert summary["cited_trace_tags"] == ["PVR-R0"]
