from provenai.mcp.identity import (
    build_example_evidence_resource_metadata,
    build_example_resource_metadata,
    build_index_evidence_resource_metadata,
    build_supporting_facts_resource_metadata,
)


def test_example_identity_is_deterministic() -> None:
    first = build_example_resource_metadata("distractor", "example_1")
    second = build_example_resource_metadata("distractor", "example_1")

    assert first["resource_uuid"] == second["resource_uuid"]
    assert first["resource_uri"] == "hotpotqa://example/example_1"
    assert first["trace_tag"].startswith("PVR-")


def test_distinct_resource_kinds_get_distinct_uuids() -> None:
    example = build_example_resource_metadata("distractor", "example_1")
    supporting = build_supporting_facts_resource_metadata("distractor", "example_1")
    embedded = build_example_evidence_resource_metadata("distractor", "example_1", 0)
    indexed = build_index_evidence_resource_metadata("distractor", "corpus_1", "sentence_transformers")

    uuids = {example["resource_uuid"], supporting["resource_uuid"], embedded["resource_uuid"], indexed["resource_uuid"]}

    assert len(uuids) == 4
