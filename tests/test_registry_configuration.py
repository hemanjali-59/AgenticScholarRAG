
import hashlib
import json

import pytest

from backend.core.config import settings

from backend.registry.configuration import (
    canonical_json_bytes,
    sha256_json,
    is_valid_sha256,
    ProcessingConfiguration,
    ProcessingConfigurationBuilder,
    get_processing_configuration,
)

from backend.registry.exceptions import (
    RegistryConfigurationError,
)


def test_canonical_json_key_order():

    first = {
        "model": "bge-small",
        "dimensions": 384,
    }

    second = {
        "dimensions": 384,
        "model": "bge-small",
    }

    assert (
        canonical_json_bytes(first)
        == canonical_json_bytes(second)
    )


def test_nested_key_order():

    first = {
        "a": {"x": 1, "y": 2},
        "b": True,
    }

    second = {
        "b": True,
        "a": {"y": 2, "x": 1},
    }

    assert sha256_json(first) == sha256_json(second)


def test_canonical_json_unicode():

    result = canonical_json_bytes(
        {"text": "café"}
    )

    assert result.decode("utf-8") == (
        '{"text":"café"}'
    )


def test_canonical_json_compact():

    assert canonical_json_bytes(
        {"b": 2, "a": 1}
    ) == b'{"a":1,"b":2}'


def test_sha256_matches_standard_library():

    value = {"model": "test"}

    expected = hashlib.sha256(
        canonical_json_bytes(value)
    ).hexdigest()

    assert sha256_json(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        object(),
        {1, 2, 3},
    ],
)
def test_invalid_serialization(value):

    with pytest.raises(
        RegistryConfigurationError
    ):

        canonical_json_bytes(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 63,
        "a" * 65,
        "z" * 64,
        "A" * 64,
        None,
        123,
    ],
)
def test_invalid_sha256(value):

    assert not is_valid_sha256(value)


def test_valid_sha256():

    assert is_valid_sha256("a" * 64)


def test_configuration_deterministic():

    first = get_processing_configuration()

    second = get_processing_configuration()

    assert (
        first.fingerprint
        == second.fingerprint
    )

    assert (
        first.canonical_json
        == second.canonical_json
    )


def test_configuration_hash_length():

    result = get_processing_configuration()

    assert len(result.fingerprint) == 64

    assert is_valid_sha256(
        result.fingerprint
    )


def test_configuration_matches():

    result = get_processing_configuration()

    assert result.matches(
        result.fingerprint
    )

    assert not result.matches(
        "0" * 64
    )


def test_manifest_isolation():

    result = get_processing_configuration()

    original = result.manifest

    modified = result.manifest

    modified["chunking"]["target_tokens"] = 1

    assert result.manifest == original


def test_manifest_input_isolation():

    manifest = {"model": "original"}

    result = ProcessingConfiguration.from_manifest(
        manifest
    )

    manifest["model"] = "changed"

    assert result.manifest == {
        "model": "original"
    }


def test_empty_manifest_rejected():

    with pytest.raises(
        RegistryConfigurationError
    ):

        ProcessingConfiguration.from_manifest({})


def test_non_dictionary_manifest_rejected():

    with pytest.raises(
        RegistryConfigurationError
    ):

        ProcessingConfiguration.from_manifest([])


def test_tampered_fingerprint_rejected():

    original = get_processing_configuration()

    with pytest.raises(
        RegistryConfigurationError
    ):

        ProcessingConfiguration(
            canonical_json=original.canonical_json,
            fingerprint="0" * 64,
        )


def test_noncanonical_json_rejected():

    manifest = {"b": 2, "a": 1}

    noncanonical = json.dumps(manifest)

    fingerprint = hashlib.sha256(
        noncanonical.encode("utf-8")
    ).hexdigest()

    with pytest.raises(
        RegistryConfigurationError
    ):

        ProcessingConfiguration(
            canonical_json=noncanonical,
            fingerprint=fingerprint,
        )


def test_invalid_json_rejected():

    with pytest.raises(
        RegistryConfigurationError
    ):

        ProcessingConfiguration(
            canonical_json="invalid",
            fingerprint="a" * 64,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("pdf_parser_version", "2.0.0"),
        ("pdf_extraction_strategy", "blocks"),
        ("preprocessing_version", "2.0.0"),
        ("normalize_unicode", False),
        ("repair_hyphenation", False),
        ("normalize_whitespace", False),
        ("remove_repeated_headers_footers", True),
        ("header_footer_lines", 3),
        ("header_footer_threshold", 0.8),
        ("section_detection_version", "2.0.0"),
        ("text_segmentation_version", "2.0.0"),
        ("chunk_target_tokens", 256),
        ("chunk_max_tokens", 400),
        ("chunk_overlap_tokens", 32),
        ("embedding_pipeline_version", "2.0.0"),
        ("embedding_model_name", "different-model"),
        ("embedding_model_revision", "a" * 40),
        ("embedding_dimensions", 768),
        ("embedding_max_tokens", 1024),
        ("qdrant_collection", "other_documents"),
        ("qdrant_distance", "Dot"),
        ("qdrant_collection_schema_version", "2.0.0"),
        ("indexing_payload_schema_version", "2.0.0"),
    ],
)
def test_semantic_configuration_changes_hash(
    field,
    value,
):

    original = get_processing_configuration()

    assert getattr(settings, field) != value

    modified = settings.model_copy(
        update={field: value}
    )

    changed = get_processing_configuration(
        modified
    )

    assert (
        original.fingerprint
        != changed.fingerprint
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("qdrant_url", "http://localhost:6333"),
        ("qdrant_timeout", 60),
        ("embedding_batch_size", 4),
        ("embedding_torch_threads", 2),
        ("indexing_batch_size", 16),
        ("indexing_verify_writes", False),
        ("embedding_use_query_instruction", False),
        ("ollama_model", "qwen3:4b"),
        ("ollama_temperature", 0.8),
        ("registry_busy_timeout_ms", 10000),
        ("registry_synchronous", "NORMAL"),
    ],
)
def test_operational_configuration_preserves_hash(
    field,
    value,
):

    original = get_processing_configuration()

    assert getattr(settings, field) != value

    modified = settings.model_copy(
        update={field: value}
    )

    changed = get_processing_configuration(
        modified
    )

    assert (
        original.fingerprint
        == changed.fingerprint
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"chunk_target_tokens": 0},
        {"chunk_target_tokens": 500},
        {"chunk_max_tokens": 600},
        {"chunk_overlap_tokens":-1},
        {"chunk_overlap_tokens": 448},
        {"embedding_dimensions": 0},
        {"embedding_model_revision": ""},
        {"pdf_parser_version": ""},
        {"qdrant_collection": ""},
    ],
)
def test_invalid_configuration_rejected(updates):

    modified = settings.model_copy(
        update=updates
    )

    with pytest.raises(
        RegistryConfigurationError
    ):

        get_processing_configuration(
            modified
        )


def test_configuration_json_roundtrip():

    original = get_processing_configuration()

    reconstructed = (
        ProcessingConfiguration.from_manifest(
            json.loads(
                original.canonical_json
            )
        )
    )

    assert reconstructed == original


def test_required_manifest_sections():

    manifest = (
        ProcessingConfigurationBuilder()
        .build_manifest()
    )

    assert set(manifest) == {
        "fingerprint_schema_version",
        "pdf_parsing",
        "preprocessing",
        "section_detection",
        "text_segmentation",
        "chunking",
        "embedding",
        "vector_storage",
    }


def test_payload_checksum_changes_with_content():

    first = {
        "text": "Original content",
        "page_number": 1,
    }

    second = {
        "text": "Modified content",
        "page_number": 1,
    }

    assert sha256_json(first) != sha256_json(second)


def test_payload_checksum_preserves_list_order():

    first = {
        "section_path": [
            "Introduction",
            "Background",
        ],
    }

    second = {
        "section_path": [
            "Background",
            "Introduction",
        ],
    }

    assert sha256_json(first) != sha256_json(second)
