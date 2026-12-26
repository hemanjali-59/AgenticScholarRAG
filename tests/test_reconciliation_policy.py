
from uuid import NAMESPACE_URL, uuid5

import pytest

from backend.registry.reconciliation_policy import (
    ReconciliationDecisionPolicy,
    get_reconciliation_decision_policy,
)

from backend.registry.reconciliation_models import (
    ReconciliationStatus as S,
    RecoveryAction as A,
    StorageComparison,
    ReconciliationMetrics,
)

DOCUMENT_ID = "a" * 64

COLLECTION = "scholar_documents"

POINT_A = str(uuid5(NAMESPACE_URL, "policy-a"))
POINT_B = str(uuid5(NAMESPACE_URL, "policy-b"))
POINT_C = str(uuid5(NAMESPACE_URL, "policy-c"))


def make_comparison(**overrides):

    data = {
        "expected_point_ids": (
            POINT_A,
            POINT_B,
        ),
        "actual_point_ids": (
            POINT_A,
            POINT_B,
        ),
        "payload_mismatch_ids": (),
        "invalid_vector_ids": (),
        "payloads_verified": True,
        "vectors_verified": True,
        "inspection_complete": True,
    }

    data.update(overrides)

    return StorageComparison(**data)


@pytest.fixture
def policy():

    return ReconciliationDecisionPolicy()


def decide(policy, **overrides):

    data = {
        "document_id": DOCUMENT_ID,
        "collection_name": COLLECTION,
        "registry_status": "indexed",
        "registry_available": True,
        "storage_available": True,
        "configuration_matches": True,
        "collection_compatible": True,
        "manifest_present": True,
        "actual_point_count": 2,
        "comparison": make_comparison(),
    }

    data.update(overrides)

    return policy.decide(**data)


def without_manifest(**overrides):

    data = {
        "manifest_present": False,
        "comparison": None,
        "actual_point_count": 0,
    }

    data.update(overrides)

    return data


def test_consistent_document(policy):

    result = decide(policy)

    assert result.status == S.CONSISTENT
    assert result.recovery_action == A.NONE
    assert result.verification_passed
    assert not result.safe_to_skip
    assert not result.requires_recovery


@pytest.mark.parametrize(
    "overrides,status,action",
    [
        (
            {"registry_available": False},
            S.REGISTRY_UNAVAILABLE,
            A.RETRY_VERIFICATION,
        ),
        (
            {"registry_inconsistent": True},
            S.REGISTRY_INCONSISTENT,
            A.MANUAL_REVIEW,
        ),
        (
            {"registry_status": "indexing"},
            S.INDEXING_IN_PROGRESS,
            A.WAIT_FOR_INDEXING,
        ),
        (
            {"configuration_matches": False},
            S.CONFIGURATION_MISMATCH,
            A.REINDEX_REQUIRED,
        ),
        (
            {"configuration_matches": None},
            S.REGISTRY_INCONSISTENT,
            A.RETRY_VERIFICATION,
        ),
        (
            {"storage_available": False},
            S.STORAGE_UNAVAILABLE,
            A.RETRY_VERIFICATION,
        ),
        (
            {"collection_compatible": False},
            S.STORAGE_INCONSISTENT,
            A.MANUAL_REVIEW,
        ),
        (
            {"collection_compatible": None},
            S.STORAGE_INCONSISTENT,
            A.RETRY_VERIFICATION,
        ),
        (
            {"storage_inconsistent": True},
            S.STORAGE_INCONSISTENT,
            A.MANUAL_REVIEW,
        ),
        (
            {
                "comparison": None,
                "actual_point_count": None,
            },
            S.STORAGE_INCONSISTENT,
            A.RETRY_VERIFICATION,
        ),
    ],
)
def test_evidence_classification(
    policy,
    overrides,
    status,
    action,
):

    result = decide(policy, **overrides)

    assert result.status == status
    assert result.recovery_action == action
    assert not result.verification_passed
    assert not result.safe_to_skip


@pytest.mark.parametrize(
    "overrides,status,action",
    [
        (
            without_manifest(
                registry_status=None,
                configuration_matches=None,
            ),
            S.NOT_REGISTERED,
            A.REGISTER_AND_INDEX,
        ),
        (
            without_manifest(
                registry_status=None,
                configuration_matches=None,
                actual_point_count=39,
            ),
            S.ORPHANED_POINTS,
            A.MANUAL_REVIEW,
        ),
        (
            without_manifest(
                registry_status="pending",
            ),
            S.NOT_INDEXED,
            A.REGISTER_AND_INDEX,
        ),
        (
            without_manifest(
                registry_status="pending",
                actual_point_count=2,
            ),
            S.UNEXPECTED_POINTS,
            A.MANUAL_REVIEW,
        ),
        (
            without_manifest(
                registry_status="failed",
            ),
            S.NOT_INDEXED,
            A.CONTROLLED_RETRY,
        ),
        (
            without_manifest(
                registry_status="failed",
                actual_point_count=2,
            ),
            S.MANIFEST_MISSING,
            A.MANUAL_REVIEW,
        ),
        (
            without_manifest(
                registry_status="indexed",
            ),
            S.MANIFEST_MISSING,
            A.MANUAL_REVIEW,
        ),
        (
            {"registry_status": "failed"},
            S.NOT_INDEXED,
            A.CONTROLLED_RETRY,
        ),
        (
            {"registry_status": "pending"},
            S.REGISTRY_INCONSISTENT,
            A.MANUAL_REVIEW,
        ),
        (
            {"registry_status": None},
            S.REGISTRY_INCONSISTENT,
            A.MANUAL_REVIEW,
        ),
    ],
)
def test_lifecycle_classification(
    policy,
    overrides,
    status,
    action,
):

    result = decide(policy, **overrides)

    assert result.status == status
    assert result.recovery_action == action
    assert not result.verification_passed
    assert not result.safe_to_skip


@pytest.mark.parametrize(
    "comparison,status,action",
    [
        (
            make_comparison(
                actual_point_ids=(POINT_A,),
            ),
            S.MISSING_POINTS,
            A.CONTROLLED_RETRY,
        ),
        (
            make_comparison(
                actual_point_ids=(),
            ),
            S.MISSING_POINTS,
            A.CONTROLLED_RETRY,
        ),
        (
            make_comparison(
                actual_point_ids=(
                    POINT_A,
                    POINT_B,
                    POINT_C,
                ),
            ),
            S.UNEXPECTED_POINTS,
            A.MANUAL_REVIEW,
        ),
        (
            make_comparison(
                payload_mismatch_ids=(POINT_A,),
            ),
            S.PAYLOAD_MISMATCH,
            A.REINDEX_REQUIRED,
        ),
        (
            make_comparison(
                invalid_vector_ids=(POINT_B,),
            ),
            S.INVALID_VECTORS,
            A.REINDEX_REQUIRED,
        ),
        (
            make_comparison(
                actual_point_ids=(
                    POINT_A,
                    POINT_C,
                ),
            ),
            S.MULTIPLE_INCONSISTENCIES,
            A.MANUAL_REVIEW,
        ),
        (
            make_comparison(
                payload_mismatch_ids=(POINT_A,),
                invalid_vector_ids=(POINT_B,),
            ),
            S.MULTIPLE_INCONSISTENCIES,
            A.MANUAL_REVIEW,
        ),
        (
            make_comparison(
                payloads_verified=False,
            ),
            S.STORAGE_INCONSISTENT,
            A.RETRY_VERIFICATION,
        ),
        (
            make_comparison(
                vectors_verified=False,
            ),
            S.STORAGE_INCONSISTENT,
            A.RETRY_VERIFICATION,
        ),
        (
            make_comparison(
                inspection_complete=False,
                payloads_verified=False,
                vectors_verified=False,
            ),
            S.STORAGE_INCONSISTENT,
            A.RETRY_VERIFICATION,
        ),
        (
            make_comparison(
                expected_point_ids=(),
                actual_point_ids=(),
            ),
            S.REGISTRY_INCONSISTENT,
            A.MANUAL_REVIEW,
        ),
    ],
)
def test_storage_discrepancies(
    policy,
    comparison,
    status,
    action,
):

    result = decide(
        policy,
        comparison=comparison,
        actual_point_count=(
            comparison.actual_count
        ),
    )

    assert result.status == status
    assert result.recovery_action == action
    assert not result.verification_passed
    assert not result.safe_to_skip


@pytest.mark.parametrize(
    "overrides,status",
    [
        (
            {
                "registry_available": False,
                "storage_available": False,
            },
            S.REGISTRY_UNAVAILABLE,
        ),
        (
            {
                "registry_inconsistent": True,
                "configuration_matches": False,
            },
            S.REGISTRY_INCONSISTENT,
        ),
        (
            {
                "registry_status": "indexing",
                "configuration_matches": False,
            },
            S.INDEXING_IN_PROGRESS,
        ),
        (
            {
                "registry_status": "indexing",
                "storage_available": False,
            },
            S.INDEXING_IN_PROGRESS,
        ),
        (
            {
                "configuration_matches": False,
                "storage_available": False,
            },
            S.CONFIGURATION_MISMATCH,
        ),
        (
            {
                "storage_available": False,
                "collection_compatible": False,
            },
            S.STORAGE_UNAVAILABLE,
        ),
    ],
)
def test_decision_priority(
    policy,
    overrides,
    status,
):

    result = decide(policy, **overrides)

    assert result.status == status
    assert not result.safe_to_skip


@pytest.mark.parametrize(
    "overrides",
    [
        {"document_id": "invalid"},
        {"document_id": "A" * 64},
        {"collection_name": ""},
        {"collection_name": " "},
        {"collection_name": None},
        {"registry_status": "unknown"},
        {"registry_available": 1},
        {"storage_available": "true"},
        {"manifest_present": 1},
        {"registry_inconsistent": None},
        {"storage_inconsistent": 0},
        {"configuration_matches": 1},
        {"collection_compatible": "true"},
        {"actual_point_count":-1},
        {"actual_point_count": True},
        {"actual_point_count": 2.0},
        {"actual_point_count": 3},
    ],
)
def test_invalid_evidence(
    policy,
    overrides,
):

    with pytest.raises(ValueError):

        decide(policy, **overrides)


def test_invalid_comparison_type(policy):

    with pytest.raises(TypeError):

        decide(policy, comparison={})


def test_invalid_comparison_copy(policy):

    comparison = make_comparison().model_copy(
        update={
            "actual_point_ids": (
                POINT_A,
                POINT_A,
            )
        }
    )

    with pytest.raises(ValueError):

        decide(
            policy,
            comparison=comparison,
        )


def test_missing_comparison(policy):

    result = decide(
        policy,
        comparison=None,
    )

    assert result.status == (
        S.STORAGE_INCONSISTENT
    )

    assert result.recovery_action == (
        A.RETRY_VERIFICATION
    )


def test_comparison_without_manifest(policy):

    result = decide(
        policy,
        manifest_present=False,
    )

    assert result.status == (
        S.REGISTRY_INCONSISTENT
    )


def test_count_derived_from_comparison(policy):

    result = decide(
        policy,
        actual_point_count=None,
    )

    assert result.verification_passed


def test_default_evidence_fails_closed(policy):

    result = policy.decide(
        document_id=DOCUMENT_ID,
        collection_name=COLLECTION,
    )

    assert result.status == (
        S.REGISTRY_UNAVAILABLE
    )

    assert not result.safe_to_skip


def test_metrics_preserved(policy):

    metrics = ReconciliationMetrics(
        registry_lookup_ms=2.5,
        storage_inspection_ms=20.0,
        total_ms=25.0,
    )

    result = decide(
        policy,
        metrics=metrics,
    )

    assert result.metrics == metrics


def test_warnings_preserved(policy):

    warnings = (
        "Snapshot verification only.",
    )

    result = decide(
        policy,
        warnings=warnings,
    )

    assert result.warnings == warnings


def test_evidence_not_modified(policy):

    comparison = make_comparison()

    before = comparison.model_dump_json()

    decide(
        policy,
        comparison=comparison,
    )

    assert comparison.model_dump_json() == before


def test_deterministic_decision(policy):

    first = decide(policy)

    second = decide(policy)

    assert first == second

    assert (
        first.model_dump_json()
        == second.model_dump_json()
    )


def test_cached_policy():

    assert (
        get_reconciliation_decision_policy()
        is get_reconciliation_decision_policy()
    )
