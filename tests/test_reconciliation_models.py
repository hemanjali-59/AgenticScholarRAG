
from uuid import NAMESPACE_URL, uuid5

import pytest

from pydantic import ValidationError

from backend.registry.reconciliation_models import (
    ReconciliationStatus,
    RecoveryAction,
    ReconciliationMetrics,
    StorageComparison,
    ReconciliationResult,
)

DOCUMENT_ID = "a" * 64

POINT_A = str(uuid5(NAMESPACE_URL, "point-a"))

POINT_B = str(uuid5(NAMESPACE_URL, "point-b"))

POINT_C = str(uuid5(NAMESPACE_URL, "point-c"))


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
        "payloads_verified": True,
        "vectors_verified": True,
        "inspection_complete": True,
    }

    data.update(overrides)

    return StorageComparison(**data)


def make_result(**overrides):

    data = {
        "document_id": DOCUMENT_ID,
        "collection_name": "scholar_documents",
        "status": ReconciliationStatus.CONSISTENT,
        "recovery_action": RecoveryAction.NONE,
        "registry_status": "indexed",
        "registry_available": True,
        "storage_available": True,
        "configuration_matches": True,
        "collection_compatible": True,
        "comparison": make_comparison(),
        "reason": "Storage verification completed.",
    }

    data.update(overrides)

    return ReconciliationResult(**data)


def test_consistent_storage():

    comparison = make_comparison()

    assert comparison.is_consistent

    assert comparison.expected_count == 2

    assert comparison.actual_count == 2

    assert comparison.matching_point_count == 2

    assert comparison.missing_point_ids == ()

    assert comparison.unexpected_point_ids == ()


def test_empty_storage_not_consistent():

    comparison = make_comparison(
        expected_point_ids=(),
        actual_point_ids=(),
    )

    assert not comparison.is_consistent


def test_missing_points():

    comparison = make_comparison(
        actual_point_ids=(POINT_A,),
    )

    assert comparison.missing_point_ids == (
        POINT_B,
    )

    assert not comparison.is_consistent


def test_unexpected_points():

    comparison = make_comparison(
        actual_point_ids=(
            POINT_A,
            POINT_B,
            POINT_C,
        ),
    )

    assert comparison.unexpected_point_ids == (
        POINT_C,
    )

    assert not comparison.is_consistent


def test_equal_count_different_ids():

    comparison = make_comparison(
        actual_point_ids=(
            POINT_A,
            POINT_C,
        ),
    )

    assert comparison.expected_count == (
        comparison.actual_count
    )

    assert comparison.missing_point_ids == (
        POINT_B,
    )

    assert comparison.unexpected_point_ids == (
        POINT_C,
    )

    assert not comparison.is_consistent


def test_payload_mismatch():

    comparison = make_comparison(
        payload_mismatch_ids=(POINT_A,),
    )

    assert comparison.payload_mismatch_count == 1

    assert not comparison.is_consistent


def test_invalid_vector():

    comparison = make_comparison(
        invalid_vector_ids=(POINT_B,),
    )

    assert comparison.invalid_vector_count == 1

    assert not comparison.is_consistent


def test_multiple_inconsistencies():

    comparison = make_comparison(
        actual_point_ids=(
            POINT_A,
            POINT_C,
        ),
        payload_mismatch_ids=(POINT_A,),
        invalid_vector_ids=(POINT_C,),
    )

    assert len(comparison.missing_point_ids) == 1

    assert len(comparison.unexpected_point_ids) == 1

    assert comparison.payload_mismatch_count == 1

    assert comparison.invalid_vector_count == 1

    assert not comparison.is_consistent


def test_point_order_independent():

    comparison = make_comparison(
        actual_point_ids=(
            POINT_B,
            POINT_A,
        ),
    )

    assert comparison.is_consistent


@pytest.mark.parametrize(
    "field",
    [
        "expected_point_ids",
        "actual_point_ids",
        "payload_mismatch_ids",
        "invalid_vector_ids",
    ],
)
def test_duplicate_point_ids(field):

    with pytest.raises(ValidationError):

        make_comparison(
            **{
                field: (
                    POINT_A,
                    POINT_A,
                )
            }
        )


@pytest.mark.parametrize(
    "point_id",
    [
        "invalid",
        "",
        POINT_A.upper(),
    ],
)
def test_invalid_point_id(point_id):

    with pytest.raises(ValidationError):

        make_comparison(
            actual_point_ids=(point_id,),
        )


def test_unknown_payload_mismatch():

    with pytest.raises(ValidationError):

        make_comparison(
            payload_mismatch_ids=(POINT_C,),
        )


def test_unknown_invalid_vector():

    with pytest.raises(ValidationError):

        make_comparison(
            invalid_vector_ids=(POINT_C,),
        )


@pytest.mark.parametrize(
    "field",
    [
        "payloads_verified",
        "vectors_verified",
    ],
)
def test_unverified_storage(field):

    comparison = make_comparison(
        **{field: False}
    )

    assert not comparison.is_consistent


def test_incomplete_inspection():

    comparison = make_comparison(
        inspection_complete=False,
        payloads_verified=False,
        vectors_verified=False,
    )

    assert not comparison.is_consistent


def test_incomplete_inspection_cannot_be_verified():

    with pytest.raises(ValidationError):

        make_comparison(
            inspection_complete=False,
        )


def test_default_comparison_is_fail_closed():

    comparison = StorageComparison()

    assert not comparison.is_consistent

    assert not comparison.inspection_complete


def test_consistent_result():

    result = make_result()

    assert result.verification_passed

    assert not result.requires_recovery

    assert not result.safe_to_skip


@pytest.mark.parametrize(
    "overrides",
    [
        {"registry_available": False},
        {"storage_available": False},
        {"configuration_matches": False},
        {"configuration_matches": None},
        {"collection_compatible": False},
        {"collection_compatible": None},
        {"registry_status": "pending"},
        {"registry_status": "indexing"},
        {"registry_status": "failed"},
        {"comparison": None},
        {
            "recovery_action":
                RecoveryAction.MANUAL_REVIEW
        },
    ],
)
def test_false_consistency_rejected(overrides):

    with pytest.raises(ValidationError):

        make_result(**overrides)


def test_inconsistent_comparison_rejected():

    with pytest.raises(ValidationError):

        make_result(
            comparison=make_comparison(
                actual_point_ids=(POINT_A,),
            ),
        )


def test_missing_points_recovery():

    result = make_result(
        status=ReconciliationStatus.MISSING_POINTS,
        recovery_action=RecoveryAction.REINDEX_REQUIRED,
        comparison=make_comparison(
            actual_point_ids=(POINT_A,),
        ),
    )

    assert result.requires_recovery

    assert not result.verification_passed

    assert not result.safe_to_skip


def test_orphaned_points():

    result = make_result(
        status=ReconciliationStatus.ORPHANED_POINTS,
        recovery_action=RecoveryAction.MANUAL_REVIEW,
        registry_status=None,
        configuration_matches=None,
        comparison=StorageComparison(
            actual_point_ids=(POINT_A,),
            inspection_complete=True,
        ),
    )

    assert result.requires_recovery

    assert not result.safe_to_skip


def test_storage_unavailable():

    result = make_result(
        status=ReconciliationStatus.STORAGE_UNAVAILABLE,
        recovery_action=RecoveryAction.RETRY_VERIFICATION,
        storage_available=False,
        collection_compatible=None,
        comparison=None,
    )

    assert not result.verification_passed

    assert not result.safe_to_skip


def test_registry_unavailable():

    result = make_result(
        status=ReconciliationStatus.REGISTRY_UNAVAILABLE,
        recovery_action=RecoveryAction.RETRY_VERIFICATION,
        registry_available=False,
        registry_status=None,
        comparison=None,
    )

    assert not result.verification_passed


def test_invalid_storage_availability():

    with pytest.raises(ValidationError):

        make_result(
            status=ReconciliationStatus.STORAGE_UNAVAILABLE,
            recovery_action=RecoveryAction.RETRY_VERIFICATION,
            storage_available=True,
        )


def test_invalid_registry_availability():

    with pytest.raises(ValidationError):

        make_result(
            status=ReconciliationStatus.REGISTRY_UNAVAILABLE,
            recovery_action=RecoveryAction.RETRY_VERIFICATION,
            registry_available=True,
        )


def test_nonconsistent_requires_action():

    with pytest.raises(ValidationError):

        make_result(
            status=ReconciliationStatus.MISSING_POINTS,
            recovery_action=RecoveryAction.NONE,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", "invalid"),
        ("collection_name", ""),
        ("collection_name", " "),
        ("reason", ""),
        ("reason", " "),
        ("registry_status", "unknown"),
    ],
)
def test_invalid_result_fields(field, value):

    with pytest.raises(ValidationError):

        make_result(**{field: value})


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_metrics(value):

    with pytest.raises(ValidationError):

        ReconciliationMetrics(
            total_ms=value,
        )


def test_metrics_defaults():

    metrics = ReconciliationMetrics()

    assert metrics.total_ms == 0

    assert metrics.registry_lookup_ms == 0

    assert metrics.storage_inspection_ms == 0


def test_result_immutable():

    result = make_result()

    with pytest.raises(ValidationError):

        result.status = (
            ReconciliationStatus.MISSING_POINTS
        )


def test_serialized_result():

    result = make_result()

    data = result.model_dump(mode="json")

    assert data["status"] == "consistent"

    assert data["verification_passed"] is True

    assert data["safe_to_skip"] is False

    assert data["comparison"]["expected_count"] == 2

    assert data["comparison"]["is_consistent"] is True


def test_deterministic_result():

    first = make_result()

    second = make_result()

    assert first == second

    assert (
        first.model_dump_json()
        == second.model_dump_json()
    )
