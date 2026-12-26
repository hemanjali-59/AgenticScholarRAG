
import pytest

from backend.ingestion.chunker import TokenAwareChunker
from backend.ingestion.chunk_finalizer import ChunkFinalizer
from evaluation.chunk_quality import ChunkQualityEvaluator

from tests.test_ingestion.test_chunker import (
    tokenizer,
    make_document,
)


@pytest.fixture
def evaluator(tokenizer):

    return ChunkQualityEvaluator(
        tokenizer=tokenizer,
        target_tokens=8,
        max_tokens=12,
        overlap_tokens=4,
        small_chunk_threshold=4,
    )


@pytest.fixture
def sample(tokenizer):

    document = make_document(
        "machine learning research model. "
        "machine learning research model. "
        "machine learning research model."
    )

    chunker = TokenAwareChunker(
        tokenizer=tokenizer,
        target_tokens=8,
        max_tokens=12,
    )

    finalizer = ChunkFinalizer(
        tokenizer=tokenizer,
        max_tokens=12,
        overlap_tokens=4,
    )

    chunks = finalizer.finalize(
        chunker.chunk(document)
    )

    return document, chunks


def test_valid_report(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(
        document,
        chunks,
        chunks,
    )

    assert report["passed"]


def test_chunk_count(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(document, chunks)

    assert report["summary"]["total_chunks"] == len(chunks)


def test_content_preservation(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(document, chunks)

    assert report["summary"]["word_sequence_preserved"]

    assert report["integrity_checks"][
        "character_content_preserved"
    ]


def test_token_distribution(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(document, chunks)

    counts = [
        chunk.token_count for chunk in chunks
    ]

    assert report["token_distribution"]["minimum"] == min(counts)

    assert report["token_distribution"]["maximum"] == max(counts)


def test_percentile(evaluator):

    assert evaluator._percentile(
        [10, 20, 30, 40, 50],
        95,
    ) == 50


def test_empty_percentile(evaluator):

    assert evaluator._percentile([], 95) == 0


def test_zero_denominator(evaluator):

    assert evaluator._percentage(10, 0) == 0


def test_page_coverage(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(document, chunks)

    assert report["coverage"][
        "page_coverage_percentage"
    ] == 100


def test_unique_ids(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(document, chunks)

    assert report["integrity_checks"]["unique_chunk_ids"]


def test_duplicate_ids_detected(evaluator, sample):

    document, chunks = sample

    modified = list(chunks)

    modified[1] = modified[1].model_copy(
        update={
            "chunk_id": modified[0].chunk_id
        }
    )

    report = evaluator.evaluate(
        document,
        modified,
    )

    assert not report["integrity_checks"]["unique_chunk_ids"]

    assert not report["passed"]


def test_invalid_uuid_detected(evaluator, sample):

    document, chunks = sample

    modified = list(chunks)

    modified[0] = modified[0].model_copy(
        update={"chunk_id": "invalid"}
    )

    report = evaluator.evaluate(document, modified)

    assert not report["integrity_checks"]["valid_uuid5_ids"]


def test_incorrect_token_count_detected(evaluator, sample):

    document, chunks = sample

    modified = list(chunks)

    modified[0] = modified[0].model_copy(
        update={"token_count": 999}
    )

    report = evaluator.evaluate(document, modified)

    assert not report["integrity_checks"]["token_counts_accurate"]


def test_oversized_chunk_detected(evaluator, sample):

    document, chunks = sample

    modified = list(chunks)

    modified[0] = modified[0].model_copy(
        update={
            "text": " ".join(["machine"] * 20)
        }
    )

    report = evaluator.evaluate(document, modified)

    assert report["efficiency"]["oversized_chunks"] == 1

    assert not report["passed"]


def test_missing_content_detected(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(
        document,
        chunks[:-1],
    )

    assert not report["integrity_checks"][
        "character_content_preserved"
    ]


def test_empty_chunks_fail(evaluator, sample):

    document, _ = sample

    report = evaluator.evaluate(document, [])

    assert not report["passed"]

    assert report["summary"]["total_chunks"] == 0


def test_reproducibility(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(
        document,
        chunks,
        chunks,
    )

    assert report["reproducibility"]["evaluated"]

    assert report["reproducibility"]["deterministic_ids"]

    assert report["reproducibility"]["identical_outputs"]


def test_reproducibility_not_evaluated(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(document, chunks)

    assert not report["reproducibility"]["evaluated"]

    assert report["reproducibility"]["deterministic_ids"] is None


def test_reproducibility_failure(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(
        document,
        chunks,
        list(reversed(chunks)),
    )

    assert not report["reproducibility"]["deterministic_ids"]

    assert not report["passed"]


def test_wrong_document_metadata(evaluator, sample):

    document, chunks = sample

    modified = list(chunks)

    modified[0] = modified[0].model_copy(
        update={"filename": "wrong.pdf"}
    )

    report = evaluator.evaluate(document, modified)

    assert not report["integrity_checks"][
        "correct_document_metadata"
    ]


def test_invalid_chunk_index(evaluator, sample):

    document, chunks = sample

    modified = list(chunks)

    modified[0] = modified[0].model_copy(
        update={"chunk_index": 99}
    )

    report = evaluator.evaluate(document, modified)

    assert not report["integrity_checks"][
        "sequential_chunk_indices"
    ]


def test_invalid_overlap_link(evaluator, sample):

    document, chunks = sample

    modified = list(chunks)

    modified[1] = modified[1].model_copy(
        update={"previous_chunk_id": "wrong-id"}
    )

    report = evaluator.evaluate(document, modified)

    assert not report["integrity_checks"][
        "valid_overlap_boundaries"
    ]


def test_overlap_metrics(evaluator, sample):

    document, chunks = sample

    report = evaluator.evaluate(document, chunks)

    assert report["summary"]["overlap_tokens"] == sum(
        chunk.overlap_token_count
        for chunk in chunks
    )


def test_evaluation_does_not_mutate_chunks(
    evaluator,
    sample,
):

    document, chunks = sample

    original = [
        chunk.model_dump()
        for chunk in chunks
    ]

    evaluator.evaluate(document, chunks)

    assert original == [
        chunk.model_dump()
        for chunk in chunks
    ]


@pytest.mark.parametrize(
    "target, maximum, overlap",
    [
        (0, 12, 4),
        (20, 12, 4),
        (8, 511, 4),
        (8, 12, -1),
        (8, 12, 12),
    ],
)
def test_invalid_configuration(
    tokenizer,
    target,
    maximum,
    overlap,
):

    with pytest.raises(ValueError):

        ChunkQualityEvaluator(
            tokenizer=tokenizer,
            target_tokens=target,
            max_tokens=maximum,
            overlap_tokens=overlap,
        )
