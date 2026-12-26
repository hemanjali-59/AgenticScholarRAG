
from uuid import UUID

import pytest

from backend.ingestion.chunk_finalizer import ChunkFinalizer
from backend.ingestion.exceptions import ChunkingError
from backend.ingestion.schemas import ChunkDraft

from tests.test_ingestion.test_chunker import tokenizer


@pytest.fixture
def finalizer(tokenizer):

    return ChunkFinalizer(
        tokenizer=tokenizer,
        overlap_tokens=4,
        max_tokens=12,
    )


def make_draft(
    text,
    index=0,
    page=1,
    segment=0,
    section_path=None,
    document_id=None,
):

    return ChunkDraft(
        document_id=document_id or "a" * 64,
        filename="research.pdf",
        page_number=page,
        segment_index=segment,
        chunk_index=index,
        text=text,
        token_count=len(text.split()),
        section_path=(
            section_path
            if section_path is not None
            else ["Methodology"]
        ),
    )


def test_empty_drafts(finalizer):

    assert finalizer.finalize([]) == []


def test_single_chunk(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning.")
    ])

    assert len(chunks) == 1
    assert not chunks[0].has_overlap


def test_original_text_preserved(finalizer):

    text = "machine learning research."

    chunk = finalizer.finalize([
        make_draft(text)
    ])[0]

    assert chunk.original_text == text


def test_overlap_added(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ])

    assert chunks[1].has_overlap

    assert chunks[1].overlap_text == (
        "machine learning."
    )


def test_overlap_token_limit(finalizer):

    chunks = finalizer.finalize([
        make_draft(
            "machine learning research model data."
        ),
        make_draft("research model.", index=1),
    ])

    assert chunks[1].overlap_token_count <= 4


def test_complete_sentence_preferred(finalizer):

    chunks = finalizer.finalize([
        make_draft(
            "machine learning. research model."
        ),
        make_draft("research data.", index=1),
    ])

    assert chunks[1].overlap_text == (
        "research model."
    )


def test_word_fallback(finalizer):

    chunks = finalizer.finalize([
        make_draft(
            "machine learning research model data."
        ),
        make_draft("research model.", index=1),
    ])

    assert chunks[1].overlap_text == (
        "research model data."
    )


def test_no_cross_page_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft(
            "research model.",
            index=1,
            page=2,
        ),
    ])

    assert not chunks[1].has_overlap


def test_no_cross_segment_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft(
            "research model.",
            index=1,
            segment=1,
        ),
    ])

    assert not chunks[1].has_overlap


def test_no_cross_section_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft(
            "machine learning.",
            section_path=["Introduction"],
        ),
        make_draft(
            "research model.",
            index=1,
            section_path=["Methodology"],
        ),
    ])

    assert not chunks[1].has_overlap


def test_no_cross_document_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft(
            "research model.",
            index=1,
            document_id="b" * 64,
        ),
    ])

    assert not chunks[1].has_overlap


def test_no_reference_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft(
            "machine learning.",
            section_path=["References"],
        ),
        make_draft(
            "research model.",
            index=1,
            section_path=["References"],
        ),
    ])

    assert not chunks[1].has_overlap


def test_nonconsecutive_chunks(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft(
            "research model.",
            index=3,
        ),
    ])

    assert not chunks[1].has_overlap


def test_adaptive_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft(
            " ".join(["research"] * 10),
            index=1,
        ),
    ])

    assert chunks[1].overlap_token_count <= 2

    assert chunks[1].token_count <= 12


def test_no_capacity_for_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft(
            " ".join(["research"] * 12),
            index=1,
        ),
    ])

    assert not chunks[1].has_overlap

    assert chunks[1].token_count == 12


def test_disabled_overlap(tokenizer):

    finalizer = ChunkFinalizer(
        tokenizer=tokenizer,
        overlap_tokens=0,
        max_tokens=12,
    )

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ])

    assert not any(
        chunk.has_overlap for chunk in chunks
    )


def test_final_token_counts(finalizer, tokenizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ])

    assert all(
        chunk.token_count
        == tokenizer.count_tokens(chunk.text)
        for chunk in chunks
    )


def test_embedding_capacity(finalizer, tokenizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ])

    assert all(
        tokenizer.fits_model(chunk.text)
        for chunk in chunks
    )


def test_uuid_format(finalizer):

    chunk = finalizer.finalize([
        make_draft("machine learning.")
    ])[0]

    assert UUID(chunk.chunk_id).version == 5


def test_deterministic_ids(finalizer):

    drafts = [
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ]

    first = finalizer.finalize(drafts)
    second = finalizer.finalize(drafts)

    assert [
        chunk.chunk_id for chunk in first
    ] == [
        chunk.chunk_id for chunk in second
    ]


def test_unique_ids(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft("machine learning.", index=1),
    ])

    assert len({
        chunk.chunk_id for chunk in chunks
    }) == 2


def test_content_change_changes_id(finalizer):

    first = finalizer.finalize([
        make_draft("machine learning.")
    ])[0]

    second = finalizer.finalize([
        make_draft("research model.")
    ])[0]

    assert first.chunk_id != second.chunk_id


def test_previous_chunk_link(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ])

    assert chunks[1].previous_chunk_id == (
        chunks[0].chunk_id
    )


def test_citation_label(finalizer):

    chunk = finalizer.finalize([
        make_draft("machine learning.", page=3)
    ])[0]

    assert chunk.citation_label == (
        "research.pdf, p. 3"
    )


def test_section_metadata(finalizer):

    chunk = finalizer.finalize([
        make_draft(
            "research model.",
            section_path=[
                "Methodology",
                "Model Training",
            ],
        )
    ])[0]

    assert chunk.section_title == "Model Training"

    assert chunk.section_label == (
        "Methodology > Model Training"
    )


def test_original_content_reconstruction(finalizer):

    drafts = [
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ]

    chunks = finalizer.finalize(drafts)

    assert [
        draft.text for draft in drafts
    ] == [
        chunk.original_text for chunk in chunks
    ]


def test_drafts_unchanged(finalizer):

    drafts = [
        make_draft("machine learning."),
        make_draft("research model.", index=1),
    ]

    original = [
        draft.model_dump() for draft in drafts
    ]

    finalizer.finalize(drafts)

    assert original == [
        draft.model_dump() for draft in drafts
    ]


def test_no_recursive_overlap(finalizer):

    chunks = finalizer.finalize([
        make_draft("machine learning."),
        make_draft("research model.", index=1),
        make_draft("research data.", index=2),
    ])

    assert chunks[2].overlap_text == (
        "research model."
    )


def test_reject_oversized_draft(finalizer):

    with pytest.raises(ChunkingError):

        finalizer.finalize([
            make_draft(
                " ".join(["machine"] * 13)
            )
        ])


@pytest.mark.parametrize(
    "overlap, maximum",
    [
        (-1, 12),
        (12, 12),
        (13, 12),
        (0, 0),
        (4, 511),
    ],
)
def test_invalid_configuration(
    tokenizer,
    overlap,
    maximum,
):

    with pytest.raises(ValueError):

        ChunkFinalizer(
            tokenizer=tokenizer,
            overlap_tokens=overlap,
            max_tokens=maximum,
        )
