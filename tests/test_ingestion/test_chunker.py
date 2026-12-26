
import pytest

from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from backend.ingestion.chunker import TokenAwareChunker
from backend.ingestion.schemas import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)
from backend.services.tokenizer_service import TokenizerService


@pytest.fixture
def tokenizer():

    vocabulary = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "machine": 4,
        "learning": 5,
        "research": 6,
        "model": 7,
        "data": 8,
        "a": 9,
        "##a": 10,
        ".": 11,
    }

    raw = Tokenizer(
        WordPiece(
            vocab=vocabulary,
            unk_token="[UNK]",
        )
    )

    raw.pre_tokenizer = Whitespace()

    raw.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[
            ("[CLS]", 2),
            ("[SEP]", 3),
        ],
    )

    return TokenizerService(
        tokenizer=raw,
        max_tokens=512,
    )


@pytest.fixture
def chunker(tokenizer):

    return TokenAwareChunker(
        tokenizer=tokenizer,
        target_tokens=8,
        max_tokens=12,
    )


def make_document(*page_texts):

    return ParsedDocument(
        metadata=DocumentMetadata(
            document_id="a" * 64,
            filename="research.pdf",
            file_size_bytes=1024,
            total_pages=len(page_texts),
        ),
        pages=[
            PageContent(
                page_number=index + 1,
                text=text,
                width=612,
                height=792,
            )
            for index, text in enumerate(page_texts)
        ],
    )


def test_single_short_chunk(chunker):

    document = make_document(
        "machine learning research."
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 1

    assert chunks[0].text == (
        "machine learning research."
    )


def test_sentence_packing(chunker):

    document = make_document(
        "machine learning. research model."
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 1


def test_target_budget(chunker):

    document = make_document(
        "machine learning research model. "
        "machine learning research model. "
        "machine learning research model."
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 2


def test_maximum_budget(chunker):

    document = make_document(
        " ".join(["machine"] * 100)
    )

    chunks = chunker.chunk(document)

    assert all(
        chunk.token_count <= 12
        for chunk in chunks
    )


def test_exact_maximum_budget(chunker):

    text = " ".join(["machine"] * 12)

    chunks = chunker.chunk(
        make_document(text)
    )

    assert len(chunks) == 1
    assert chunks[0].token_count == 12


def test_oversized_sentence(chunker):

    text = " ".join(["machine"] * 30)

    chunks = chunker.chunk(
        make_document(text)
    )

    assert len(chunks) == 3

    assert [
        chunk.token_count
        for chunk in chunks
    ] == [12, 12, 6]


def test_long_word_fallback(chunker):

    text = "a" * 30

    chunks = chunker.chunk(
        make_document(text)
    )

    assert len(chunks) == 3

    assert "".join(
        chunk.text for chunk in chunks
    ) == text

    assert all(
        chunk.token_count <= 12
        for chunk in chunks
    )


def test_content_preserved(chunker):

    text = " ".join(["machine"] * 100)

    chunks = chunker.chunk(
        make_document(text)
    )

    assert text.split() == [
        word
        for chunk in chunks
        for word in chunk.text.split()
    ]


def test_page_boundaries(chunker):

    document = make_document(
        "machine learning.",
        "research model.",
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 2

    assert [
        chunk.page_number
        for chunk in chunks
    ] == [1, 2]


def test_section_boundaries(chunker):

    document = make_document(
        "I. INTRODUCTION\nmachine learning.\n"
        "II. METHODOLOGY\nresearch model."
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 2

    assert chunks[0].section_title == "INTRODUCTION"
    assert chunks[1].section_title == "METHODOLOGY"


def test_section_hierarchy(chunker):

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\nresearch data."
    )

    chunks = chunker.chunk(document)

    assert chunks[-1].section_path == [
        "METHODOLOGY",
        "Data Collection",
    ]


def test_cross_page_context(chunker):

    document = make_document(
        "II. METHODOLOGY\nmachine learning.",
        "research model.",
    )

    chunks = chunker.chunk(document)

    assert chunks[-1].section_title == "METHODOLOGY"
    assert chunks[-1].page_number == 2


def test_metadata_preserved(chunker):

    chunk = chunker.chunk(
        make_document("machine learning.")
    )[0]

    assert chunk.document_id == "a" * 64
    assert chunk.filename == "research.pdf"


def test_chunk_indices(chunker):

    document = make_document(
        " ".join(["machine"] * 50)
    )

    chunks = chunker.chunk(document)

    assert [
        chunk.chunk_index
        for chunk in chunks
    ] == list(range(len(chunks)))


def test_segment_indices(chunker):

    document = make_document(
        "machine learning.",
        "research model.",
    )

    chunks = chunker.chunk(document)

    assert [
        chunk.segment_index
        for chunk in chunks
    ] == [0, 1]


def test_token_count_accuracy(chunker, tokenizer):

    document = make_document(
        " ".join(["machine"] * 50)
    )

    chunks = chunker.chunk(document)

    assert all(
        chunk.token_count
        == tokenizer.count_tokens(chunk.text)
        for chunk in chunks
    )


def test_embedding_model_capacity(chunker, tokenizer):

    document = make_document(
        " ".join(["machine"] * 100)
    )

    chunks = chunker.chunk(document)

    assert all(
        tokenizer.fits_model(chunk.text)
        for chunk in chunks
    )


def test_empty_pages(chunker):

    document = make_document(
        "",
        "machine learning.",
        "",
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 1
    assert chunks[0].page_number == 2


def test_empty_document(chunker):

    assert chunker.chunk(
        make_document("", "   ")
    ) == []


def test_no_empty_chunks(chunker):

    document = make_document(
        "\n\nmachine learning.\n\n"
    )

    chunks = chunker.chunk(document)

    assert all(
        chunk.text.strip()
        for chunk in chunks
    )


def test_deterministic_output(chunker):

    document = make_document(
        " ".join(["machine"] * 50)
    )

    first = chunker.chunk(document)
    second = chunker.chunk(document)

    assert first == second


def test_original_document_unchanged(chunker):

    document = make_document(
        "machine learning research."
    )

    original = document.model_dump()

    chunker.chunk(document)

    assert document.model_dump() == original


def test_reference_content_preserved(chunker):

    text = (
        "REFERENCES\n"
        "[1] machine learning.\n"
        "[2] research model."
    )

    chunks = chunker.chunk(
        make_document(text)
    )

    assert text.split() == [
        word
        for chunk in chunks
        for word in chunk.text.split()
    ]


@pytest.mark.parametrize(
    "target, maximum",
    [
        (0, 12),
        (-1, 12),
        (8, 0),
        (8, -1),
        (20, 12),
        (384, 511),
    ],
)
def test_invalid_configuration(
    tokenizer,
    target,
    maximum,
):

    with pytest.raises(ValueError):

        TokenAwareChunker(
            tokenizer=tokenizer,
            target_tokens=target,
            max_tokens=maximum,
        )


def test_equal_target_and_maximum(tokenizer):

    chunker = TokenAwareChunker(
        tokenizer=tokenizer,
        target_tokens=12,
        max_tokens=12,
    )

    chunks = chunker.chunk(
        make_document(
            " ".join(["machine"] * 24)
        )
    )

    assert len(chunks) == 2

    assert all(
        chunk.token_count == 12
        for chunk in chunks
    )
