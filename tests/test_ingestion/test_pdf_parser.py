
import pymupdf
import pytest

from backend.ingestion.pdf_parser import PDFParser

from backend.ingestion.fingerprint import (
    DocumentFingerprinter,
)

from backend.ingestion.exceptions import (
    PDFParsingError,
    NoExtractableTextError,
    EncryptedPDFError,
)

from backend.ingestion.schemas import ParsedDocument


@pytest.fixture
def parser():
    return PDFParser()


@pytest.fixture
def fingerprinter():
    return DocumentFingerprinter()


@pytest.fixture
def sample_pdf(tmp_path):

    path = tmp_path / "research.pdf"

    with pymupdf.open() as document:

        first_page = document.new_page()

        first_page.insert_text(
            (72, 72),
            "Introduction to Artificial Intelligence"
        )

        second_page = document.new_page()

        second_page.insert_text(
            (72, 72),
            "Machine learning enables predictive analytics."
        )

        document.set_metadata({
            "title": "AI Research Paper",
            "author": "ScholarRAG Researcher",
            "subject": "Artificial Intelligence",
            "keywords": "AI, ML, RAG",
        })

        document.save(str(path))

    return path


@pytest.fixture
def parsed_document(
    parser, fingerprinter, sample_pdf
):

    document_id = fingerprinter.generate(sample_pdf)

    return parser.parse(
        sample_pdf,
        document_id,
    )


def test_parse_valid_pdf(parsed_document):

    assert isinstance(
        parsed_document,
        ParsedDocument,
    )


def test_document_metadata(
    parsed_document, sample_pdf
):

    metadata = parsed_document.metadata

    assert metadata.filename == "research.pdf"

    assert metadata.file_size_bytes == (
        sample_pdf.stat().st_size
    )

    assert metadata.file_type == "application/pdf"

    assert metadata.total_pages == 2


def test_document_id_preserved(
    parsed_document, fingerprinter, sample_pdf
):

    assert (
        parsed_document.metadata.document_id
        == fingerprinter.generate(sample_pdf)
    )


def test_embedded_metadata(parsed_document):

    metadata = parsed_document.metadata

    assert metadata.title == "AI Research Paper"

    assert metadata.author == "ScholarRAG Researcher"

    assert metadata.subject == "Artificial Intelligence"

    assert metadata.keywords == "AI, ML, RAG"


def test_page_count(parsed_document):

    assert len(parsed_document.pages) == 2


def test_page_numbering(parsed_document):

    assert [
        page.page_number
        for page in parsed_document.pages
    ] == [1, 2]


def test_page_text_extraction(parsed_document):

    assert (
        "Introduction to Artificial Intelligence"
        in parsed_document.pages[0].text
    )

    assert (
        "Machine learning enables predictive analytics."
        in parsed_document.pages[1].text
    )


def test_page_dimensions(parsed_document):

    for page in parsed_document.pages:

        assert page.width > 0

        assert page.height > 0


def test_document_statistics(parsed_document):

    assert parsed_document.total_characters == sum(
        len(page.text)
        for page in parsed_document.pages
    )

    assert parsed_document.total_words == 9

    assert parsed_document.non_empty_pages == 2


def test_missing_metadata(
    parser, fingerprinter, tmp_path
):

    path = tmp_path / "no_metadata.pdf"

    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Research content"
        )

        document.save(str(path))

    result = parser.parse(
        path,
        fingerprinter.generate(path),
    )

    assert result.metadata.title is None

    assert result.metadata.author is None

    assert result.metadata.subject is None

    assert result.metadata.keywords is None


def test_empty_page_preserved(
    parser, fingerprinter, tmp_path
):

    path = tmp_path / "mixed_pages.pdf"

    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_text(
            (72, 72),
            "First page"
        )

        document.new_page()

        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Third page"
        )

        document.save(str(path))

    result = parser.parse(
        path,
        fingerprinter.generate(path),
    )

    assert len(result.pages) == 3

    assert result.pages[1].is_empty

    assert result.pages[2].page_number == 3

    assert result.non_empty_pages == 2


def test_no_extractable_text(
    parser, fingerprinter, tmp_path
):

    path = tmp_path / "blank.pdf"

    with pymupdf.open() as document:

        document.new_page()

        document.save(str(path))

    with pytest.raises(NoExtractableTextError):

        parser.parse(
            path,
            fingerprinter.generate(path),
        )


def test_missing_file(parser, tmp_path):

    with pytest.raises(PDFParsingError):

        parser.parse(
            tmp_path / "missing.pdf",
            "a" * 64,
        )


def test_corrupted_pdf(
    parser, fingerprinter, tmp_path
):

    path = tmp_path / "corrupted.pdf"

    path.write_bytes(
        b"%PDF-1.7\nInvalid PDF content"
    )

    with pytest.raises(PDFParsingError):

        parser.parse(
            path,
            fingerprinter.generate(path),
        )


def test_encrypted_pdf(
    parser, fingerprinter, tmp_path
):

    path = tmp_path / "encrypted.pdf"

    with pymupdf.open() as document:

        document.new_page()

        document.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-password",
            user_pw="user-password",
        )

    with pytest.raises(EncryptedPDFError):

        parser.parse(
            path,
            fingerprinter.generate(path),
        )


def test_metadata_normalization():

    assert PDFParser._normalize_metadata(
        "  Research Paper  "
    ) == "Research Paper"

    assert PDFParser._normalize_metadata("") is None

    assert PDFParser._normalize_metadata("   ") is None

    assert PDFParser._normalize_metadata(None) is None


def test_serialization(parsed_document):

    result = parsed_document.model_dump()

    assert "metadata" in result

    assert "pages" in result

    assert "total_characters" in result

    assert "total_words" in result

    assert "non_empty_pages" in result

    assert "word_count" in result["pages"][0]


def test_default_extraction_strategy(monkeypatch):

    from backend.core.config import settings

    monkeypatch.setattr(
        settings,
        "pdf_extraction_strategy",
        "original",
    )

    assert PDFParser().strategy == "original"


@pytest.mark.parametrize(
    "strategy",
    ["original", "sorted", "blocks"],
)
def test_supported_extraction_strategies(
    strategy,
    fingerprinter,
    sample_pdf,
):

    parser = PDFParser(strategy=strategy)

    result = parser.parse(
        sample_pdf,
        fingerprinter.generate(sample_pdf),
    )

    assert result.metadata.total_pages == 2

    assert result.total_words == 9

    assert result.non_empty_pages == 2


def test_invalid_extraction_strategy():

    with pytest.raises(ValueError):

        PDFParser(strategy="invalid")


def test_original_preserves_column_order(
    tmp_path,
    fingerprinter,
):

    path = tmp_path / "two_columns.pdf"

    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_text((50, 100), "Left first")
        page.insert_text((50, 130), "Left second")

        page.insert_text((320, 100), "Right first")
        page.insert_text((320, 130), "Right second")

        document.save(str(path))

    result = PDFParser(
        strategy="original"
    ).parse(
        path,
        fingerprinter.generate(path),
    )

    text = result.pages[0].text

    assert (
        text.index("Left first")
        < text.index("Left second")
        < text.index("Right first")
        < text.index("Right second")
    )


def test_extraction_strategy_override(monkeypatch):

    from backend.core.config import settings

    monkeypatch.setattr(
        settings,
        "pdf_extraction_strategy",
        "sorted",
    )

    parser = PDFParser(strategy="blocks")

    assert parser.strategy == "blocks"
