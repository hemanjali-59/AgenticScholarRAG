
import pymupdf
import pytest

from backend.ingestion.validator import PDFValidator

from backend.ingestion.exceptions import (
    DocumentValidationError,
    DocumentNotFoundError,
    UnsupportedFileTypeError,
    EmptyDocumentError,
    FileTooLargeError,
    CorruptedPDFError,
    EncryptedPDFError,
    PageLimitExceededError,
)


@pytest.fixture
def validator():
    return PDFValidator(
        max_file_size_mb=50,
        max_pdf_pages=500,
    )


@pytest.fixture
def valid_pdf(tmp_path):

    path = tmp_path / "research.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ScholarRAG research document."
        )

        document.save(str(path))

    return path


def test_valid_pdf(validator, valid_pdf):

    result = validator.validate(valid_pdf)

    assert result == valid_pdf.resolve()


def test_missing_document(validator, tmp_path):

    with pytest.raises(DocumentNotFoundError):
        validator.validate(tmp_path / "missing.pdf")


def test_directory_instead_of_file(
    validator, tmp_path
):

    with pytest.raises(DocumentValidationError):
        validator.validate(tmp_path)


def test_unsupported_extension(
    validator, tmp_path
):

    path = tmp_path / "research.txt"
    path.write_text("Not a PDF")

    with pytest.raises(UnsupportedFileTypeError):
        validator.validate(path)


def test_empty_pdf(validator, tmp_path):

    path = tmp_path / "empty.pdf"
    path.touch()

    with pytest.raises(EmptyDocumentError):
        validator.validate(path)


def test_file_too_large(tmp_path):

    validator = PDFValidator(
        max_file_size_mb=1
    )

    path = tmp_path / "large.pdf"

    path.write_bytes(
        b"x" * (1024 * 1024 + 1)
    )

    with pytest.raises(FileTooLargeError):
        validator.validate(path)


def test_invalid_pdf_signature(
    validator, tmp_path
):

    path = tmp_path / "fake.pdf"
    path.write_text("This is not a PDF")

    with pytest.raises(CorruptedPDFError):
        validator.validate(path)


def test_corrupted_pdf(validator, tmp_path):

    path = tmp_path / "corrupted.pdf"

    path.write_bytes(
        b"%PDF-1.7\nInvalid PDF content"
    )

    with pytest.raises(CorruptedPDFError):
        validator.validate(path)


def test_encrypted_pdf(validator, tmp_path):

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
        validator.validate(path)


def test_page_limit_exceeded(tmp_path):

    validator = PDFValidator(
        max_pdf_pages=1
    )

    path = tmp_path / "multiple_pages.pdf"

    with pymupdf.open() as document:

        document.new_page()
        document.new_page()

        document.save(str(path))

    with pytest.raises(PageLimitExceededError):
        validator.validate(path)


def test_uppercase_extension(
    validator, valid_pdf
):

    path = valid_pdf.with_name("research.PDF")

    valid_pdf.rename(path)

    assert validator.validate(path) == path.resolve()


def test_invalid_configuration():

    with pytest.raises(ValueError):
        PDFValidator(max_file_size_mb=0)

    with pytest.raises(ValueError):
        PDFValidator(max_pdf_pages=0)
