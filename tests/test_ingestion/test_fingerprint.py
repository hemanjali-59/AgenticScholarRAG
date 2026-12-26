
import hashlib
import shutil

import pymupdf
import pytest

from backend.ingestion.fingerprint import DocumentFingerprinter
from backend.ingestion.exceptions import FingerprintError


@pytest.fixture
def fingerprinter():
    return DocumentFingerprinter()


@pytest.fixture
def sample_pdf(tmp_path):

    path = tmp_path / "research.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ScholarRAG research document."
        )

        document.save(str(path))

    return path


def test_fingerprint_format(
    fingerprinter, sample_pdf
):

    fingerprint = fingerprinter.generate(sample_pdf)

    assert len(fingerprint) == 64

    assert all(
        character in "0123456789abcdef"
        for character in fingerprint
    )


def test_deterministic_fingerprint(
    fingerprinter, sample_pdf
):

    first = fingerprinter.generate(sample_pdf)
    second = fingerprinter.generate(sample_pdf)

    assert first == second


def test_identical_content_different_filenames(
    fingerprinter, sample_pdf, tmp_path
):

    copied_pdf = tmp_path / "renamed.pdf"

    shutil.copyfile(sample_pdf, copied_pdf)

    assert (
        fingerprinter.generate(sample_pdf)
        == fingerprinter.generate(copied_pdf)
    )


def test_different_content_different_fingerprints(
    fingerprinter, tmp_path
):

    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"

    first.write_bytes(b"Research document A")
    second.write_bytes(b"Research document B")

    assert (
        fingerprinter.generate(first)
        != fingerprinter.generate(second)
    )


def test_fingerprint_matches_hashlib(
    fingerprinter, sample_pdf
):

    expected = hashlib.sha256(
        sample_pdf.read_bytes()
    ).hexdigest()

    assert (
        fingerprinter.generate(sample_pdf)
        == expected
    )


def test_generate_from_bytes(fingerprinter):

    content = b"ScholarRAG"

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert (
        fingerprinter.generate_from_bytes(content)
        == expected
    )


def test_file_and_bytes_fingerprints_match(
    fingerprinter, sample_pdf
):

    assert (
        fingerprinter.generate(sample_pdf)
        == fingerprinter.generate_from_bytes(
            sample_pdf.read_bytes()
        )
    )


def test_verify_matching_fingerprint(
    fingerprinter, sample_pdf
):

    fingerprint = fingerprinter.generate(sample_pdf)

    assert fingerprinter.verify(
        sample_pdf, fingerprint
    )


def test_verify_modified_file(
    fingerprinter, tmp_path
):

    path = tmp_path / "research.pdf"

    path.write_bytes(b"Original content")

    fingerprint = fingerprinter.generate(path)

    path.write_bytes(b"Modified content")

    assert not fingerprinter.verify(
        path, fingerprint
    )


def test_missing_file(
    fingerprinter, tmp_path
):

    with pytest.raises(FingerprintError):
        fingerprinter.generate(
            tmp_path / "missing.pdf"
        )


def test_invalid_buffer_size():

    with pytest.raises(ValueError):
        DocumentFingerprinter(buffer_size=0)

    with pytest.raises(ValueError):
        DocumentFingerprinter(buffer_size=-1)


def test_different_buffer_sizes(
    sample_pdf
):

    small_buffer = DocumentFingerprinter(
        buffer_size=16
    )

    large_buffer = DocumentFingerprinter(
        buffer_size=1024 * 1024
    )

    assert (
        small_buffer.generate(sample_pdf)
        == large_buffer.generate(sample_pdf)
    )


def test_large_file_streaming(
    fingerprinter, tmp_path
):

    path = tmp_path / "large.pdf"

    content = b"ScholarRAG" * 300_000

    path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert (
        fingerprinter.generate(path)
        == expected
    )


def test_empty_file_fingerprint(
    fingerprinter, tmp_path
):

    path = tmp_path / "empty.pdf"

    path.touch()

    expected = hashlib.sha256(
        b""
    ).hexdigest()

    assert (
        fingerprinter.generate(path)
        == expected
    )
