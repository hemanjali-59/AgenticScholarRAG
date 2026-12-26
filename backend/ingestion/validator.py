
import logging
from pathlib import Path

import pymupdf

from backend.core.config import settings

from backend.ingestion.exceptions import (
    DocumentValidationError,
    DocumentNotFoundError,
    UnsupportedFileTypeError,
    EmptyDocumentError,
    FileTooLargeError,
    CorruptedPDFError,
    EncryptedPDFError,
    PageLimitExceededError,
    DocumentAccessError,
)

logger = logging.getLogger(__name__)


class PDFValidator:
    """Validate PDF documents before ingestion."""

    def __init__(
        self,
        max_file_size_mb: int | None=None,
        max_pdf_pages: int | None=None,
    ) -> None:

        self.max_file_size_mb = (
            max_file_size_mb
            if max_file_size_mb is not None
            else settings.max_file_size_mb
        )

        self.max_pdf_pages = (
            max_pdf_pages
            if max_pdf_pages is not None
            else settings.max_pdf_pages
        )

        if self.max_file_size_mb <= 0:
            raise ValueError(
                "Maximum file size must be positive"
            )

        if self.max_pdf_pages <= 0:
            raise ValueError(
                "Maximum page count must be positive"
            )

        self.max_file_size_bytes = (
            self.max_file_size_mb * 1024 * 1024
        )

        self.allowed_extensions = {
            extension.lower()
            for extension in settings.allowed_file_extensions
        }

    def validate(
        self,
        file_path: str | Path,
    ) -> Path:
        """Validate a PDF and return its resolved path."""

        path = Path(file_path).expanduser().resolve()

        self._validate_path(path)
        self._validate_extension(path)
        self._validate_size(path)
        self._validate_signature(path)
        self._validate_pdf_structure(path)

        logger.info(
            "PDF validation successful: %s",
            path.name,
        )

        return path

    def _validate_path(self, path: Path) -> None:

        if not path.exists():
            raise DocumentNotFoundError(
                f"Document not found: {path.name}"
            )

        if not path.is_file():
            raise DocumentValidationError(
                f"Path is not a regular file: {path.name}"
            )

    def _validate_extension(self, path: Path) -> None:

        if path.suffix.lower() not in self.allowed_extensions:
            raise UnsupportedFileTypeError(
                f"Unsupported file extension: {path.suffix}"
            )

    def _validate_size(self, path: Path) -> None:

        try:
            file_size = path.stat().st_size

        except OSError as exc:
            raise DocumentAccessError(
                f"Unable to access document: {path.name}"
            ) from exc

        if file_size == 0:
            raise EmptyDocumentError(
                f"Document is empty: {path.name}"
            )

        if file_size > self.max_file_size_bytes:
            raise FileTooLargeError(
                f"Document exceeds the "
                f"{self.max_file_size_mb} MB limit"
            )

    def _validate_signature(self, path: Path) -> None:

        try:
            with path.open("rb") as file:
                header = file.read(1024)

        except OSError as exc:
            raise DocumentAccessError(
                f"Unable to read document: {path.name}"
            ) from exc

        if b"%PDF-" not in header:
            raise CorruptedPDFError(
                "File does not contain a valid PDF signature"
            )

    def _validate_pdf_structure(self, path: Path) -> None:

        try:
            with pymupdf.open(str(path)) as document:

                if not document.is_pdf:
                    raise CorruptedPDFError(
                        "Document is not a valid PDF"
                    )

                if document.needs_pass:
                    raise EncryptedPDFError(
                        "Password-protected PDFs are not supported"
                    )

                if document.page_count == 0:
                    raise EmptyDocumentError(
                        "PDF contains no pages"
                    )

                if document.page_count > self.max_pdf_pages:
                    raise PageLimitExceededError(
                        f"PDF exceeds the "
                        f"{self.max_pdf_pages}-page limit"
                    )

                if document.is_repaired:
                    raise CorruptedPDFError(
                        "PDF contains structural damage "
                        "and required automatic repair"
                    )

        except DocumentValidationError:
            raise

        except OSError as exc:
            raise DocumentAccessError(
                f"Unable to access PDF: {path.name}"
            ) from exc

        except Exception as exc:
            raise CorruptedPDFError(
                f"Unable to parse PDF: {path.name}"
            ) from exc
