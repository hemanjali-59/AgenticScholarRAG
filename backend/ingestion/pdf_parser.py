
import logging
from pathlib import Path

from typing import Literal

from backend.core.config import settings

import pymupdf

from backend.ingestion.exceptions import (
    PDFParsingError,
    NoExtractableTextError,
    EncryptedPDFError,
)

from backend.ingestion.schemas import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)

logger = logging.getLogger(__name__)


class PDFParser:
    """Extract page-level text and metadata from PDFs."""

    def __init__(
        self,
        strategy: Literal[
            "original",
            "sorted",
            "blocks",
        ] | None=None,
    ) -> None:

        self.strategy = (
            strategy
            if strategy is not None
            else settings.pdf_extraction_strategy
        )

        if self.strategy not in {
            "original",
            "sorted",
            "blocks",
        }:
            raise ValueError(
                f"Unsupported extraction strategy: "
                f"{self.strategy}"
            )

    def parse(
        self,
        file_path: str | Path,
        document_id: str,
    ) -> ParsedDocument:
        """Parse a validated PDF into structured content."""

        path = Path(file_path)

        try:
            with pymupdf.open(str(path)) as document:

                if not document.is_pdf:
                    raise PDFParsingError(
                        "Document is not a PDF"
                    )

                if document.needs_pass:
                    raise EncryptedPDFError(
                        "Password-protected PDFs "
                        "cannot be parsed"
                    )

                if document.page_count == 0:
                    raise PDFParsingError(
                        "PDF contains no pages"
                    )

                metadata = self._extract_metadata(
                    document=document,
                    path=path,
                    document_id=document_id,
                )

                pages = self._extract_pages(document)

                if not any(
                    not page.is_empty for page in pages
                ):
                    raise NoExtractableTextError(
                        "No extractable text found. "
                        "The document may require OCR."
                    )

                result = ParsedDocument(
                    metadata=metadata,
                    pages=pages,
                )

        except (
            PDFParsingError,
            EncryptedPDFError,
        ):
            raise

        except Exception as exc:
            raise PDFParsingError(
                f"Failed to parse PDF: {path.name}"
            ) from exc

        logger.info(
            "Parsed PDF: %s | Pages: %d | Words: %d",
            path.name,
            result.metadata.total_pages,
            result.total_words,
        )

        return result

    def _extract_metadata(
        self,
        document: pymupdf.Document,
        path: Path,
        document_id: str,
    ) -> DocumentMetadata:

        raw_metadata = document.metadata or {}

        return DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            file_size_bytes=path.stat().st_size,
            file_type="application/pdf",
            total_pages=document.page_count,
            title=self._normalize_metadata(
                raw_metadata.get("title")
            ),
            author=self._normalize_metadata(
                raw_metadata.get("author")
            ),
            subject=self._normalize_metadata(
                raw_metadata.get("subject")
            ),
            keywords=self._normalize_metadata(
                raw_metadata.get("keywords")
            ),
        )

    def _extract_pages(
        self,
        document: pymupdf.Document,
    ) -> list[PageContent]:

        pages = []

        for page_index, page in enumerate(document):

            text = self._extract_page_text(page)

            page_content = PageContent(
                page_number=page_index + 1,
                text=text,
                width=page.rect.width,
                height=page.rect.height,
            )

            if page_content.is_empty:
                logger.debug(
                    "No text extracted from page %d",
                    page_content.page_number,
                )

            pages.append(page_content)

        return pages

    def _extract_page_text(
        self,
        page: pymupdf.Page,
    ) -> str:

        """Extract text using the configured strategy."""

        if self.strategy == "original":
            return page.get_text(
                "text",
                sort=False,
            )

        if self.strategy == "sorted":
            return page.get_text(
                "text",
                sort=True,
            )

        if self.strategy == "blocks":

            blocks = page.get_text(
                "blocks",
                sort=False,
            )

            return "\n".join(
                block[4].strip()
                for block in blocks
                if block[6] == 0
                and block[4].strip()
            )

        raise PDFParsingError(
            f"Unsupported extraction strategy: "
            f"{self.strategy}"
        )

    @staticmethod
    def _normalize_metadata(
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        normalized = value.strip()

        return normalized or None
