
import logging

from backend.ingestion.schemas import (
    DocumentSegment,
    ParsedDocument,
)
from backend.ingestion.section_detector import (
    DetectedHeading,
    SectionDetector,
)

logger = logging.getLogger(__name__)


class DocumentSegmenter:
    """Split documents into page-specific academic sections."""

    def __init__(
        self,
        section_detector: SectionDetector | None=None,
    ) -> None:

        self.section_detector = (
            section_detector
            if section_detector is not None
            else SectionDetector()
        )

    @staticmethod
    def _update_section_path(
        hierarchy: list[tuple[int, str]],
        heading: DetectedHeading,
    ) -> None:
        """Update the active academic section hierarchy."""

        while (
            hierarchy
            and hierarchy[-1][0] >= heading.level
        ):
            hierarchy.pop()

        hierarchy.append(
            (heading.level, heading.title)
        )

    def segment(
        self,
        document: ParsedDocument,
    ) -> list[DocumentSegment]:

        segments: list[DocumentSegment] = []

        hierarchy: list[tuple[int, str]] = []

        for page in document.pages:

            if page.is_empty:
                continue

            buffer: list[str] = []

            def flush_buffer() -> None:

                text = "\n".join(buffer).strip()

                if text:

                    segments.append(
                        DocumentSegment(
                            document_id=(
                                document.metadata.document_id
                            ),
                            filename=(
                                document.metadata.filename
                            ),
                            page_number=page.page_number,
                            segment_index=len(segments),
                            text=text,
                            section_path=[
                                title
                                for _, title in hierarchy
                            ],
                        )
                    )

                buffer.clear()

            for line in page.text.splitlines():

                heading = self.section_detector.detect(
                    line
                )

                if heading is None:

                    buffer.append(line)
                    continue

                # Complete the previous section before
                # changing its hierarchy.
                flush_buffer()

                self._update_section_path(
                    hierarchy,
                    heading,
                )

                # Preserve the original heading text,
                # including inline abstract content.
                buffer.append(line)

            # Keep segments within physical page boundaries.
            flush_buffer()

        logger.info(
            "Segmented document: %s | Pages: %d | Segments: %d",
            document.metadata.filename,
            document.metadata.total_pages,
            len(segments),
        )

        return segments
