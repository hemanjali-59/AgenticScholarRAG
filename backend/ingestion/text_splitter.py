
import re

from backend.ingestion.section_detector import SectionDetector


class AcademicTextSplitter:
    """Paragraph and sentence splitter for academic text."""

    ABBREVIATIONS = {
        "fig.",
        "figs.",
        "eq.",
        "eqs.",
        "ref.",
        "refs.",
        "sec.",
        "ch.",
        "vol.",
        "no.",
        "nos.",
        "pp.",
        "p.",
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "prof.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "cf.",
        "al.",
        "approx.",
        "dept.",
        "univ.",
        "inc.",
        "ltd.",
    }
    REFERENCE_SECTIONS = {
        "references",
        "bibliography",
    }

    REFERENCE_ENTRY_PATTERN = re.compile(
        r"(?m)^[ \t]*\[\d+\](?=\s)"
    )

    PARAGRAPH_PATTERN = re.compile(
        r"\n[ \t]*\n+"
    )

    SENTENCE_BOUNDARY_PATTERN = re.compile(
        r"""[.!?]+["'”’)\]]*(?=\s|$)"""
    )

    def __init__(self) -> None:

        self.section_detector = SectionDetector()

    @staticmethod
    def normalize_line_wrapping(text: str) -> str:
        """Join PDF-wrapped lines within a paragraph."""

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        return re.sub(
            r"\s+",
            " ",
            text,
        ).strip()

    def split_paragraphs(
        self,
        text: str,
    ) -> list[str]:
        """Split text using explicit paragraph boundaries."""

        if not text.strip():
            return []

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        paragraphs = self.PARAGRAPH_PATTERN.split(
            text
        )

        result = []

        for paragraph in paragraphs:

            normalized = self.normalize_line_wrapping(
                paragraph
            )

            if normalized:
                result.append(normalized)

        return result

    def _is_protected_period(
        self,
        text: str,
        position: int,
    ) -> bool:
        """Check whether a period belongs to an abbreviation."""

        prefix = text[:position + 1]

        # Protect decimal numbers.
        if (
            position > 0
            and position + 1 < len(text)
            and text[position - 1].isdigit()
            and text[position + 1].isdigit()
        ):
            return True

        # Protect known academic abbreviations.
        word_match = re.search(
            r"[A-Za-z.]+\.$",
            prefix,
        )

        if word_match:

            word = word_match.group().casefold()

            if word in self.ABBREVIATIONS:
                return True

        # Protect initials such as A. Kumar.
        if re.search(
            r"(?:^|\s)[A-Z]\.$",
            prefix,
        ):
            return True

        # Protect dotted abbreviations such as U.S.
        if re.search(
            r"(?:\b[A-Za-z]\.){2,}$",
            prefix,
        ):
            return True

        return False

    def split_sentences(
        self,
        text: str,
    ) -> list[str]:
        """Split academic prose into sentence-like units."""

        text = self.normalize_line_wrapping(text)

        if not text:
            return []

        sentences = []
        start = 0

        for match in self.SENTENCE_BOUNDARY_PATTERN.finditer(
            text
        ):

            boundary = match.group()
            end = match.end()

            if boundary.startswith("."):

                if self._is_protected_period(
                    text,
                    match.start(),
                ):
                    continue

            # Avoid splitting an attached citation.
            remaining = text[end:].lstrip()

            if re.match(
                r"^\[\d",
                remaining,
            ):
                continue

            sentence = text[start:end].strip()

            if sentence:
                sentences.append(sentence)

            start = end

        # Preserve incomplete trailing text.
        trailing_text = text[start:].strip()

        if trailing_text:
            sentences.append(trailing_text)

        return sentences

    def split_references(
        self,
        text: str,
    ) -> list[str]:
        """Split numbered bibliography entries."""

        if not text.strip():
            return []

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        matches = list(
            self.REFERENCE_ENTRY_PATTERN.finditer(
                text
            )
        )

        if not matches:
            return self.split(text)

        units: list[str] = []

        # Preserve headings and content continuing
        # from an earlier page.
        prefix = self.normalize_line_wrapping(
            text[:matches[0].start()]
        )

        if prefix:
            units.append(prefix)

        for index, match in enumerate(matches):

            start = match.start()

            end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(text)
            )

            entry = self.normalize_line_wrapping(
                text[start:end]
            )

            if entry:
                units.append(entry)

        return units

    def split(
        self,
        text: str,
        section_title: str | None=None,
    ) -> list[str]:
        """Split academic text using section context."""

        if (
            section_title
            and section_title.strip().casefold()
            in self.REFERENCE_SECTIONS
        ):

            # Avoid recursion when no numbered
            # reference boundaries are available.
            if self.REFERENCE_ENTRY_PATTERN.search(text):
                return self.split_references(text)

        units: list[str] = []
        buffer: list[str] = []

        def flush_buffer() -> None:

            if buffer:

                for paragraph in self.split_paragraphs(
                    "\n".join(buffer)
                ):

                    units.extend(
                        self.split_sentences(paragraph)
                    )

                buffer.clear()

        for line in text.splitlines():

            heading = self.section_detector.detect(line)

            if heading is None:

                buffer.append(line)
                continue

            flush_buffer()

            if heading.inline_text:

                buffer.append(line)

            else:

                units.append(line.strip())

        flush_buffer()

        return units
