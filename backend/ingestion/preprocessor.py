
import logging
import re
import unicodedata

from collections import Counter
from math import ceil

from backend.ingestion.schemas import (
    ParsedDocument,
)

from backend.core.config import settings
from backend.ingestion.exceptions import PreprocessingError

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Normalize extracted academic document text."""

    KNOWN_WORD_SPLITS = {
        ("archi", "tecture"),
        ("archi", "tectures"),
        ("analyt", "ics"),
        ("trans", "former"),
        ("trans", "formers"),
        ("re", "search"),
        ("repre", "sentation"),
        ("repre", "sentations"),
    }

    LIGATURE_MAP = str.maketrans({
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    })

    INVISIBLE_CHARACTERS = str.maketrans({
        "\u200b": "",
        "\ufeff": "",
        "\u2060": "",
    })

    # Conservative suffixes used to identify
    # likely line-break hyphenation.
    COMMON_SUFFIXES = {
        "ing",
        "tion",
        "tions",
        "ation",
        "ations",
        "ment",
        "ments",
        "ness",
        "ity",
        "ities",
        "able",
        "ible",
        "ally",
        "ously",
        "ically",
    }

    PROTECTED_PREFIXES = {
        "self",
        "non",
        "multi",
        "semi",
        "pre",
        "post",
        "cross",
        "anti",
        "co",
        "re",
        "ex",
    }

    HYPHENATED_LINE_PATTERN = re.compile(
        r"(?P<left>[A-Za-z]+)-[ \t]*\n"
        r"[ \t]*(?P<right>[A-Za-z]+)"
    )

    def __init__(
        self,
        normalize_unicode: bool | None=None,
        repair_hyphenation: bool | None=None,
        normalize_whitespace: bool | None=None,
    ) -> None:

        self.enable_unicode = (
            settings.normalize_unicode
            if normalize_unicode is None
            else normalize_unicode
        )

        self.enable_hyphenation = (
            settings.repair_hyphenation
            if repair_hyphenation is None
            else repair_hyphenation
        )

        self.enable_whitespace = (
            settings.normalize_whitespace
            if normalize_whitespace is None
            else normalize_whitespace
        )

    def preprocess(self, text: str) -> str:
        """Apply configured text normalization stages."""

        if not isinstance(text, str):
            raise PreprocessingError(
                "Input text must be a string"
            )

        if not text:
            return ""

        try:

            result = text.replace(
                "\r\n", "\n"
            ).replace(
                "\r", "\n"
            )

            if self.enable_unicode:
                result = self.normalize_unicode(result)

            if self.enable_hyphenation:
                result = self.repair_hyphenation(result)

            if self.enable_whitespace:
                result = self.normalize_whitespace(result)

            logger.debug(
                "Preprocessed text: %d -> %d characters",
                len(text),
                len(result),
            )

            return result

        except Exception as exc:
            raise PreprocessingError(
                "Text preprocessing failed"
            ) from exc

    @classmethod
    def normalize_unicode(cls, text: str) -> str:
        """Normalize Unicode while preserving scientific symbols."""

        text = unicodedata.normalize("NFC", text)

        text = text.translate(cls.LIGATURE_MAP)

        text = text.translate(
            cls.INVISIBLE_CHARACTERS
        )

        text = text.replace("\u00a0", " ")
        text = text.replace("\u202f", " ")

        # Repair explicit soft-hyphen line breaks.
        text = re.sub(
            r"\u00ad[ \t]*\n[ \t]*",
            "",
            text,
        )

        # Remove remaining discretionary soft hyphens.
        text = text.replace("\u00ad", "")

        return text

    @classmethod
    def repair_hyphenation(cls, text: str) -> str:
        """Repair likely word splits across adjacent lines."""

        def replace(match: re.Match) -> str:

            left = match.group("left")
            right = match.group("right")

            if (
                left.lower(),
                right.lower(),
            ) in cls.KNOWN_WORD_SPLITS:

                return f"{left}{right}"

            # Preserve acronyms and capitalized
            # technical terms.
            if left.isupper() or right[0].isupper():
                return f"{left}-{right}"

            # Preserve common compound prefixes.
            if left.lower() in cls.PROTECTED_PREFIXES:
                return f"{left}-{right}"

            # Remove the hyphen only for likely
            # morphological word continuations.
            if (
                len(left) >= 3
                and right.lower() in cls.COMMON_SUFFIXES
            ):
                return f"{left}{right}"

            # Preserve ambiguous hyphens by default.
            return f"{left}-{right}"

        return cls.HYPHENATED_LINE_PATTERN.sub(
            replace,
            text,
        )

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Normalize whitespace without flattening all lines."""

        lines = text.split("\n")

        normalized_lines = []

        for line in lines:

            line = re.sub(
                r"[ \t]+",
                " ",
                line,
            ).strip()

            normalized_lines.append(line)

        result = "\n".join(normalized_lines)

        # Preserve paragraph boundaries but remove
        # excessive consecutive blank lines.
        result = re.sub(
            r"\n{3,}",
            "\n\n",
            result,
        )

        return result.strip()


class DocumentPreprocessor:
    """Clean documents while preserving page references."""

    MINIMUM_MATCHING_PAGES = 3

    def __init__(
        self,
        text_preprocessor: TextPreprocessor | None=None,
        remove_repeated_headers_footers: bool | None=None,
        boundary_lines: int | None=None,
        repetition_threshold: float | None=None,
    ) -> None:

        self.text_preprocessor = (
            text_preprocessor
            if text_preprocessor is not None
            else TextPreprocessor()
        )

        self.remove_repeated = (
            settings.remove_repeated_headers_footers
            if remove_repeated_headers_footers is None
            else remove_repeated_headers_footers
        )

        self.boundary_lines = (
            settings.header_footer_lines
            if boundary_lines is None
            else boundary_lines
        )

        self.repetition_threshold = (
            settings.header_footer_threshold
            if repetition_threshold is None
            else repetition_threshold
        )

        if self.boundary_lines <= 0:
            raise ValueError(
                "Boundary lines must be positive"
            )

        if not 0 < self.repetition_threshold <= 1:
            raise ValueError(
                "Repetition threshold must be between 0 and 1"
            )

    @staticmethod
    def _normalize_candidate(line: str) -> str:
        """Normalize text for repeated-line comparison."""

        return re.sub(
            r"\s+",
            " ",
            line,
        ).strip().casefold()

    def _boundary_indices(
        self,
        text: str,
    ) -> tuple[list[int], list[int]]:

        lines = text.splitlines()

        indices = [
            index
            for index, line in enumerate(lines)
            if line.strip()
        ]

        # Avoid overlapping boundaries on short pages.
        if len(indices) <= 2 * self.boundary_lines:
            return [], []

        return (
            indices[:self.boundary_lines],
            indices[-self.boundary_lines:],
        )

    def detect_repeated_boundaries(
        self,
        document: ParsedDocument,
    ) -> tuple[set[str], set[str]]:
        """Identify recurring headers and footers."""

        non_empty_pages = [
            page
            for page in document.pages
            if not page.is_empty
        ]

        page_count = len(non_empty_pages)

        if page_count < self.MINIMUM_MATCHING_PAGES:
            return set(), set()

        minimum_occurrences = max(
            self.MINIMUM_MATCHING_PAGES,
            ceil(
                page_count * self.repetition_threshold
            ),
        )

        header_counts = Counter()
        footer_counts = Counter()

        for page in non_empty_pages:

            lines = page.text.splitlines()

            header_indices, footer_indices = (
                self._boundary_indices(page.text)
            )

            headers = {
                self._normalize_candidate(lines[index])
                for index in header_indices
            }

            footers = {
                self._normalize_candidate(lines[index])
                for index in footer_indices
            }

            header_counts.update(headers)
            footer_counts.update(footers)

        repeated_headers = {
            line
            for line, count in header_counts.items()
            if count >= minimum_occurrences
            and line
        }

        repeated_footers = {
            line
            for line, count in footer_counts.items()
            if count >= minimum_occurrences
            and line
        }

        return repeated_headers, repeated_footers

    def _remove_boundaries(
        self,
        text: str,
        headers: set[str],
        footers: set[str],
    ) -> str:

        lines = text.splitlines()

        header_indices, footer_indices = (
            self._boundary_indices(text)
        )

        remove_indices = {
            index
            for index in header_indices
            if self._normalize_candidate(
                lines[index]
            ) in headers
        }

        remove_indices.update({
            index
            for index in footer_indices
            if self._normalize_candidate(
                lines[index]
            ) in footers
        })

        if not remove_indices:
            return text

        cleaned = "\n".join(
            line
            for index, line in enumerate(lines)
            if index not in remove_indices
        )

        # Never remove all content from a non-empty page.
        if text.strip() and not cleaned.strip():
            return text

        return cleaned

    def preprocess(
        self,
        document: ParsedDocument,
    ) -> ParsedDocument:
        """Return a cleaned document without mutating input."""

        headers = set()
        footers = set()

        if self.remove_repeated:
            headers, footers = (
                self.detect_repeated_boundaries(document)
            )

        cleaned_pages = []

        for page in document.pages:

            text = page.text

            if self.remove_repeated:
                text = self._remove_boundaries(
                    text,
                    headers,
                    footers,
                )

            cleaned_text = (
                self.text_preprocessor.preprocess(text)
            )

            cleaned_page = page.model_copy(
                update={"text": cleaned_text}
            )

            cleaned_pages.append(cleaned_page)

        result = document.model_copy(
            update={"pages": cleaned_pages},
            deep=True,
        )

        logger.info(
            "Preprocessed document: %s | "
            "Characters: %d -> %d | "
            "Header candidates: %d | "
            "Footer candidates: %d",
            document.metadata.filename,
            document.total_characters,
            result.total_characters,
            len(headers),
            len(footers),
        )

        return result
