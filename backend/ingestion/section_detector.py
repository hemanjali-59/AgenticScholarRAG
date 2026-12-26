
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DetectedHeading:
    """A detected academic section heading."""

    title: str
    level: int
    inline_text: str = ""


class SectionDetector:
    """Detect common academic document headings."""

    KNOWN_SECTIONS = {
        "abstract",
        "index terms",
        "keywords",
        "introduction",
        "background",
        "motivation",
        "background and motivation",
        "related work",
        "literature review",
        "materials and methods",
        "methods",
        "methodology",
        "proposed methodology",
        "proposed method",
        "proposed approach",
        "system architecture",
        "experimental setup",
        "experiments",
        "experimental results",
        "results",
        "discussion",
        "results and discussion",
        "evaluation",
        "performance evaluation",
        "limitations",
        "future work",
        "conclusion",
        "conclusions",
        "conclusion and future work",
        "acknowledgment",
        "acknowledgments",
        "acknowledgement",
        "acknowledgements",
        "references",
        "bibliography",
        "appendix",
    }

    INLINE_HEADING_PATTERN = re.compile(
        r"^(Abstract|Index Terms|Keywords)"
        r"\s*[:—–]\s*(.*)$",
        re.IGNORECASE,
    )

    ROMAN_HEADING_PATTERN = re.compile(
        r"^([IVXLCDM]+)\.\s+(.+)$"
    )

    NUMBERED_HEADING_PATTERN = re.compile(
        r"^(\d+(?:\.\d+)*\.?)\s+(.+)$"
    )

    LETTER_HEADING_PATTERN = re.compile(
        r"^([A-Z])\.\s+(.+)$"
    )

    @staticmethod
    def _valid_title(title: str) -> bool:
        """Reject likely sentences and non-heading text."""

        if not title:
            return False

        if len(title) > 120:
            return False

        if len(title.split()) > 15:
            return False

        if title.endswith((".", "?", "!", ";")):
            return False

        if not title[0].isalpha():
            return False

        return True

    def detect(
        self,
        line: str,
    ) -> DetectedHeading | None:

        line = line.strip()

        if not line:
            return None

        # Inline headings such as:
        # Abstract—This paper presents...
        inline_match = (
            self.INLINE_HEADING_PATTERN.match(line)
        )

        if inline_match:
            return DetectedHeading(
                title=inline_match.group(1),
                level=1,
                inline_text=inline_match.group(2),
            )

        # Standalone known headings.
        if line.casefold() in self.KNOWN_SECTIONS:
            return DetectedHeading(
                title=line,
                level=1,
            )

        # IEEE-style Roman numeral headings.
        roman_match = (
            self.ROMAN_HEADING_PATTERN.match(line)
        )

        if roman_match:

            title = roman_match.group(2).strip()

            if (
                self._valid_title(title)
                and (
                    title.isupper()
                    or title.casefold()
                    in self.KNOWN_SECTIONS
                )
            ):
                return DetectedHeading(
                    title=title,
                    level=1,
                )

        # Numeric headings such as:
        # 2 Methodology
        # 2.1 Data Collection
        numbered_match = (
            self.NUMBERED_HEADING_PATTERN.match(line)
        )

        if numbered_match:

            numbering = (
                numbered_match.group(1).rstrip(".")
            )

            title = numbered_match.group(2).strip()

            if self._valid_title(title) and (
                title.casefold() in self.KNOWN_SECTIONS
                or title.isupper()
                or title.istitle()
            ):
                return DetectedHeading(
                    title=title,
                    level=len(numbering.split(".")),
                )

        # IEEE-style subsection headings.
        letter_match = (
            self.LETTER_HEADING_PATTERN.match(line)
        )

        if letter_match:

            title = letter_match.group(2).strip()

            if self._valid_title(title) and (
                title[0].isupper()
            ):
                return DetectedHeading(
                    title=title,
                    level=2,
                )

        return None
