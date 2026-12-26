
import pytest

from backend.ingestion.section_detector import (
    SectionDetector,
    DetectedHeading,
)


@pytest.fixture
def detector():
    return SectionDetector()


@pytest.mark.parametrize(
    "line, title, level",
    [
        ("Abstract", "Abstract", 1),
        ("INTRODUCTION", "INTRODUCTION", 1),
        ("I. INTRODUCTION", "INTRODUCTION", 1),
        ("II. METHODOLOGY", "METHODOLOGY", 1),
        ("III. RESULTS", "RESULTS", 1),
        (
            "A. Background and Motivation",
            "Background and Motivation",
            2,
        ),
        (
            "B. Data Collection",
            "Data Collection",
            2,
        ),
        ("2 Methodology", "Methodology", 1),
        ("2. Methodology", "Methodology", 1),
        ("2.1 Data Collection", "Data Collection", 2),
        (
            "3.2.1 Feature Selection",
            "Feature Selection",
            3,
        ),
        ("REFERENCES", "REFERENCES", 1),
        ("Conclusion", "Conclusion", 1),
        ("Future Work", "Future Work", 1),
        ("Acknowledgments", "Acknowledgments", 1),
    ],
)
def test_heading_detection(
    detector,
    line,
    title,
    level,
):

    result = detector.detect(line)

    assert result is not None
    assert result.title == title
    assert result.level == level


@pytest.mark.parametrize(
    "line, title, content",
    [
        (
            "Abstract—This paper presents a model.",
            "Abstract",
            "This paper presents a model.",
        ),
        (
            "Keywords: AI, ML, RAG",
            "Keywords",
            "AI, ML, RAG",
        ),
        (
            "Index Terms—Deep learning, NLP",
            "Index Terms",
            "Deep learning, NLP",
        ),
        (
            "Abstract – A research study",
            "Abstract",
            "A research study",
        ),
    ],
)
def test_inline_heading_detection(
    detector,
    line,
    title,
    content,
):

    result = detector.detect(line)

    assert result is not None
    assert result.title == title
    assert result.inline_text == content
    assert result.level == 1


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "The model achieved 95% accuracy.",
        "Artificial intelligence is evolving.",
        "2026",
        "Table 1. Experimental Results",
        "Figure 2. Model Architecture",
        "[1] Previous research",
        "2. The model achieved good results.",
        "0.95",
        "x² + y² = z²",
        "I. This is an ordinary sentence.",
    ],
)
def test_non_heading_text(detector, line):

    assert detector.detect(line) is None


def test_heading_whitespace(detector):

    result = detector.detect(
        "   II. METHODOLOGY   "
    )

    assert result is not None
    assert result.title == "METHODOLOGY"


def test_heading_case_insensitivity(detector):

    result = detector.detect("introduction")

    assert result is not None
    assert result.level == 1


def test_heading_return_type(detector):

    result = detector.detect("Abstract")

    assert isinstance(result, DetectedHeading)


def test_long_heading_rejected(detector):

    line = "II. " + "RESEARCH " * 30

    assert detector.detect(line) is None


def test_standalone_heading_has_no_inline_text(
    detector,
):

    result = detector.detect("I. INTRODUCTION")

    assert result is not None
    assert result.inline_text == ""
