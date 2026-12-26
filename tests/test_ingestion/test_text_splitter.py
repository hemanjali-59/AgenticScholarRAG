
import pytest

from backend.ingestion.text_splitter import (
    AcademicTextSplitter,
)


@pytest.fixture
def splitter():
    return AcademicTextSplitter()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", []),

        ("   ", []),

        (
            "First sentence. Second sentence.",
            ["First sentence.", "Second sentence."],
        ),

        (
            "What is AI? It is artificial intelligence.",
            [
                "What is AI?",
                "It is artificial intelligence.",
            ],
        ),

        (
            "Excellent results! The model works.",
            [
                "Excellent results!",
                "The model works.",
            ],
        ),

        (
            "Incomplete sentence without punctuation",
            [
                "Incomplete sentence without punctuation",
            ],
        ),

        (
            "First sentence. Incomplete ending",
            [
                "First sentence.",
                "Incomplete ending",
            ],
        ),

        (
            "Fig. 2 shows the architecture.",
            ["Fig. 2 shows the architecture."],
        ),

        (
            "Eq. 3 defines the loss function.",
            ["Eq. 3 defines the loss function."],
        ),

        (
            "Kumar et al. proposed a model.",
            ["Kumar et al. proposed a model."],
        ),

        (
            "Dr. Smith developed the method.",
            ["Dr. Smith developed the method."],
        ),

        (
            "A. Kumar proposed the algorithm.",
            ["A. Kumar proposed the algorithm."],
        ),

        (
            "The U.S. dataset was used.",
            ["The U.S. dataset was used."],
        ),

        (
            "Several models, e.g. BERT, were tested.",
            [
                "Several models, e.g. BERT, were tested.",
            ],
        ),

        (
            "The method, i.e. the baseline, was tested.",
            [
                "The method, i.e. the baseline, was tested.",
            ],
        ),

        (
            "Accuracy was 98.75%. Recall was 0.92.",
            [
                "Accuracy was 98.75%.",
                "Recall was 0.92.",
            ],
        ),

        (
            "Python 3.11.9 was used. Training began.",
            [
                "Python 3.11.9 was used.",
                "Training began.",
            ],
        ),

        (
            "See Ref. 12 for details.",
            ["See Ref. 12 for details."],
        ),

        (
            "Previous studies [1, 2] support this. Results follow.",
            [
                "Previous studies [1, 2] support this.",
                "Results follow.",
            ],
        ),

        (
            "The model achieved 95% accuracy.",
            ["The model achieved 95% accuracy."],
        ),

        (
            'He said "The model works." Results followed.',
            [
                'He said "The model works."',
                "Results followed.",
            ],
        ),

        (
            "The method was effective (see Fig. 2). Results follow.",
            [
                "The method was effective (see Fig. 2).",
                "Results follow.",
            ],
        ),

        (
            "Machine learning\nimproves prediction.",
            [
                "Machine learning improves prediction.",
            ],
        ),

        (
            "The result was α = 0.05. Training ended.",
            [
                "The result was α = 0.05.",
                "Training ended.",
            ],
        ),
    ],
)
def test_sentence_splitting(
    splitter,
    text,
    expected,
):

    assert splitter.split_sentences(
        text
    ) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "",
            [],
        ),

        (
            "   ",
            [],
        ),

        (
            "First paragraph.",
            ["First paragraph."],
        ),

        (
            "First paragraph.\n\nSecond paragraph.",
            [
                "First paragraph.",
                "Second paragraph.",
            ],
        ),

        (
            "First line\nsecond line.",
            ["First line second line."],
        ),

        (
            "First paragraph.\n\n\nSecond paragraph.",
            [
                "First paragraph.",
                "Second paragraph.",
            ],
        ),

        (
            "First paragraph.\r\n\r\nSecond paragraph.",
            [
                "First paragraph.",
                "Second paragraph.",
            ],
        ),

        (
            "First paragraph.\n   \nSecond paragraph.",
            [
                "First paragraph.",
                "Second paragraph.",
            ],
        ),

        (
            "\n\nFirst paragraph.\n\n",
            ["First paragraph."],
        ),

        (
            "Machine   learning\timproves prediction.",
            [
                "Machine learning improves prediction.",
            ],
        ),
    ],
)
def test_paragraph_splitting(
    splitter,
    text,
    expected,
):

    assert splitter.split_paragraphs(
        text
    ) == expected


def test_combined_splitting(splitter):

    text = (
        "First sentence. Second sentence.\n\n"
        "Third sentence. Fourth sentence."
    )

    assert splitter.split(text) == [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
        "Fourth sentence.",
    ]


def test_no_content_loss(splitter):

    text = (
        "Fig. 2 shows the model.\n"
        "Accuracy was 98.75%.\n\n"
        "Kumar et al. reported similar results."
    )

    units = splitter.split(text)

    original_words = text.split()

    reconstructed_words = [
        word
        for unit in units
        for word in unit.split()
    ]

    assert original_words == reconstructed_words


def test_punctuation_preserved(splitter):

    text = "Accuracy: 95.5%. Recall: 0.91."

    units = splitter.split(text)

    assert " ".join(units) == text


def test_original_text_unchanged(splitter):

    text = "First line.\nSecond line."

    original = text

    splitter.split(text)

    assert text == original


def test_deterministic_output(splitter):

    text = (
        "Fig. 2 shows the architecture. "
        "The model achieved 98.75% accuracy."
    )

    assert splitter.split(text) == splitter.split(text)


def test_no_empty_units(splitter):

    text = "\n\nFirst sentence.\n\nSecond sentence.\n\n"

    units = splitter.split(text)

    assert all(unit.strip() for unit in units)


def test_roman_heading_preserved(splitter):

    text = (
        "II. LITERATURE SURVEY\n"
        "Machine learning improves prediction."
    )

    assert splitter.split(text) == [
        "II. LITERATURE SURVEY",
        "Machine learning improves prediction.",
    ]


def test_numbered_heading_preserved(splitter):

    text = (
        "2.1 Data Collection\n"
        "The dataset contains clinical records."
    )

    assert splitter.split(text) == [
        "2.1 Data Collection",
        "The dataset contains clinical records.",
    ]


def test_letter_heading_preserved(splitter):

    text = (
        "A. Model Training\n"
        "The model was trained."
    )

    assert splitter.split(text) == [
        "A. Model Training",
        "The model was trained.",
    ]


def test_inline_abstract_preserved(splitter):

    text = (
        "Abstract—This paper presents a model. "
        "The results are promising."
    )

    assert splitter.split(text) == [
        "Abstract—This paper presents a model.",
        "The results are promising.",
    ]


def test_multiple_headings_preserved(splitter):

    text = (
        "I. INTRODUCTION\n"
        "Introduction content.\n"
        "II. METHODOLOGY\n"
        "Methodology content."
    )

    assert splitter.split(text) == [
        "I. INTRODUCTION",
        "Introduction content.",
        "II. METHODOLOGY",
        "Methodology content.",
    ]


def test_heading_only_text(splitter):

    assert splitter.split(
        "II. LITERATURE SURVEY"
    ) == [
        "II. LITERATURE SURVEY"
    ]


def test_heading_content_preservation(splitter):

    text = (
        "II. METHODOLOGY\n"
        "A. Data Collection\n"
        "Clinical records were collected.\n\n"
        "The dataset was validated."
    )

    units = splitter.split(text)

    assert text.split() == [
        word
        for unit in units
        for word in unit.split()
    ]


def test_consecutive_headings(splitter):

    text = (
        "II. METHODOLOGY\n"
        "A. Data Collection\n"
        "Dataset details."
    )

    assert splitter.split(text) == [
        "II. METHODOLOGY",
        "A. Data Collection",
        "Dataset details.",
    ]


def test_numbered_references(splitter):

    text = (
        "[1] Author A. First paper, 2022.\n"
        "[2] Author B. Second paper, 2023."
    )

    assert splitter.split(
        text,
        section_title="REFERENCES",
    ) == [
        "[1] Author A. First paper, 2022.",
        "[2] Author B. Second paper, 2023.",
    ]


def test_reference_heading_preserved(splitter):

    text = (
        "REFERENCES\n"
        "[1] Author A. Research paper."
    )

    assert splitter.split(
        text,
        section_title="REFERENCES",
    ) == [
        "REFERENCES",
        "[1] Author A. Research paper.",
    ]


def test_multiline_reference(splitter):

    text = (
        "[1] Author A. Research on\n"
        "machine learning, 2022.\n"
        "[2] Author B. Deep learning, 2023."
    )

    assert splitter.split(
        text,
        section_title="References",
    ) == [
        "[1] Author A. Research on machine learning, 2022.",
        "[2] Author B. Deep learning, 2023.",
    ]


def test_reference_continuation(splitter):

    text = (
        "Journal of AI, 2022.\n"
        "[7] Author B. Research paper."
    )

    assert splitter.split(
        text,
        section_title="References",
    ) == [
        "Journal of AI, 2022.",
        "[7] Author B. Research paper.",
    ]


def test_bibliography_section(splitter):

    text = (
        "[1] First reference.\n"
        "[2] Second reference."
    )

    assert len(
        splitter.split(
            text,
            section_title="Bibliography",
        )
    ) == 2


def test_reference_number_preserved(splitter):

    text = "[21] Author A. Research paper."

    assert splitter.split(
        text,
        section_title="References",
    ) == [text]


def test_inline_citations_preserved(splitter):

    text = (
        "Previous studies [1] support this. "
        "Further research is required [2]."
    )

    assert splitter.split(
        text,
        section_title="Literature Survey",
    ) == [
        "Previous studies [1] support this.",
        "Further research is required [2].",
    ]


def test_reference_content_preservation(splitter):

    text = (
        "REFERENCES\n"
        "[1] Author A. First paper.\n"
        "[2] Author B. Second paper."
    )

    units = splitter.split(
        text,
        section_title="References",
    )

    assert text.split() == [
        word
        for unit in units
        for word in unit.split()
    ]


def test_empty_reference_section(splitter):

    assert splitter.split(
        "",
        section_title="References",
    ) == []


def test_unnumbered_reference_fallback(splitter):

    text = "Author A. Research paper."

    assert splitter.split(
        text,
        section_title="References",
    ) == splitter.split(text)


def test_reference_indentation(splitter):

    text = (
        "  [1] First reference.\n"
        "  [2] Second reference."
    )

    assert splitter.split(
        text,
        section_title="References",
    ) == [
        "[1] First reference.",
        "[2] Second reference.",
    ]


def test_reference_internal_citation(splitter):

    text = (
        "[1] A paper discussing method [5].\n"
        "[2] Another research paper."
    )

    assert splitter.split(
        text,
        section_title="References",
    ) == [
        "[1] A paper discussing method [5].",
        "[2] Another research paper.",
    ]
