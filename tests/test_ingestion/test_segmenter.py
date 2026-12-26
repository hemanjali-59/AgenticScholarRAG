
from backend.ingestion.schemas import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)
from backend.ingestion.segmenter import DocumentSegmenter


def make_document(*page_texts):

    metadata = DocumentMetadata(
        document_id="a" * 64,
        filename="research.pdf",
        file_size_bytes=1024,
        total_pages=len(page_texts),
    )

    pages = [
        PageContent(
            page_number=index + 1,
            text=text,
            width=612,
            height=792,
        )
        for index, text in enumerate(page_texts)
    ]

    return ParsedDocument(
        metadata=metadata,
        pages=pages,
    )


def test_single_section():

    document = make_document(
        "I. INTRODUCTION\nResearch content."
    )

    segments = DocumentSegmenter().segment(document)

    assert len(segments) == 1
    assert segments[0].section_title == "INTRODUCTION"


def test_multiple_sections():

    document = make_document(
        "I. INTRODUCTION\nIntroduction content.\n"
        "II. METHODOLOGY\nMethod content."
    )

    segments = DocumentSegmenter().segment(document)

    assert len(segments) == 2

    assert segments[0].section_title == "INTRODUCTION"
    assert segments[1].section_title == "METHODOLOGY"


def test_subsection_hierarchy():

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\nDataset details."
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[-1].section_path == [
        "METHODOLOGY",
        "Data Collection",
    ]


def test_sibling_subsection():

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\nData details.\n"
        "B. Model Training\nTraining details."
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[-1].section_path == [
        "METHODOLOGY",
        "Model Training",
    ]


def test_primary_section_resets_hierarchy():

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\nDataset details.\n"
        "III. RESULTS\nResults content."
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[-1].section_path == [
        "RESULTS"
    ]


def test_three_level_hierarchy():

    document = make_document(
        "2 Methodology\n"
        "2.1 Data Collection\n"
        "2.1.1 Feature Selection\n"
        "Feature details."
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[-1].section_path == [
        "Methodology",
        "Data Collection",
        "Feature Selection",
    ]


def test_section_continues_across_pages():

    document = make_document(
        "II. METHODOLOGY\nFirst page content.",
        "Continued methodology content.",
    )

    segments = DocumentSegmenter().segment(document)

    assert len(segments) == 2

    assert segments[0].section_path == [
        "METHODOLOGY"
    ]

    assert segments[1].section_path == [
        "METHODOLOGY"
    ]

    assert segments[1].page_number == 2


def test_subsection_continues_across_pages():

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\nFirst page.",
        "Continued dataset details.",
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[-1].section_path == [
        "METHODOLOGY",
        "Data Collection",
    ]


def test_page_numbers_preserved():

    document = make_document(
        "First page content.",
        "Second page content.",
        "Third page content.",
    )

    segments = DocumentSegmenter().segment(document)

    assert [
        segment.page_number
        for segment in segments
    ] == [1, 2, 3]


def test_segment_indices():

    document = make_document(
        "I. INTRODUCTION\nFirst section.\n"
        "II. METHODOLOGY\nSecond section.",
        "Continued methodology.",
    )

    segments = DocumentSegmenter().segment(document)

    assert [
        segment.segment_index
        for segment in segments
    ] == [0, 1, 2]


def test_inline_abstract_preserved():

    text = "Abstract—This paper presents a model."

    document = make_document(text)

    segments = DocumentSegmenter().segment(document)

    assert segments[0].text == text
    assert segments[0].section_title == "Abstract"


def test_heading_preserved():

    document = make_document(
        "I. INTRODUCTION\nResearch content."
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[0].text.startswith(
        "I. INTRODUCTION"
    )


def test_content_before_first_heading():

    document = make_document(
        "Research Paper Title\n"
        "Author Name\n"
        "I. INTRODUCTION\nResearch content."
    )

    segments = DocumentSegmenter().segment(document)

    assert len(segments) == 2

    assert segments[0].section_path == []
    assert segments[0].section_title is None

    assert "Research Paper Title" in segments[0].text


def test_document_without_headings():

    document = make_document(
        "Ordinary research content."
    )

    segments = DocumentSegmenter().segment(document)

    assert len(segments) == 1
    assert segments[0].section_path == []


def test_empty_pages_skipped():

    document = make_document(
        "First page content.",
        "",
        "Third page content.",
    )

    segments = DocumentSegmenter().segment(document)

    assert [
        segment.page_number
        for segment in segments
    ] == [1, 3]


def test_empty_document_text():

    document = make_document("", "   ")

    segments = DocumentSegmenter().segment(document)

    assert segments == []


def test_empty_page_preserves_context():

    document = make_document(
        "II. METHODOLOGY\nFirst page content.",
        "",
        "Continued methodology content.",
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[-1].section_path == [
        "METHODOLOGY"
    ]

    assert segments[-1].page_number == 3


def test_document_metadata_preserved():

    document = make_document(
        "Research content."
    )

    segment = DocumentSegmenter().segment(document)[0]

    assert segment.document_id == "a" * 64
    assert segment.filename == "research.pdf"


def test_section_label():

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\nDataset details."
    )

    segment = DocumentSegmenter().segment(document)[-1]

    assert segment.section_label == (
        "METHODOLOGY > Data Collection"
    )


def test_paragraph_breaks_preserved():

    text = "First paragraph.\n\nSecond paragraph."

    document = make_document(text)

    segments = DocumentSegmenter().segment(document)

    assert segments[0].text == text


def test_no_content_loss():

    document = make_document(
        "Research title\n"
        "Abstract—Abstract content.\n"
        "I. INTRODUCTION\nIntroduction content.",
        "Continued introduction.\n"
        "II. METHODOLOGY\nMethod content.",
    )

    segments = DocumentSegmenter().segment(document)

    original_words = [
        word
        for page in document.pages
        for word in page.text.split()
    ]

    segmented_words = [
        word
        for segment in segments
        for word in segment.text.split()
    ]

    assert original_words == segmented_words


def test_original_document_unchanged():

    document = make_document(
        "I. INTRODUCTION\nResearch content."
    )

    original = document.model_dump()

    DocumentSegmenter().segment(document)

    assert document.model_dump() == original


def test_hierarchy_independent_between_segments():

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\nDataset details.\n"
        "B. Model Training\nTraining details."
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[1].section_path == [
        "METHODOLOGY",
        "Data Collection",
    ]

    assert segments[2].section_path == [
        "METHODOLOGY",
        "Model Training",
    ]


def test_consecutive_headings_preserved():

    document = make_document(
        "II. METHODOLOGY\n"
        "A. Data Collection\n"
        "Dataset details."
    )

    segments = DocumentSegmenter().segment(document)

    assert segments[0].text == "II. METHODOLOGY"

    assert segments[1].text == (
        "A. Data Collection\nDataset details."
    )
