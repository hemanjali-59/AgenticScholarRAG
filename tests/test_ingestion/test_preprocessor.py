
import pytest

from backend.ingestion.preprocessor import (
    TextPreprocessor,
)

from backend.ingestion.exceptions import (
    PreprocessingError,
)

from backend.ingestion.preprocessor import (
    DocumentPreprocessor,
)

from backend.ingestion.schemas import (
    DocumentMetadata,
    PageContent,
    ParsedDocument,
)


@pytest.fixture
def preprocessor():

    return TextPreprocessor(
        normalize_unicode=True,
        repair_hyphenation=True,
        normalize_whitespace=True,
    )


def test_empty_text(preprocessor):

    assert preprocessor.preprocess("") == ""


def test_whitespace_only(preprocessor):

    assert preprocessor.preprocess(
        "   \n\t  "
    ) == ""


def test_invalid_input(preprocessor):

    with pytest.raises(PreprocessingError):

        preprocessor.preprocess(None)


def test_unicode_ligatures(preprocessor):

    text = "ﬁnding ﬂow eﬃcient"

    assert preprocessor.preprocess(text) == (
        "finding flow efficient"
    )


def test_unicode_composition(preprocessor):

    text = "Cafe\u0301"

    assert preprocessor.preprocess(text) == "Café"


def test_invisible_characters(preprocessor):

    text = "Scholar\u200bRAG\ufeff"

    assert preprocessor.preprocess(text) == (
        "ScholarRAG"
    )


def test_non_breaking_spaces(preprocessor):

    text = "Machine\u00a0Learning"

    assert preprocessor.preprocess(text) == (
        "Machine Learning"
    )


def test_scientific_symbols_preserved(preprocessor):

    text = "α + β ≥ 95%, x², H₂O"

    assert preprocessor.preprocess(text) == text


def test_soft_hyphen(preprocessor):

    text = "repre\u00adsentation"

    assert preprocessor.preprocess(text) == (
        "representation"
    )


def test_soft_hyphen_line_break(preprocessor):

    text = "repre\u00ad\nsentation"

    assert preprocessor.preprocess(text) == (
        "representation"
    )


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("receiv-\ning", "receiving"),
        ("classifica-\ntion", "classification"),
        ("representa-\ntion", "representation"),
        ("develop-\nment", "development"),
        ("predictabil-\nity", "predictability"),
    ],
)
def test_broken_word_repair(
    preprocessor,
    raw,
    expected,
):

    assert preprocessor.preprocess(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("gradient-\nboosted", "gradient-boosted"),
        ("minority-\nclass", "minority-class"),
        ("latent-\nspace", "latent-space"),
        ("FT-\nTransformer", "FT-Transformer"),
        ("non-\nlinear", "non-linear"),
        ("self-\nattention", "self-attention"),
        ("cross-\nvalidation", "cross-validation"),
    ],
)
def test_compound_words_preserved(
    preprocessor,
    raw,
    expected,
):

    assert preprocessor.preprocess(raw) == expected


def test_existing_hyphens_preserved(preprocessor):

    text = (
        "FT-Transformer uses gradient-boosted "
        "trees and minority-class augmentation."
    )

    assert preprocessor.preprocess(text) == text


def test_multiple_spaces(preprocessor):

    text = "Machine    learning\tmodels"

    assert preprocessor.preprocess(text) == (
        "Machine learning models"
    )


def test_excess_blank_lines(preprocessor):

    text = "First paragraph\n\n\n\nSecond paragraph"

    assert preprocessor.preprocess(text) == (
        "First paragraph\n\nSecond paragraph"
    )


def test_paragraph_boundaries(preprocessor):

    text = "First paragraph.\n\nSecond paragraph."

    assert preprocessor.preprocess(text) == text


def test_section_headings_preserved(preprocessor):

    text = (
        "I. INTRODUCTION\n"
        "Artificial intelligence is evolving.\n"
        "II. METHODOLOGY"
    )

    assert preprocessor.preprocess(text) == text


def test_citations_preserved(preprocessor):

    text = "Previous research [9], [10] supports this."

    assert preprocessor.preprocess(text) == text


def test_windows_line_endings(preprocessor):

    text = "First line\r\nSecond line\rThird line"

    assert preprocessor.preprocess(text) == (
        "First line\nSecond line\nThird line"
    )


def test_unicode_normalization_disabled():

    processor = TextPreprocessor(
        normalize_unicode=False,
    )

    assert processor.preprocess("ﬁnding") == "ﬁnding"


def test_hyphenation_disabled():

    processor = TextPreprocessor(
        repair_hyphenation=False,
    )

    assert processor.preprocess(
        "receiv-\ning"
    ) == "receiv-\ning"


def test_whitespace_normalization_disabled():

    processor = TextPreprocessor(
        normalize_whitespace=False,
    )

    assert processor.preprocess(
        "Machine    learning"
    ) == "Machine    learning"


def test_all_stages_disabled():

    processor = TextPreprocessor(
        normalize_unicode=False,
        repair_hyphenation=False,
        normalize_whitespace=False,
    )

    text = "ﬁnding   receiv-\ning"

    assert processor.preprocess(text) == text


def test_idempotency(preprocessor):

    text = (
        "ﬁnding   receiv-\ning\n\n\n"
        "FT-Transformer ≥ 95%"
    )

    first_result = preprocessor.preprocess(text)

    second_result = preprocessor.preprocess(
        first_result
    )

    assert first_result == second_result


def test_known_word_split(preprocessor):

    assert preprocessor.preprocess(
        "archi-\ntectures"
    ) == "architectures"


def make_document(texts):

    return ParsedDocument(
        metadata=DocumentMetadata(
            document_id="a" * 64,
            filename="research.pdf",
            file_size_bytes=1024,
            total_pages=len(texts),
        ),
        pages=[
            PageContent(
                page_number=index,
                text=text,
                width=612,
                height=792,
            )
            for index, text in enumerate(
                texts,
                start=1,
            )
        ],
    )


@pytest.fixture
def document_processor():

    return DocumentPreprocessor(
        remove_repeated_headers_footers=True,
        boundary_lines=1,
        repetition_threshold=0.6,
    )


@pytest.fixture
def repeated_document():

    return make_document([
        (
            "Journal of AI Research\n"
            f"Research section {index}\n"
            f"Unique scientific content {index}\n"
            "Conference proceedings"
        )
        for index in range(1, 6)
    ])


def test_detect_repeated_headers(
    document_processor,
    repeated_document,
):

    headers, _ = (
        document_processor.detect_repeated_boundaries(
            repeated_document
        )
    )

    assert "journal of ai research" in headers


def test_detect_repeated_footers(
    document_processor,
    repeated_document,
):

    _, footers = (
        document_processor.detect_repeated_boundaries(
            repeated_document
        )
    )

    assert "conference proceedings" in footers


def test_remove_repeated_boundaries(
    document_processor,
    repeated_document,
):

    result = document_processor.preprocess(
        repeated_document
    )

    for page in result.pages:

        assert "Journal of AI Research" not in page.text

        assert "Conference proceedings" not in page.text

        assert "Unique scientific content" in page.text


def test_document_metadata_preserved(
    document_processor,
    repeated_document,
):

    result = document_processor.preprocess(
        repeated_document
    )

    assert result.metadata == repeated_document.metadata


def test_page_numbers_preserved(
    document_processor,
    repeated_document,
):

    result = document_processor.preprocess(
        repeated_document
    )

    assert [
        page.page_number for page in result.pages
    ] == [1, 2, 3, 4, 5]


def test_original_document_unchanged(
    document_processor,
    repeated_document,
):

    original_texts = [
        page.text
        for page in repeated_document.pages
    ]

    document_processor.preprocess(
        repeated_document
    )

    assert [
        page.text
        for page in repeated_document.pages
    ] == original_texts


def test_body_content_preserved(document_processor):

    document = make_document([
        (
            "Repeated header\n"
            f"Section {index}\n"
            "Repeated header\n"
            "Repeated footer"
        )
        for index in range(3)
    ])

    result = document_processor.preprocess(document)

    for page in result.pages:

        assert page.text.count("Repeated header") == 1


def test_short_document_not_filtered(
    document_processor,
):

    document = make_document([
        "Header\nFirst page content\nFooter",
        "Header\nSecond page content\nFooter",
    ])

    headers, footers = (
        document_processor.detect_repeated_boundaries(
            document
        )
    )

    assert headers == set()
    assert footers == set()


def test_repetition_threshold(document_processor):

    document = make_document([
        (
            f"{'Repeated' if index < 2 else 'Unique ' + str(index)}\n"
            f"Body {index}\n"
            f"Footer {index}"
        )
        for index in range(5)
    ])

    headers, _ = (
        document_processor.detect_repeated_boundaries(
            document
        )
    )

    assert "repeated" not in headers


def test_empty_pages_preserved(document_processor):

    document = make_document([
        "First page content",
        "",
        "Third page content",
    ])

    result = document_processor.preprocess(document)

    assert len(result.pages) == 3

    assert result.pages[1].is_empty

    assert result.pages[2].page_number == 3


def test_boundary_removal_disabled(
    repeated_document,
):

    processor = DocumentPreprocessor(
        remove_repeated_headers_footers=False,
    )

    result = processor.preprocess(
        repeated_document
    )

    assert (
        "Journal of AI Research"
        in result.pages[0].text
    )


def test_document_statistics_updated(
    document_processor,
    repeated_document,
):

    result = document_processor.preprocess(
        repeated_document
    )

    assert (
        result.total_characters
        < repeated_document.total_characters
    )

    assert (
        result.total_words
        < repeated_document.total_words
    )


@pytest.mark.parametrize(
    "threshold",
    [0, -0.1, 1.1],
)
def test_invalid_repetition_threshold(threshold):

    with pytest.raises(ValueError):

        DocumentPreprocessor(
            repetition_threshold=threshold,
        )


def test_invalid_boundary_lines():

    with pytest.raises(ValueError):

        DocumentPreprocessor(
            boundary_lines=0,
        )


def test_short_page_boundaries(document_processor):

    document = make_document([
        "Repeated header\nRepeated footer"
        for _ in range(3)
    ])

    headers, footers = (
        document_processor.detect_repeated_boundaries(
            document
        )
    )

    assert headers == set()
    assert footers == set()


def test_case_insensitive_boundary_detection(
    document_processor,
):

    document = make_document([
        "JOURNAL HEADER\nBody one\nFooter one",
        "Journal Header\nBody two\nFooter two",
        "journal header\nBody three\nFooter three",
    ])

    headers, _ = (
        document_processor.detect_repeated_boundaries(
            document
        )
    )

    assert "journal header" in headers


@pytest.mark.parametrize(
    "original, expected",
    [
        ("analyt-\nics", "analytics"),
        ("trans-\nformer", "transformer"),
        ("trans-\nformers", "transformers"),
        ("re-\nsearch", "research"),
        ("repre-\nsentation", "representation"),
        ("repre-\nsentations", "representations"),
        ("FT-Transformer", "FT-Transformer"),
        ("tree-\nbased", "tree-based"),
        ("self-\nattention", "self-attention"),
        ("re-\ntraining", "re-training"),
        ("gradient-\nboosted", "gradient-boosted"),
        ("masked-\nfeature", "masked-feature"),
    ],
)
def test_academic_hyphenation_regression(
    original,
    expected,
):

    assert TextPreprocessor().preprocess(
        original
    ) == expected
