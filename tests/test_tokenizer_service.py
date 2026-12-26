
import pytest

from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from backend.services.tokenizer_service import (
    TokenizerService,
    get_tokenizer_service,
)


@pytest.fixture
def tokenizer():

    vocabulary = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "machine": 4,
        "learning": 5,
        "research": 6,
        "model": 7,
        "semantic": 8,
        "search": 9,
        "transform": 10,
        "##er": 11,
        ".": 12,
    }

    tokenizer = Tokenizer(
        WordPiece(
            vocab=vocabulary,
            unk_token="[UNK]",
        )
    )

    tokenizer.pre_tokenizer = Whitespace()

    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[
            ("[CLS]", 2),
            ("[SEP]", 3),
        ],
    )

    return tokenizer


@pytest.fixture
def service(tokenizer):

    return TokenizerService(
        tokenizer=tokenizer,
        max_tokens=512,
    )


def test_encode(service):

    assert service.encode(
        "machine learning"
    ) == [4, 5]


def test_tokenize(service):

    assert service.tokenize(
        "machine learning"
    ) == ["machine", "learning"]


def test_wordpiece_tokenization(service):

    assert service.tokenize(
        "transformer"
    ) == ["transform", "##er"]


def test_count_tokens(service):

    assert service.count_tokens(
        "machine learning research"
    ) == 3


def test_empty_text(service):

    assert service.count_tokens("") == 0


def test_whitespace_only(service):

    assert service.count_tokens("   ") == 0


def test_special_tokens(service):

    assert service.encode(
        "machine learning",
        add_special_tokens=True,
    ) == [2, 4, 5, 3]


def test_count_with_special_tokens(service):

    assert service.count_tokens(
        "machine learning",
        add_special_tokens=True,
    ) == 4


def test_special_token_overhead(service):

    assert service.special_token_count == 2


def test_available_content_tokens(service):

    assert service.available_content_tokens == 510


def test_token_offsets(service):

    assert service.token_offsets(
        "machine learning"
    ) == [(0, 7), (8, 16)]


def test_wordpiece_offsets(service):

    assert service.token_offsets(
        "transformer"
    ) == [(0, 9), (9, 11)]


def test_unknown_word(service):

    assert service.encode(
        "unknownword"
    ) == [1]


def test_text_fits_model(service):

    assert service.fits_model(
        "machine learning"
    )


def test_exact_model_limit(service):

    text = " ".join(["machine"] * 510)

    assert service.fits_model(text)


def test_exceeds_model_limit(service):

    text = " ".join(["machine"] * 511)

    assert not service.fits_model(text)


def test_no_silent_truncation(service):

    text = " ".join(["machine"] * 600)

    assert service.count_tokens(text) == 600


def test_padding_disabled(tokenizer):

    tokenizer.enable_padding(length=20)

    service = TokenizerService(
        tokenizer=tokenizer,
    )

    assert service.count_tokens(
        "machine learning"
    ) == 2


def test_truncation_disabled(tokenizer):

    tokenizer.enable_truncation(max_length=5)

    service = TokenizerService(
        tokenizer=tokenizer,
    )

    text = " ".join(["machine"] * 10)

    assert service.count_tokens(text) == 10


@pytest.mark.parametrize(
    "max_tokens",
    [0, -1, 1, 2],
)
def test_invalid_max_tokens(
    tokenizer,
    max_tokens,
):

    with pytest.raises(ValueError):

        TokenizerService(
            tokenizer=tokenizer,
            max_tokens=max_tokens,
        )


def test_cached_service(monkeypatch, tokenizer):

    get_tokenizer_service.cache_clear()

    monkeypatch.setattr(
        TokenizerService,
        "_load_tokenizer",
        lambda self: tokenizer,
    )

    try:

        first = get_tokenizer_service()
        second = get_tokenizer_service()

        assert first is second

    finally:

        get_tokenizer_service.cache_clear()
