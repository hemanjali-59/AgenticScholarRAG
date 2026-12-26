
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from backend.core.config import settings

from backend.services.embedding_service import (
    EmbeddingService,
    get_embedding_service,
)

from backend.services.embedding_exceptions import (
    EmbeddingConfigurationError,
    EmbeddingGenerationError,
    EmbeddingInputError,
    EmbeddingModelLoadError,
    EmbeddingTokenLimitError,
    EmbeddingValidationError,
)

# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------


@pytest.fixture
def tokenizer():
    tokenizer = Mock()

    tokenizer.model_name = settings.embedding_model_name
    tokenizer.max_tokens = settings.embedding_max_tokens

    def count_tokens(text, add_special_tokens=False):
        count = len(text.split())

        if add_special_tokens:
            count += 2

        return count

    tokenizer.count_tokens.side_effect = count_tokens

    return tokenizer


@pytest.fixture
def model():
    model = Mock()

    model.get_embedding_dimension.return_value = 384
    model.max_seq_length = 512

    def encode(texts, **kwargs):
        vectors = np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        )

        for index in range(len(texts)):
            vectors[index, index % 384] = 1.0

        return vectors

    model.encode.side_effect = encode

    return model


@pytest.fixture
def service(tokenizer, model):
    return EmbeddingService(
        tokenizer=tokenizer,
        model=model,
        batch_size=8,
        use_query_instruction=True,
    )

# ---------------------------------------------------------
# Model initialization
# ---------------------------------------------------------


def test_lazy_model_initialization(tokenizer, model):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    assert service.is_loaded is False
    factory.assert_not_called()


def test_model_loaded_on_first_inference(tokenizer, model):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    service.embed_documents(["Machine learning"])

    assert service.is_loaded is True
    factory.assert_called_once()


def test_model_loaded_only_once(tokenizer, model):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    service.embed_documents(["First document"])
    service.embed_documents(["Second document"])
    service.embed_query("Search query")

    factory.assert_called_once()


def test_injected_model_is_loaded(service):
    assert service.is_loaded is True


def test_warmup_loads_model(tokenizer, model):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    service.warmup()

    assert service.is_loaded is True
    factory.assert_called_once()
    model.encode.assert_called_once()


def test_concurrent_model_initialization(tokenizer, model):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    texts = [
        "First document",
        "Second document",
        "Third document",
        "Fourth document",
    ]

    def generate(text):
        return service.embed_documents([text])

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(generate, texts))

    factory.assert_called_once()

    assert service.is_loaded is True

    for result in results:
        assert result.shape == (1, 384)

# ---------------------------------------------------------
# Document embeddings
# ---------------------------------------------------------


def test_document_embedding_shape(service):
    vectors = service.embed_documents(
        ["Document one", "Document two"]
    )

    assert vectors.shape == (2, 384)


def test_document_embedding_dtype(service):
    vectors = service.embed_documents(["Research paper"])

    assert vectors.dtype == np.float32


def test_document_embeddings_are_normalized(service):
    vectors = service.embed_documents(
        ["First document", "Second document"]
    )

    norms = np.linalg.norm(vectors, axis=1)

    assert np.allclose(norms, 1.0)


def test_document_embeddings_are_finite(service):
    vectors = service.embed_documents(["Research paper"])

    assert np.isfinite(vectors).all()


def test_document_text_is_not_prefixed(service, model):
    texts = ["Machine learning", "Semantic search"]

    service.embed_documents(texts)

    args, kwargs = model.encode.call_args

    assert args[0] == texts
    assert kwargs["prompt"] == ""


def test_document_order_preserved(service, model):
    texts = [
        "First document",
        "Second document",
        "Third document",
    ]

    vectors = service.embed_documents(texts)

    args, _ = model.encode.call_args

    assert args[0] == texts
    assert vectors[0, 0] == 1.0
    assert vectors[1, 1] == 1.0
    assert vectors[2, 2] == 1.0

# ---------------------------------------------------------
# Query embeddings
# ---------------------------------------------------------


def test_single_query_shape(service):
    vector = service.embed_query("What is semantic search?")

    assert vector.shape == (384,)


def test_single_query_dtype(service):
    vector = service.embed_query("Machine learning")

    assert vector.dtype == np.float32


def test_single_query_normalization(service):
    vector = service.embed_query("Machine learning")

    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_multiple_query_shape(service):
    vectors = service.embed_queries(
        ["First query", "Second query"]
    )

    assert vectors.shape == (2, 384)


def test_query_instruction_enabled(service, model):
    query = "What is semantic search?"

    service.embed_query(query)

    args, kwargs = model.encode.call_args

    expected = service.query_instruction + query

    assert args[0] == [expected]
    assert kwargs["prompt"] == ""


def test_query_instruction_disabled(tokenizer, model):
    service = EmbeddingService(
        tokenizer=tokenizer,
        model=model,
        use_query_instruction=False,
    )

    query = "What is semantic search?"

    service.embed_query(query)

    args, _ = model.encode.call_args

    assert args[0] == [query]


def test_query_instruction_applied_to_all_queries(
    service,
    model,
):
    queries = ["First query", "Second query"]

    service.embed_queries(queries)

    args, _ = model.encode.call_args

    expected = [
        service.query_instruction + query
        for query in queries
    ]

    assert args[0] == expected

# ---------------------------------------------------------
# Empty batches
# ---------------------------------------------------------


def test_empty_document_batch(tokenizer, model):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    vectors = service.embed_documents([])

    assert vectors.shape == (0, 384)
    assert vectors.dtype == np.float32
    assert service.is_loaded is False

    factory.assert_not_called()


def test_empty_query_batch(tokenizer, model):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    vectors = service.embed_queries([])

    assert vectors.shape == (0, 384)
    assert vectors.dtype == np.float32
    assert service.is_loaded is False

    factory.assert_not_called()

# ---------------------------------------------------------
# Invalid input
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", "   \n\t"],
)
def test_empty_document_rejected(service, text):
    with pytest.raises(EmbeddingInputError):
        service.embed_documents([text])


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", "   \n\t"],
)
def test_empty_query_rejected(service, text):
    with pytest.raises(EmbeddingInputError):
        service.embed_query(text)


@pytest.mark.parametrize(
    "value",
    [None, 123, 1.5, True, {}, []],
)
def test_non_string_document_rejected(service, value):
    with pytest.raises(EmbeddingInputError):
        service.embed_documents([value])


@pytest.mark.parametrize(
    "value",
    [None, 123, 1.5, True, {}, []],
)
def test_non_string_query_rejected(service, value):
    with pytest.raises(EmbeddingInputError):
        service.embed_query(value)


@pytest.mark.parametrize(
    "value",
    [None, "document", 123, ("document",)],
)
def test_invalid_document_container(service, value):
    with pytest.raises(EmbeddingInputError):
        service.embed_documents(value)


@pytest.mark.parametrize(
    "value",
    [None, "query", 123, ("query",)],
)
def test_invalid_query_container(service, value):
    with pytest.raises(EmbeddingInputError):
        service.embed_queries(value)


def test_invalid_batch_rejected_before_model_loading(
    tokenizer,
    model,
):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    with pytest.raises(EmbeddingInputError):
        service.embed_documents(
            ["Valid document", ""]
        )

    factory.assert_not_called()

# ---------------------------------------------------------
# Token capacity
# ---------------------------------------------------------


def test_exact_token_capacity_accepted(service):
    text = "machine " * 510

    vectors = service.embed_documents([text])

    assert vectors.shape == (1, 384)


def test_document_token_overflow(service):
    text = "machine " * 511

    with pytest.raises(EmbeddingTokenLimitError):
        service.embed_documents([text])


def test_large_document_token_overflow(service):
    text = "machine " * 600

    with pytest.raises(
        EmbeddingTokenLimitError,
        match="602 tokens",
    ):
        service.embed_documents([text])


def test_query_instruction_counts_toward_limit(
    service,
    tokenizer,
):
    query = "machine " * 510

    assert tokenizer.count_tokens(
        query,
        add_special_tokens=True,
    ) == 512

    with pytest.raises(EmbeddingTokenLimitError):
        service.embed_query(query)


def test_maximum_query_without_instruction(
    tokenizer,
    model,
):
    service = EmbeddingService(
        tokenizer=tokenizer,
        model=model,
        use_query_instruction=False,
    )

    vector = service.embed_query("machine " * 510)

    assert vector.shape == (384,)


def test_token_overflow_does_not_load_model(
    tokenizer,
    model,
):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    with pytest.raises(EmbeddingTokenLimitError):
        service.embed_documents(["machine " * 600])

    factory.assert_not_called()

# ---------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------


@pytest.mark.parametrize("batch_size", [0, -1, -8])
def test_invalid_batch_size(
    tokenizer,
    model,
    batch_size,
):
    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingService(
            tokenizer=tokenizer,
            model=model,
            batch_size=batch_size,
        )


def test_tokenizer_model_mismatch(tokenizer, model):
    tokenizer.model_name = "incorrect-model"

    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingService(
            tokenizer=tokenizer,
            model=model,
        )


def test_tokenizer_capacity_mismatch(tokenizer, model):
    tokenizer.max_tokens = 256

    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingService(
            tokenizer=tokenizer,
            model=model,
        )


def test_model_dimension_mismatch(tokenizer, model):
    model.get_embedding_dimension.return_value = 768

    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingService(
            tokenizer=tokenizer,
            model=model,
        )


def test_model_capacity_mismatch(tokenizer, model):
    model.max_seq_length = 256

    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingService(
            tokenizer=tokenizer,
            model=model,
        )


def test_unsupported_device(
    tokenizer,
    model,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "embedding_device",
        "cuda",
    )

    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingService(
            tokenizer=tokenizer,
            model=model,
        )


def test_empty_enabled_instruction(
    tokenizer,
    model,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "embedding_query_instruction",
        " ",
    )

    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingService(
            tokenizer=tokenizer,
            model=model,
            use_query_instruction=True,
        )

# ---------------------------------------------------------
# Model failures
# ---------------------------------------------------------


def test_model_loading_failure(tokenizer):
    factory = Mock(
        side_effect=RuntimeError("Model unavailable")
    )

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    with pytest.raises(EmbeddingModelLoadError):
        service.embed_documents(["Research paper"])

    assert service.is_loaded is False


def test_model_loading_can_retry(tokenizer, model):
    factory = Mock(
        side_effect=[
            RuntimeError("Temporary failure"),
            model,
        ]
    )

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    with pytest.raises(EmbeddingModelLoadError):
        service.embed_documents(["Research paper"])

    vectors = service.embed_documents(["Research paper"])

    assert vectors.shape == (1, 384)
    assert service.is_loaded is True
    assert factory.call_count == 2


def test_inference_failure(service, model):
    model.encode.side_effect = RuntimeError(
        "Inference failed"
    )

    with pytest.raises(EmbeddingGenerationError):
        service.embed_documents(["Research paper"])

# ---------------------------------------------------------
# Numerical validation
# ---------------------------------------------------------


def test_invalid_output_type(service, model):
    model.encode.side_effect = None
    model.encode.return_value = [[1.0] * 384]

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["Research paper"])


def test_invalid_embedding_dimensions(service, model):
    model.encode.side_effect = None

    model.encode.return_value = np.zeros(
        (1, 768),
        dtype=np.float32,
    )

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["Research paper"])


def test_invalid_embedding_count(service, model):
    model.encode.side_effect = None

    model.encode.return_value = np.zeros(
        (2, 384),
        dtype=np.float32,
    )

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["Research paper"])


def test_invalid_embedding_dtype(service, model):
    model.encode.side_effect = None

    model.encode.return_value = np.zeros(
        (1, 384),
        dtype=np.float64,
    )

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["Research paper"])


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_embeddings(service, model, value):
    model.encode.side_effect = None

    vectors = np.zeros(
        (1, 384),
        dtype=np.float32,
    )

    vectors[0, 0] = value

    model.encode.return_value = vectors

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["Research paper"])


def test_zero_vector_rejected(service, model):
    model.encode.side_effect = None

    model.encode.return_value = np.zeros(
        (1, 384),
        dtype=np.float32,
    )

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["Research paper"])


def test_non_normalized_vector_rejected(service, model):
    model.encode.side_effect = None

    vectors = np.zeros(
        (1, 384),
        dtype=np.float32,
    )

    vectors[0, 0] = 5.0

    model.encode.return_value = vectors

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["Research paper"])

# ---------------------------------------------------------
# Batch inference
# ---------------------------------------------------------


def test_batch_size_forwarded_to_model(service, model):
    service.embed_documents(
        ["Research document"] * 20
    )

    _, kwargs = model.encode.call_args

    assert kwargs["batch_size"] == 8


def test_custom_batch_size(tokenizer, model):
    service = EmbeddingService(
        tokenizer=tokenizer,
        model=model,
        batch_size=4,
    )

    service.embed_documents(["Document"] * 10)

    _, kwargs = model.encode.call_args

    assert kwargs["batch_size"] == 4


def test_model_encoding_options(service, model):
    service.embed_documents(["Research document"])

    _, kwargs = model.encode.call_args

    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True
    assert kwargs["show_progress_bar"] is False
    assert kwargs["precision"] == "float32"
    assert kwargs["prompt"] == ""


def test_large_batch_output_shape(service):
    vectors = service.embed_documents(
        ["Research document"] * 100
    )

    assert vectors.shape == (100, 384)

# ---------------------------------------------------------
# Model information and service caching
# ---------------------------------------------------------


def test_model_information(service):
    info = service.model_info()

    assert info["model_name"] == settings.embedding_model_name
    assert info["model_revision"] == settings.embedding_model_revision
    assert info["dimensions"] == 384
    assert info["max_tokens"] == 512
    assert info["device"] == "cpu"
    assert info["batch_size"] == 8
    assert info["normalized"] is True
    assert info["dtype"] == "float32"
    assert info["is_loaded"] is True


def test_model_information_does_not_load_model(
    tokenizer,
    model,
):
    factory = Mock(return_value=model)

    service = EmbeddingService(
        tokenizer=tokenizer,
        model_factory=factory,
    )

    info = service.model_info()

    assert info["is_loaded"] is False

    factory.assert_not_called()


def test_cached_service_instance(tokenizer, monkeypatch):
    get_embedding_service.cache_clear()

    monkeypatch.setattr(
        "backend.services.embedding_service.get_tokenizer_service",
        lambda: tokenizer,
    )

    try:
        first = get_embedding_service()
        second = get_embedding_service()

        assert first is second
        assert first.is_loaded is False

    finally:
        get_embedding_service.cache_clear()
