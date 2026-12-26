
import logging
from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from backend.core.config import settings

logger = logging.getLogger(__name__)


class TokenizerService:
    """Lightweight tokenizer for embedding model inputs."""

    def __init__(
        self,
        model_name: str | None=None,
        max_tokens: int | None=None,
        local_files_only: bool | None=None,
        tokenizer: Tokenizer | None=None,
    ) -> None:

        self.model_name = (
            model_name
            if model_name is not None
            else settings.embedding_model_name
        )

        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else settings.embedding_max_tokens
        )

        self.local_files_only = (
            local_files_only
            if local_files_only is not None
            else settings.tokenizer_local_files_only
        )

        if self.max_tokens <= 0:
            raise ValueError(
                "Maximum token count must be positive"
            )

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else self._load_tokenizer()
        )

        # Prevent silent truncation and padding.
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        self.special_token_count = len(
            self.tokenizer.encode(
                "",
                add_special_tokens=True,
            ).ids
        )

        if self.max_tokens <= self.special_token_count:
            raise ValueError(
                "Maximum token count must exceed "
                "special token overhead"
            )

    def _load_tokenizer(self) -> Tokenizer:
        """Load tokenizer from Hugging Face cache."""

        tokenizer_path = hf_hub_download(
            repo_id=self.model_name,
            filename="tokenizer.json",
            revision=settings.embedding_model_revision,
            local_files_only=self.local_files_only,
        )

        logger.info(
            "Loaded tokenizer: %s",
            self.model_name,
        )

        return Tokenizer.from_file(tokenizer_path)

    def encode(
        self,
        text: str,
        add_special_tokens: bool=False,
    ) -> list[int]:
        """Convert text into token IDs."""

        return self.tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        ).ids

    def tokenize(self, text: str) -> list[str]:
        """Return individual token strings."""

        return self.tokenizer.encode(
            text,
            add_special_tokens=False,
        ).tokens

    def count_tokens(
        self,
        text: str,
        add_special_tokens: bool=False,
    ) -> int:
        """Count tokens without silent truncation."""

        return len(
            self.encode(
                text,
                add_special_tokens=add_special_tokens,
            )
        )

    def token_offsets(
        self,
        text: str,
    ) -> list[tuple[int, int]]:
        """Return token character offsets in source text."""

        return self.tokenizer.encode(
            text,
            add_special_tokens=False,
        ).offsets

    @property
    def available_content_tokens(self) -> int:
        """Return capacity excluding special tokens."""

        return (
            self.max_tokens
            -self.special_token_count
        )

    def fits_model(self, text: str) -> bool:
        """Check whether text fits the model limit."""

        return (
            self.count_tokens(
                text,
                add_special_tokens=True,
            )
            <= self.max_tokens
        )


@lru_cache(maxsize=1)
def get_tokenizer_service() -> TokenizerService:
    """Return a cached tokenizer service instance."""

    return TokenizerService()
