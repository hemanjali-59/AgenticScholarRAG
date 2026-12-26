
import hashlib
import json
import re

from dataclasses import dataclass
from typing import Any

from backend.core.config import Settings, settings

from backend.ingestion.chunk_finalizer import (
    ChunkFinalizer,
)

from backend.registry.exceptions import (
    RegistryConfigurationError,
)

FINGERPRINT_SCHEMA_VERSION = "1.0.0"

SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically."""

    try:

        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    except (
        TypeError,
        ValueError,
        UnicodeError,
    ) as exc:

        raise RegistryConfigurationError(
            "Value cannot be canonically serialized."
        ) from exc


def sha256_json(value: Any) -> str:
    """Generate SHA256 from canonical JSON."""

    return hashlib.sha256(
        canonical_json_bytes(value)
    ).hexdigest()


def is_valid_sha256(value: Any) -> bool:

    return (
        isinstance(value, str)
        and SHA256_PATTERN.fullmatch(value)
        is not None
    )


@dataclass(frozen=True, slots=True)
class ProcessingConfiguration:

    canonical_json: str

    fingerprint: str

    def __post_init__(self):

        if not is_valid_sha256(self.fingerprint):

            raise RegistryConfigurationError(
                "Invalid configuration fingerprint."
            )

        try:

            parsed = json.loads(
                self.canonical_json
            )

        except (
            TypeError,
            ValueError,
        ) as exc:

            raise RegistryConfigurationError(
                "Invalid configuration JSON."
            ) from exc

        if not isinstance(parsed, dict):

            raise RegistryConfigurationError(
                "Configuration must be a JSON object."
            )

        expected_bytes = canonical_json_bytes(
            parsed
        )

        if (
            expected_bytes.decode("utf-8")
            != self.canonical_json
        ):

            raise RegistryConfigurationError(
                "Configuration JSON is not canonical."
            )

        expected_fingerprint = hashlib.sha256(
            expected_bytes
        ).hexdigest()

        if (
            expected_fingerprint
            != self.fingerprint
        ):

            raise RegistryConfigurationError(
                "Configuration fingerprint does not "
                "match its contents."
            )

    @classmethod
    def from_manifest(
        cls,
        manifest: dict[str, Any],
    ) -> "ProcessingConfiguration":

        if not isinstance(manifest, dict):

            raise RegistryConfigurationError(
                "Manifest must be a dictionary."
            )

        if not manifest:

            raise RegistryConfigurationError(
                "Configuration manifest is empty."
            )

        serialized = canonical_json_bytes(
            manifest
        )

        return cls(
            canonical_json=serialized.decode(
                "utf-8"
            ),
            fingerprint=hashlib.sha256(
                serialized
            ).hexdigest(),
        )

    @property
    def manifest(self) -> dict[str, Any]:

        # Return a new dictionary on every access.
        # This prevents mutation of the stored state.

        return json.loads(
            self.canonical_json
        )

    def matches(self, fingerprint: str) -> bool:

        return (
            is_valid_sha256(fingerprint)
            and self.fingerprint == fingerprint
        )

    def to_dict(self) -> dict[str, Any]:

        return {
            "fingerprint": self.fingerprint,
            "manifest": self.manifest,
        }


class ProcessingConfigurationBuilder:

    def __init__(
        self,
        configuration: Settings | None=None,
    ):

        self.configuration = (
            settings
            if configuration is None
            else configuration
        )

    def build_manifest(self) -> dict[str, Any]:

        config = self.configuration

        manifest = {

            "fingerprint_schema_version": (
                FINGERPRINT_SCHEMA_VERSION
            ),

            "pdf_parsing": {

                "algorithm_version": (
                    config.pdf_parser_version
                ),

                "extraction_strategy": (
                    config.pdf_extraction_strategy
                ),

            },

            "preprocessing": {

                "algorithm_version": (
                    config.preprocessing_version
                ),

                "normalize_unicode": (
                    config.normalize_unicode
                ),

                "repair_hyphenation": (
                    config.repair_hyphenation
                ),

                "normalize_whitespace": (
                    config.normalize_whitespace
                ),

                "remove_repeated_headers_footers": (
                    config.remove_repeated_headers_footers
                ),

                "header_footer_lines": (
                    config.header_footer_lines
                ),

                "header_footer_threshold": (
                    config.header_footer_threshold
                ),

            },

            "section_detection": {

                "algorithm_version": (
                    config.section_detection_version
                ),

            },

            "text_segmentation": {

                "algorithm_version": (
                    config.text_segmentation_version
                ),

            },

            "chunking": {

                "algorithm_version": (
                    ChunkFinalizer.CHUNKING_VERSION
                ),

                "target_tokens": (
                    config.chunk_target_tokens
                ),

                "maximum_tokens": (
                    config.chunk_max_tokens
                ),

                "overlap_tokens": (
                    config.chunk_overlap_tokens
                ),

            },

            "embedding": {

                "pipeline_version": (
                    config.embedding_pipeline_version
                ),

                "model_name": (
                    config.embedding_model_name
                ),

                "model_revision": (
                    config.embedding_model_revision
                ),

                "dimensions": (
                    config.embedding_dimensions
                ),

                "maximum_tokens": (
                    config.embedding_max_tokens
                ),

                "pooling": "cls",

                "normalized": True,

                "dtype": "float32",

            },

            "vector_storage": {

                "collection_name": (
                    config.qdrant_collection
                ),

                "distance": (
                    config.qdrant_distance
                ),

                "collection_schema_version": (
                    config.qdrant_collection_schema_version
                ),

                "payload_schema_version": (
                    config.indexing_payload_schema_version
                ),

            },

        }

        self._validate_manifest(
            manifest
        )

        return manifest

    @staticmethod
    def _validate_manifest(
        manifest: dict[str, Any],
    ):

        def validate_value(value, path):

            if isinstance(value, dict):

                for key, child in value.items():

                    validate_value(
                        child,
                        f"{path}.{key}",
                    )

            elif isinstance(value, str):

                if not value.strip():

                    raise RegistryConfigurationError(
                        f"Empty configuration value: "
                        f"{path}"
                    )

            elif value is None:

                raise RegistryConfigurationError(
                    f"Missing configuration value: "
                    f"{path}"
                )

        validate_value(
            manifest,
            "configuration",
        )

        chunking = manifest["chunking"]

        embedding = manifest["embedding"]

        target = chunking["target_tokens"]

        maximum = chunking["maximum_tokens"]

        overlap = chunking["overlap_tokens"]

        if not (
            0 < target <= maximum
        ):

            raise RegistryConfigurationError(
                "Invalid chunk token limits."
            )

        if not (
            0 <= overlap < maximum
        ):

            raise RegistryConfigurationError(
                "Invalid chunk overlap."
            )

        if embedding["dimensions"] <= 0:

            raise RegistryConfigurationError(
                "Embedding dimensions must be positive."
            )

        if (
            maximum
            > embedding["maximum_tokens"] - 2
        ):

            raise RegistryConfigurationError(
                "Chunk maximum exceeds the BGE "
                "content token budget."
            )

    def build(self) -> ProcessingConfiguration:

        return ProcessingConfiguration.from_manifest(
            self.build_manifest()
        )


def get_processing_configuration(
    configuration: Settings | None=None,
) -> ProcessingConfiguration:

    return ProcessingConfigurationBuilder(
        configuration=configuration
    ).build()
