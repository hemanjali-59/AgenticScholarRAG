
import hashlib
import logging
from pathlib import Path

from backend.ingestion.exceptions import FingerprintError

logger = logging.getLogger(__name__)


class DocumentFingerprinter:
    """Generate content-based document identifiers using SHA-256."""

    DEFAULT_BUFFER_SIZE = 1024 * 1024

    def __init__(
        self,
        buffer_size: int=DEFAULT_BUFFER_SIZE,
    ) -> None:

        if buffer_size <= 0:
            raise ValueError(
                "Buffer size must be positive"
            )

        self.buffer_size = buffer_size

    def generate(
        self,
        file_path: str | Path,
    ) -> str:
        """Generate a SHA-256 fingerprint for a file."""

        path = Path(file_path)
        hasher = hashlib.sha256()

        try:
            with path.open("rb") as file:

                while True:
                    block = file.read(self.buffer_size)

                    if not block:
                        break

                    hasher.update(block)

        except OSError as exc:
            raise FingerprintError(
                f"Unable to fingerprint document: {path.name}"
            ) from exc

        fingerprint = hasher.hexdigest()

        logger.debug(
            "Fingerprint generated for %s: %s",
            path.name,
            fingerprint,
        )

        return fingerprint

    def generate_from_bytes(
        self,
        content: bytes,
    ) -> str:
        """Generate a SHA-256 fingerprint from raw bytes."""

        return hashlib.sha256(content).hexdigest()

    def verify(
        self,
        file_path: str | Path,
        expected_fingerprint: str,
    ) -> bool:
        """Verify a file against an expected fingerprint."""

        actual_fingerprint = self.generate(file_path)

        return actual_fingerprint == expected_fingerprint
