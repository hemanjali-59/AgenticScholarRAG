
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from backend.ingestion.validator import (
    PDFValidator,
)

from backend.ingestion.fingerprint import (
    DocumentFingerprinter,
)

from backend.registry.configuration import (
    ProcessingConfiguration,
    get_processing_configuration,
)

from backend.registry.repository import (
    DocumentRepository,
    get_document_repository,
)

from backend.registry.duplicate_detector import (
    DuplicateDetector,
)

from backend.registry.duplicate_models import (
    DuplicateCandidate,
    DuplicateDetectionResult,
)

from backend.registry.exceptions import (
    RegistryIntegrityError,
    RegistryConfigurationError,
)


class DuplicateDetectionService:

    """
    Read-only document duplicate detection.

    Validates an incoming PDF, calculates its
    content identity, retrieves its registry
    record, and classifies its processing state.
    """

    def __init__(
        self,
        repository=None,
        validator=None,
        fingerprinter=None,
        detector=None,
        configuration=None,
    ):

        self.repository = (
            repository
            if repository is not None
            else get_document_repository()
        )

        self.validator = (
            validator
            if validator is not None
            else PDFValidator()
        )

        self.fingerprinter = (
            fingerprinter
            if fingerprinter is not None
            else DocumentFingerprinter()
        )

        self.detector = (
            detector
            if detector is not None
            else DuplicateDetector()
        )

        self.configuration = (
            configuration
            if configuration is not None
            else get_processing_configuration()
        )

        self._validate_configuration()

    def _validate_configuration(self):

        if not isinstance(
            self.configuration,
            ProcessingConfiguration,
        ):

            raise RegistryConfigurationError(
                "Expected ProcessingConfiguration."
            )

        manifest = self.configuration.manifest

        try:

            collection_name = manifest[
                "vector_storage"
            ]["collection_name"]

        except (KeyError, TypeError) as exc:

            raise RegistryConfigurationError(
                "Processing configuration does not "
                "define a vector collection."
            ) from exc

        if (
            not isinstance(collection_name, str)
            or not collection_name.strip()
        ):

            raise RegistryConfigurationError(
                "Invalid vector collection name."
            )

        self.collection_name = collection_name

    @staticmethod
    def _file_snapshot(path: Path):

        try:

            stat = path.stat()

        except OSError as exc:

            raise RegistryIntegrityError(
                "Unable to inspect document file."
            ) from exc

        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    @staticmethod
    def _validate_unchanged(
        before,
        after,
    ):

        if before != after:

            raise RegistryIntegrityError(
                "Document changed during duplicate "
                "detection. Retry with a stable file."
            )

    def _inspect_candidate(
        self,
        file_path: str | Path,
    ):

        path = Path(file_path)

        started = perf_counter()

        self.validator.validate(path)

        validation_seconds = (
            perf_counter() - started
        )

        before = self._file_snapshot(path)

        started = perf_counter()

        document_id = self.fingerprinter.generate(
            path
        )

        fingerprint_seconds = (
            perf_counter() - started
        )

        after = self._file_snapshot(path)

        self._validate_unchanged(
            before,
            after,
        )

        candidate = DuplicateCandidate(
            document_id=document_id,
            filename=path.name,
            file_size_bytes=after[2],
            configuration_fingerprint=(
                self.configuration.fingerprint
            ),
            collection_name=self.collection_name,
        )

        return (
            candidate,
            validation_seconds,
            fingerprint_seconds,
        )

    def build_candidate(
        self,
        file_path: str | Path,
    ) -> DuplicateCandidate:

        candidate, _, _ = (
            self._inspect_candidate(file_path)
        )

        return candidate

    def detect_candidate(
        self,
        candidate: DuplicateCandidate,
    ) -> DuplicateDetectionResult:

        if not isinstance(
            candidate,
            DuplicateCandidate,
        ):

            raise TypeError(
                "Expected DuplicateCandidate."
            )

        candidate = DuplicateCandidate.model_validate(
            candidate.model_dump()
        )

        if (
            candidate.configuration_fingerprint
            != self.configuration.fingerprint
        ):

            raise RegistryConfigurationError(
                "Candidate configuration does not "
                "match the active configuration."
            )

        if (
            candidate.collection_name
            != self.collection_name
        ):

            raise RegistryConfigurationError(
                "Candidate collection does not "
                "match the active collection."
            )

        existing_document = (
            self.repository.get_document(
                candidate.document_id
            )
        )

        return self.detector.classify(
            candidate,
            existing_document,
        )

    def detect(
        self,
        file_path: str | Path,
    ) -> DuplicateDetectionResult:

        candidate = self.build_candidate(
            file_path
        )

        return self.detect_candidate(
            candidate
        )

    def detect_with_metrics(
        self,
        file_path: str | Path,
    ) -> dict:

        total_started = perf_counter()

        (
            candidate,
            validation_seconds,
            fingerprint_seconds,
        ) = self._inspect_candidate(
            file_path
        )

        started = perf_counter()

        result = self.detect_candidate(
            candidate
        )

        lookup_and_classification_seconds = (
            perf_counter() - started
        )

        total_seconds = (
            perf_counter() - total_started
        )

        return {
            "candidate": candidate,
            "result": result,
            "metrics": {
                "validation_ms": round(
                    validation_seconds * 1000,
                    6,
                ),
                "fingerprint_ms": round(
                    fingerprint_seconds * 1000,
                    6,
                ),
                "lookup_and_classification_ms": round(
                    lookup_and_classification_seconds
                    * 1000,
                    6,
                ),
                "total_ms": round(
                    total_seconds * 1000,
                    6,
                ),
            },
        }


@lru_cache(maxsize=1)
def get_duplicate_detection_service():

    return DuplicateDetectionService()
