
import hashlib
import shutil

from unittest.mock import Mock
from uuid import NAMESPACE_URL, uuid5

import pymupdf
import pytest

from backend.ingestion.exceptions import (
    DocumentValidationError,
)

from backend.registry.configuration import (
    ProcessingConfiguration,
    get_processing_configuration,
)

from backend.registry.database import (
    RegistryDatabase,
)

from backend.registry.migrations import (
    RegistryMigrationManager,
)

from backend.registry.repository import (
    DocumentRepository,
)

from backend.registry.models import (
    DocumentRegistration,
    DocumentManifest,
    ChunkManifestEntry,
)

from backend.registry.duplicate_models import (
    DuplicateDecision,
)

from backend.registry.duplicate_service import (
    DuplicateDetectionService,
)

from backend.registry.exceptions import (
    RegistryIntegrityError,
    RegistryConfigurationError,
)


@pytest.fixture
def database(tmp_path):

    database = RegistryDatabase(
        db_path=tmp_path / "duplicates.sqlite3"
    )

    RegistryMigrationManager(
        database=database
    ).migrate()

    return database


@pytest.fixture
def repository(database):

    return DocumentRepository(
        database=database
    )


@pytest.fixture
def service(repository):

    return DuplicateDetectionService(
        repository=repository
    )


def create_pdf(path, text):

    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_text(
            (72, 72),
            text,
        )

        document.save(path)

    return path


@pytest.fixture
def pdf(tmp_path):

    return create_pdf(
        tmp_path / "sample.pdf",
        "ScholarRAG duplicate detection test.",
    )


def register_pdf(
    service,
    repository,
    pdf,
    **overrides,
):

    candidate = service.build_candidate(
        pdf
    )

    data = candidate.model_dump()

    data.update(overrides)

    return repository.register(
        DocumentRegistration(**data)
    ).document


def complete_document(
    service,
    repository,
    pdf,
):

    document = register_pdf(
        service,
        repository,
        pdf,
    )

    document_id = document.document_id

    active = repository.start_indexing(
        document_id
    )

    manifest = DocumentManifest(
        document_id=document_id,
        total_pages=1,
        entries=(
            ChunkManifestEntry(
                document_id=document_id,
                chunk_id=str(
                    uuid5(
                        NAMESPACE_URL,
                        document_id,
                    )
                ),
                chunk_index=0,
                page_number=1,
                payload_sha256="c" * 64,
            ),
        ),
    )

    repository.save_manifest(
        document_id,
        active.attempt_count,
        manifest,
    )

    return repository.mark_indexed(
        document_id,
        active.attempt_count,
        manifest,
    )


def test_new_pdf(
    service,
    repository,
    pdf,
):

    result = service.detect(pdf)

    assert result.decision == (
        DuplicateDecision.NEW_DOCUMENT
    )

    assert repository.count_documents() == 0


def test_candidate_identity(service, pdf):

    candidate = service.build_candidate(pdf)

    expected = hashlib.sha256(
        pdf.read_bytes()
    ).hexdigest()

    assert candidate.document_id == expected

    assert candidate.filename == pdf.name

    assert candidate.file_size_bytes == (
        pdf.stat().st_size
    )


def test_candidate_configuration(service, pdf):

    candidate = service.build_candidate(pdf)

    assert candidate.configuration_fingerprint == (
        service.configuration.fingerprint
    )

    assert candidate.collection_name == (
        service.collection_name
    )


def test_pending_document(
    service,
    repository,
    pdf,
):

    register_pdf(
        service,
        repository,
        pdf,
    )

    result = service.detect(pdf)

    assert result.decision == (
        DuplicateDecision.PENDING_DOCUMENT
    )


def test_indexing_document(
    service,
    repository,
    pdf,
):

    document = register_pdf(
        service,
        repository,
        pdf,
    )

    repository.start_indexing(
        document.document_id
    )

    result = service.detect(pdf)

    assert result.decision == (
        DuplicateDecision.INDEXING_IN_PROGRESS
    )

    assert result.attempt_count == 1


def test_failed_document(
    service,
    repository,
    pdf,
):

    document = register_pdf(
        service,
        repository,
        pdf,
    )

    repository.start_indexing(
        document.document_id
    )

    repository.mark_failed(
        document.document_id,
        1,
        "Simulated failure",
    )

    result = service.detect(pdf)

    assert result.decision == (
        DuplicateDecision.RETRY_REQUIRED
    )


def test_indexed_requires_verification(
    service,
    repository,
    pdf,
):

    complete_document(
        service,
        repository,
        pdf,
    )

    result = service.detect(pdf)

    assert result.decision == (
        DuplicateDecision.VERIFICATION_REQUIRED
    )

    assert result.requires_storage_verification

    assert not result.safe_to_skip


def test_renamed_pdf(
    service,
    repository,
    pdf,
    tmp_path,
):

    register_pdf(
        service,
        repository,
        pdf,
    )

    renamed = tmp_path / "renamed.pdf"

    shutil.copyfile(pdf, renamed)

    result = service.detect(renamed)

    assert result.is_duplicate

    assert result.filename_changed

    assert result.canonical_filename == (
        "sample.pdf"
    )

    assert result.incoming_filename == (
        "renamed.pdf"
    )


def test_same_filename_different_content(
    service,
    repository,
    pdf,
    tmp_path,
):

    register_pdf(
        service,
        repository,
        pdf,
    )

    other_directory = tmp_path / "other"

    other_directory.mkdir()

    different = create_pdf(
        other_directory / pdf.name,
        "Completely different research content.",
    )

    result = service.detect(different)

    assert result.decision == (
        DuplicateDecision.NEW_DOCUMENT
    )


def test_configuration_mismatch(
    service,
    repository,
    pdf,
):

    register_pdf(
        service,
        repository,
        pdf,
        configuration_fingerprint="d" * 64,
    )

    result = service.detect(pdf)

    assert result.decision == (
        DuplicateDecision.CONFIGURATION_MISMATCH
    )


def test_collection_mismatch(
    service,
    repository,
    pdf,
):

    register_pdf(
        service,
        repository,
        pdf,
        collection_name="different_collection",
    )

    result = service.detect(pdf)

    assert result.decision == (
        DuplicateDecision.CONFIGURATION_MISMATCH
    )


def test_detection_does_not_register(
    service,
    repository,
    pdf,
):

    for _ in range(5):

        service.detect(pdf)

    assert repository.count_documents() == 0


def test_existing_record_not_modified(
    service,
    repository,
    pdf,
):

    document = register_pdf(
        service,
        repository,
        pdf,
    )

    before_events = repository.list_events(
        document.document_id
    )

    for _ in range(5):

        service.detect(pdf)

    assert repository.require_document(
        document.document_id
    ) == document

    assert repository.list_events(
        document.document_id
    ) == before_events


def test_persistent_duplicate_detection(
    service,
    repository,
    database,
    pdf,
):

    register_pdf(
        service,
        repository,
        pdf,
    )

    reopened = DocumentRepository(
        database=RegistryDatabase(
            db_path=database.db_path
        )
    )

    new_service = DuplicateDetectionService(
        repository=reopened
    )

    result = new_service.detect(pdf)

    assert result.is_duplicate


def test_missing_file(
    service,
    tmp_path,
):

    with pytest.raises(DocumentValidationError):

        service.detect(
            tmp_path / "missing.pdf"
        )


def test_unsupported_file(
    service,
    tmp_path,
):

    path = tmp_path / "sample.txt"

    path.write_text(
        "Not a PDF",
        encoding="utf-8",
    )

    with pytest.raises(DocumentValidationError):

        service.detect(path)


def test_corrupted_pdf(
    service,
    tmp_path,
):

    path = tmp_path / "corrupted.pdf"

    path.write_bytes(
        b"Invalid PDF content"
    )

    with pytest.raises(DocumentValidationError):

        service.detect(path)


def test_empty_pdf(
    service,
    tmp_path,
):

    path = tmp_path / "empty.pdf"

    path.touch()

    with pytest.raises(DocumentValidationError):

        service.detect(path)


def test_file_change_during_fingerprinting(
    repository,
    pdf,
):

    fingerprinter = Mock()

    def mutate_file(path):

        original = path.read_bytes()

        digest = hashlib.sha256(
            original
        ).hexdigest()

        with path.open("ab") as stream:

            stream.write(b"modified")

        return digest

    fingerprinter.generate.side_effect = (
        mutate_file
    )

    service = DuplicateDetectionService(
        repository=repository,
        fingerprinter=fingerprinter,
    )

    with pytest.raises(
        RegistryIntegrityError,
        match="Document changed",
    ):

        service.detect(pdf)


def test_invalid_file_never_queries_registry(
    tmp_path,
):

    repository = Mock()

    service = DuplicateDetectionService(
        repository=repository
    )

    with pytest.raises(DocumentValidationError):

        service.detect(
            tmp_path / "missing.pdf"
        )

    repository.get_document.assert_not_called()


def test_invalid_file_never_fingerprinted(
    repository,
    tmp_path,
):

    fingerprinter = Mock()

    service = DuplicateDetectionService(
        repository=repository,
        fingerprinter=fingerprinter,
    )

    with pytest.raises(DocumentValidationError):

        service.detect(
            tmp_path / "missing.pdf"
        )

    fingerprinter.generate.assert_not_called()


def test_fingerprint_failure_propagates(
    pdf,
):

    repository = Mock()

    fingerprinter = Mock()

    fingerprinter.generate.side_effect = (
        RuntimeError("Fingerprint failure")
    )

    service = DuplicateDetectionService(
        repository=repository,
        fingerprinter=fingerprinter,
    )

    with pytest.raises(
        RuntimeError,
        match="Fingerprint failure",
    ):

        service.detect(pdf)

    repository.get_document.assert_not_called()


def test_registry_failure_propagates(pdf):

    repository = Mock()

    repository.get_document.side_effect = (
        RuntimeError("Registry unavailable")
    )

    service = DuplicateDetectionService(
        repository=repository
    )

    with pytest.raises(
        RuntimeError,
        match="Registry unavailable",
    ):

        service.detect(pdf)


def test_invalid_configuration_type(repository):

    with pytest.raises(
        RegistryConfigurationError
    ):

        DuplicateDetectionService(
            repository=repository,
            configuration={},
        )


def test_missing_collection_configuration(
    repository,
):

    configuration = (
        ProcessingConfiguration.from_manifest(
            {"example": "invalid"}
        )
    )

    with pytest.raises(
        RegistryConfigurationError
    ):

        DuplicateDetectionService(
            repository=repository,
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "collection",
    ["", " ", None, 123],
)
def test_invalid_collection_configuration(
    repository,
    collection,
):

    configuration = (
        ProcessingConfiguration.from_manifest(
            {
                "vector_storage": {
                    "collection_name": collection
                }
            }
        )
    )

    with pytest.raises(
        RegistryConfigurationError
    ):

        DuplicateDetectionService(
            repository=repository,
            configuration=configuration,
        )


def test_candidate_configuration_guard(
    service,
    pdf,
):

    candidate = service.build_candidate(
        pdf
    ).model_copy(
        update={
            "configuration_fingerprint": "d" * 64
        }
    )

    with pytest.raises(
        RegistryConfigurationError
    ):

        service.detect_candidate(candidate)


def test_candidate_collection_guard(
    service,
    pdf,
):

    candidate = service.build_candidate(
        pdf
    ).model_copy(
        update={
            "collection_name": "other_collection"
        }
    )

    with pytest.raises(
        RegistryConfigurationError
    ):

        service.detect_candidate(candidate)


def test_candidate_type_guard(service):

    with pytest.raises(TypeError):

        service.detect_candidate({})


def test_precomputed_candidate(
    service,
    repository,
    pdf,
):

    candidate = service.build_candidate(pdf)

    register_pdf(
        service,
        repository,
        pdf,
    )

    result = service.detect_candidate(
        candidate
    )

    assert result == service.detect(pdf)


def test_metrics(service, pdf):

    report = service.detect_with_metrics(
        pdf
    )

    assert report["result"].decision == (
        DuplicateDecision.NEW_DOCUMENT
    )

    assert report["candidate"].filename == (
        pdf.name
    )

    metrics = report["metrics"]

    assert set(metrics) == {
        "validation_ms",
        "fingerprint_ms",
        "lookup_and_classification_ms",
        "total_ms",
    }

    assert all(
        value >= 0
        for value in metrics.values()
    )

    assert metrics["total_ms"] >= (
        metrics["fingerprint_ms"]
    )


def test_custom_configuration(
    repository,
    pdf,
):

    manifest = (
        get_processing_configuration().manifest
    )

    manifest["vector_storage"][
        "collection_name"
    ] = "custom_documents"

    configuration = (
        ProcessingConfiguration.from_manifest(
            manifest
        )
    )

    service = DuplicateDetectionService(
        repository=repository,
        configuration=configuration,
    )

    candidate = service.build_candidate(pdf)

    assert candidate.collection_name == (
        "custom_documents"
    )

    assert candidate.configuration_fingerprint == (
        configuration.fingerprint
    )
