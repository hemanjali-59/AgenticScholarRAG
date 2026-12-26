
import json

from functools import lru_cache

from pydantic import ValidationError

from backend.registry.database import (
    RegistryDatabase,
    get_registry_database,
)
from backend.registry.models import (
    ChunkManifestEntry,
    DocumentManifest,
)

from backend.registry.exceptions import (
    RegistryStateTransitionError,
)

from backend.registry.migrations import (
    RegistryMigrationManager,
)

from backend.registry.configuration import (
    canonical_json_bytes,
    is_valid_sha256,
)

from backend.registry.exceptions import (
    RegistryRepositoryError,
    RegistryDocumentNotFoundError,
    RegistryRecordError,
)

from backend.registry.models import (
    DocumentStatus,
    DocumentRegistration,
    RegisteredDocument,
    DocumentEvent,
    RegistrationResult,
    utc_now,
)


class DocumentRepository:

    MAX_PAGE_SIZE = 1000

    def __init__(
        self,
        database: RegistryDatabase | None=None,
    ):

        self.database = (
            database
            if database is not None
            else get_registry_database()
        )

        RegistryMigrationManager(
            database=self.database
        ).validate_schema()

    @staticmethod
    def _validate_document_id(document_id):

        if not is_valid_sha256(document_id):

            raise RegistryRepositoryError(
                "Invalid document SHA256."
            )

    @staticmethod
    def _normalize_status(status):

        if status is None:
            return None

        try:

            return DocumentStatus(status).value

        except (ValueError, TypeError) as exc:

            raise RegistryRepositoryError(
                f"Invalid document status: {status}"
            ) from exc

    @classmethod
    def _validate_pagination(
        cls,
        limit,
        offset,
    ):

        if (
            type(limit) is not int
            or not 1 <= limit <= cls.MAX_PAGE_SIZE
        ):

            raise RegistryRepositoryError(
                f"Limit must be between 1 and "
                f"{cls.MAX_PAGE_SIZE}."
            )

        if (
            type(offset) is not int
            or offset < 0
            or offset > 2 ** 63 - 1
        ):

            raise RegistryRepositoryError(
                "Offset must be a valid "
                "nonnegative integer."
            )

    @staticmethod
    def _row_to_document(row):

        if row is None:
            return None

        try:

            return RegisteredDocument.model_validate(
                dict(row)
            )

        except ValidationError as exc:

            raise RegistryRecordError(
                "Stored document record failed "
                "application validation."
            ) from exc

    @staticmethod
    def _row_to_event(row):

        try:

            data = dict(row)

            data["details"] = json.loads(
                data["details"]
            )

            return DocumentEvent.model_validate(
                data
            )

        except (
            ValidationError,
            ValueError,
            TypeError,
        ) as exc:

            raise RegistryRecordError(
                "Stored event record is invalid."
            ) from exc

    def _fetch_document(
        self,
        connection,
        document_id,
    ):

        row = connection.execute(
            """
            SELECT *
            FROM documents
            WHERE document_id = ?
            """,
            (document_id,),
        ).fetchone()

        return self._row_to_document(row)

    @staticmethod
    def _insert_event(
        connection,
        event: DocumentEvent,
    ):

        connection.execute(
            """
            INSERT INTO document_events (
                document_id,
                event_type,
                previous_status,
                new_status,
                details,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.document_id,
                event.event_type,
                (
                    event.previous_status.value
                    if event.previous_status
                    else None
                ),
                (
                    event.new_status.value
                    if event.new_status
                    else None
                ),
                canonical_json_bytes(
                    event.details
                ).decode("utf-8"),
                event.created_at.isoformat(),
            ),
        )

    def register(
        self,
        registration: DocumentRegistration,
    ) -> RegistrationResult:

        if not isinstance(
            registration,
            DocumentRegistration,
        ):

            raise RegistryRepositoryError(
                "Expected DocumentRegistration."
            )

        # Revalidate in case the model was created
        # using model_construct or model_copy.
        try:

            registration = (
                DocumentRegistration.model_validate(
                    registration.model_dump()
                )
            )

        except ValidationError as exc:

            raise RegistryRepositoryError(
                "Invalid registration request."
            ) from exc

        with self.database.transaction(
            immediate=True
        ) as connection:

            existing = self._fetch_document(
                connection,
                registration.document_id,
            )

            if existing is not None:

                if (
                    existing.file_size_bytes
                    != registration.file_size_bytes
                ):

                    raise RegistryRecordError(
                        "Identical document ID has "
                        "inconsistent file size."
                    )

                configuration_matches = (
                    existing.configuration_fingerprint
                    == registration.configuration_fingerprint
                    and existing.collection_name
                    == registration.collection_name
                )

                return RegistrationResult(
                    document=existing,
                    created=False,
                    configuration_matches=(
                        configuration_matches
                    ),
                    filename_matches=(
                        existing.filename
                        == registration.filename
                    ),
                )

            timestamp = utc_now()

            connection.execute(
                """
                INSERT INTO documents (
                    document_id,
                    filename,
                    file_size_bytes,
                    configuration_fingerprint,
                    collection_name,
                    status,
                    expected_chunks,
                    attempt_count,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    registration.document_id,
                    registration.filename,
                    registration.file_size_bytes,
                    registration.configuration_fingerprint,
                    registration.collection_name,
                    DocumentStatus.PENDING.value,
                    0,
                    0,
                    timestamp.isoformat(),
                    timestamp.isoformat(),
                ),
            )

            self._insert_event(
                connection,
                DocumentEvent(
                    document_id=registration.document_id,
                    event_type="registered",
                    previous_status=None,
                    new_status=DocumentStatus.PENDING,
                    details={
                        "filename": registration.filename,
                        "file_size_bytes": (
                            registration.file_size_bytes
                        ),
                        "configuration_fingerprint": (
                            registration.configuration_fingerprint
                        ),
                        "collection_name": (
                            registration.collection_name
                        ),
                    },
                    created_at=timestamp,
                ),
            )

            document = self._fetch_document(
                connection,
                registration.document_id,
            )

            if document is None:

                raise RegistryRecordError(
                    "Document missing after registration."
                )

            return RegistrationResult(
                document=document,
                created=True,
                configuration_matches=True,
                filename_matches=True,
            )

    def get_document(
        self,
        document_id: str,
    ) -> RegisteredDocument | None:

        self._validate_document_id(
            document_id
        )

        with self.database.transaction(
            immediate=False
        ) as connection:

            return self._fetch_document(
                connection,
                document_id,
            )

    def require_document(
        self,
        document_id: str,
    ) -> RegisteredDocument:

        document = self.get_document(
            document_id
        )

        if document is None:

            raise RegistryDocumentNotFoundError(
                f"Document not found: {document_id}"
            )

        return document

    def document_exists(
        self,
        document_id: str,
    ) -> bool:

        return (
            self.get_document(document_id)
            is not None
        )

    def list_documents(
        self,
        status: DocumentStatus | str | None=None,
        limit: int=100,
        offset: int=0,
    ) -> list[RegisteredDocument]:

        self._validate_pagination(
            limit,
            offset,
        )

        normalized_status = (
            self._normalize_status(status)
        )

        query = "SELECT * FROM documents"

        parameters = []

        if normalized_status is not None:

            query += " WHERE status = ?"

            parameters.append(
                normalized_status
            )

        query += """
            ORDER BY updated_at DESC,
                     document_id ASC
            LIMIT ? OFFSET ?
        """

        parameters.extend(
            [limit, offset]
        )

        with self.database.transaction(
            immediate=False
        ) as connection:

            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

            return [
                self._row_to_document(row)
                for row in rows
            ]

    def count_documents(
        self,
        status: DocumentStatus | str | None=None,
    ) -> int:

        normalized_status = (
            self._normalize_status(status)
        )

        query = (
            "SELECT COUNT(*) FROM documents"
        )

        parameters = []

        if normalized_status is not None:

            query += " WHERE status = ?"

            parameters.append(
                normalized_status
            )

        with self.database.transaction(
            immediate=False
        ) as connection:

            return connection.execute(
                query,
                parameters,
            ).fetchone()[0]

    def list_events(
        self,
        document_id: str,
        limit: int=100,
        offset: int=0,
    ) -> list[DocumentEvent]:

        self._validate_document_id(
            document_id
        )

        self._validate_pagination(
            limit,
            offset,
        )

        with self.database.transaction(
            immediate=False
        ) as connection:

            if self._fetch_document(
                connection,
                document_id,
            ) is None:

                raise RegistryDocumentNotFoundError(
                    f"Document not found: {document_id}"
                )

            rows = connection.execute(
                """
                SELECT *
                FROM document_events
                WHERE document_id = ?
                ORDER BY event_id ASC
                LIMIT ? OFFSET ?
                """,
                (
                    document_id,
                    limit,
                    offset,
                ),
            ).fetchall()

            return [
                self._row_to_event(row)
                for row in rows
            ]
    
    def _require_document_in_transaction(
        self,
        connection,
        document_id,
    ):

        document = self._fetch_document(
            connection,
            document_id,
        )

        if document is None:

            raise RegistryDocumentNotFoundError(
                f"Document not found: {document_id}"
            )

        return document

    @staticmethod
    def _validate_attempt(attempt):

        if (
            type(attempt) is not int
            or not 1 <= attempt <= 2 ** 63 - 1
        ):

            raise RegistryStateTransitionError(
                "Attempt must be a positive integer."
            )

    def _require_active_attempt(
        self,
        connection,
        document_id,
        attempt,
    ):

        self._validate_attempt(attempt)

        document = (
            self._require_document_in_transaction(
                connection,
                document_id,
            )
        )

        if document.status != DocumentStatus.INDEXING:

            raise RegistryStateTransitionError(
                f"Document is not indexing. "
                f"Current status: {document.status.value}"
            )

        if document.attempt_count != attempt:

            raise RegistryStateTransitionError(
                f"Stale indexing attempt. "
                f"Expected: {document.attempt_count}, "
                f"received: {attempt}."
            )

        return document

    @staticmethod
    def _transition_timestamp(document):

        return max(
            utc_now(),
            document.updated_at,
        )

    @staticmethod
    def _require_updated_row(cursor):

        if cursor.rowcount != 1:

            raise RegistryStateTransitionError(
                "Conditional document update failed."
            )

    def start_indexing(
        self,
        document_id: str,
    ) -> RegisteredDocument:

        self._validate_document_id(
            document_id
        )

        with self.database.transaction(
            immediate=True
        ) as connection:

            document = (
                self._require_document_in_transaction(
                    connection,
                    document_id,
                )
            )

            if document.status not in (
                DocumentStatus.PENDING,
                DocumentStatus.FAILED,
            ):

                raise RegistryStateTransitionError(
                    f"Cannot start indexing from "
                    f"{document.status.value}."
                )

            if document.attempt_count >= 2 ** 63 - 1:

                raise RegistryStateTransitionError(
                    "Indexing attempt limit reached."
                )

            attempt = document.attempt_count + 1

            timestamp = (
                self._transition_timestamp(
                    document
                )
            )

            cursor = connection.execute(
                """
                UPDATE documents
                SET status = ?,
                    attempt_count = ?,
                    expected_chunks = 0,
                    total_pages = NULL,
                    last_error = NULL,
                    indexed_at = NULL,
                    updated_at = ?
                WHERE document_id = ?
                  AND status = ?
                  AND attempt_count = ?
                """,
                (
                    DocumentStatus.INDEXING.value,
                    attempt,
                    timestamp.isoformat(),
                    document_id,
                    document.status.value,
                    document.attempt_count,
                ),
            )

            self._require_updated_row(cursor)

            # A new attempt must establish its
            # own expected chunk manifest.
            connection.execute(
                """
                DELETE FROM document_chunks
                WHERE document_id = ?
                """,
                (document_id,),
            )

            self._insert_event(
                connection,
                DocumentEvent(
                    document_id=document_id,
                    event_type="indexing_started",
                    previous_status=document.status,
                    new_status=DocumentStatus.INDEXING,
                    details={
                        "attempt": attempt,
                        "retry": (
                            document.status
                            == DocumentStatus.FAILED
                        ),
                    },
                    created_at=timestamp,
                ),
            )

            return (
                self._require_document_in_transaction(
                    connection,
                    document_id,
                )
            )

    def _fetch_manifest(
        self,
        connection,
        document: RegisteredDocument,
    ) -> DocumentManifest | None:

        rows = connection.execute(
            """
            SELECT document_id,
                   chunk_id,
                   chunk_index,
                   page_number,
                   payload_sha256
            FROM document_chunks
            WHERE document_id = ?
            ORDER BY chunk_index ASC
            """,
            (document.document_id,),
        ).fetchall()

        if document.expected_chunks == 0:

            if rows:

                raise RegistryRecordError(
                    "Unexpected manifest entries "
                    "for document with zero expected chunks."
                )

            return None

        if len(rows) != document.expected_chunks:

            raise RegistryRecordError(
                f"Manifest count mismatch. "
                f"Expected: {document.expected_chunks}, "
                f"found: {len(rows)}."
            )

        try:

            entries = tuple(
                ChunkManifestEntry.model_validate(
                    dict(row)
                )
                for row in rows
            )

            return DocumentManifest(
                document_id=document.document_id,
                total_pages=document.total_pages,
                entries=entries,
            )

        except ValidationError as exc:

            raise RegistryRecordError(
                "Stored manifest failed validation."
            ) from exc

    def get_manifest(
        self,
        document_id: str,
    ) -> DocumentManifest | None:

        self._validate_document_id(
            document_id
        )

        with self.database.transaction(
            immediate=False
        ) as connection:

            document = (
                self._require_document_in_transaction(
                    connection,
                    document_id,
                )
            )

            return self._fetch_manifest(
                connection,
                document,
            )

    def save_manifest(
        self,
        document_id: str,
        attempt: int,
        manifest: DocumentManifest,
    ) -> RegisteredDocument:

        self._validate_document_id(
            document_id
        )

        self._validate_attempt(attempt)

        if not isinstance(
            manifest,
            DocumentManifest,
        ):

            raise RegistryRepositoryError(
                "Expected DocumentManifest."
            )

        try:

            manifest = (
                DocumentManifest.model_validate(
                    manifest.model_dump()
                )
            )

        except ValidationError as exc:

            raise RegistryRepositoryError(
                "Invalid document manifest."
            ) from exc

        if manifest.document_id != document_id:

            raise RegistryRepositoryError(
                "Manifest document ID mismatch."
            )

        with self.database.transaction(
            immediate=True
        ) as connection:

            document = (
                self._require_active_attempt(
                    connection,
                    document_id,
                    attempt,
                )
            )

            existing = self._fetch_manifest(
                connection,
                document,
            )

            if existing is not None:

                if existing == manifest:

                    # Idempotent retry of the same
                    # manifest persistence operation.
                    return document

                raise RegistryStateTransitionError(
                    "A different manifest already "
                    "exists for this indexing attempt."
                )

            timestamp = (
                self._transition_timestamp(
                    document
                )
            )

            connection.executemany(
                """
                INSERT INTO document_chunks (
                    document_id,
                    chunk_id,
                    chunk_index,
                    page_number,
                    payload_sha256
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        entry.document_id,
                        entry.chunk_id,
                        entry.chunk_index,
                        entry.page_number,
                        entry.payload_sha256,
                    )
                    for entry in manifest.entries
                ],
            )

            cursor = connection.execute(
                """
                UPDATE documents
                SET total_pages = ?,
                    expected_chunks = ?,
                    updated_at = ?
                WHERE document_id = ?
                  AND status = ?
                  AND attempt_count = ?
                  AND expected_chunks = 0
                """,
                (
                    manifest.total_pages,
                    manifest.total_chunks,
                    timestamp.isoformat(),
                    document_id,
                    DocumentStatus.INDEXING.value,
                    attempt,
                ),
            )

            self._require_updated_row(cursor)

            updated = (
                self._require_document_in_transaction(
                    connection,
                    document_id,
                )
            )

            stored_manifest = (
                self._fetch_manifest(
                    connection,
                    updated,
                )
            )

            if stored_manifest != manifest:

                raise RegistryRecordError(
                    "Manifest persistence "
                    "verification failed."
                )

            self._insert_event(
                connection,
                DocumentEvent(
                    document_id=document_id,
                    event_type="manifest_saved",
                    previous_status=DocumentStatus.INDEXING,
                    new_status=DocumentStatus.INDEXING,
                    details={
                        "attempt": attempt,
                        "total_pages": (
                            manifest.total_pages
                        ),
                        "expected_chunks": (
                            manifest.total_chunks
                        ),
                    },
                    created_at=timestamp,
                ),
            )

            return updated

    def mark_indexed(
        self,
        document_id: str,
        attempt: int,
        verified_manifest: DocumentManifest,
    ) -> RegisteredDocument:

        self._validate_document_id(
            document_id
        )

        self._validate_attempt(attempt)

        if not isinstance(
            verified_manifest,
            DocumentManifest,
        ):

            raise RegistryRepositoryError(
                "Expected verified DocumentManifest."
            )

        try:

            verified_manifest = (
                DocumentManifest.model_validate(
                    verified_manifest.model_dump()
                )
            )

        except ValidationError as exc:

            raise RegistryRepositoryError(
                "Invalid verified manifest."
            ) from exc

        with self.database.transaction(
            immediate=True
        ) as connection:

            document = (
                self._require_active_attempt(
                    connection,
                    document_id,
                    attempt,
                )
            )

            expected_manifest = (
                self._fetch_manifest(
                    connection,
                    document,
                )
            )

            if expected_manifest is None:

                raise RegistryStateTransitionError(
                    "Cannot finalize indexing "
                    "without a persisted manifest."
                )

            if verified_manifest != expected_manifest:

                raise RegistryStateTransitionError(
                    "Verified manifest does not "
                    "match the expected manifest."
                )

            timestamp = (
                self._transition_timestamp(
                    document
                )
            )

            cursor = connection.execute(
                """
                UPDATE documents
                SET status = ?,
                    indexed_at = ?,
                    updated_at = ?,
                    last_error = NULL
                WHERE document_id = ?
                  AND status = ?
                  AND attempt_count = ?
                """,
                (
                    DocumentStatus.INDEXED.value,
                    timestamp.isoformat(),
                    timestamp.isoformat(),
                    document_id,
                    DocumentStatus.INDEXING.value,
                    attempt,
                ),
            )

            self._require_updated_row(cursor)

            self._insert_event(
                connection,
                DocumentEvent(
                    document_id=document_id,
                    event_type="indexing_completed",
                    previous_status=DocumentStatus.INDEXING,
                    new_status=DocumentStatus.INDEXED,
                    details={
                        "attempt": attempt,
                        "verified_chunks": (
                            verified_manifest.total_chunks
                        ),
                    },
                    created_at=timestamp,
                ),
            )

            return (
                self._require_document_in_transaction(
                    connection,
                    document_id,
                )
            )

    def mark_failed(
        self,
        document_id: str,
        attempt: int,
        error: str,
    ) -> RegisteredDocument:

        self._validate_document_id(
            document_id
        )

        self._validate_attempt(attempt)

        if (
            not isinstance(error, str)
            or not error.strip()
        ):

            raise RegistryRepositoryError(
                "Failure requires a nonempty error."
            )

        error = error.strip()[:4096]

        with self.database.transaction(
            immediate=True
        ) as connection:

            document = (
                self._require_active_attempt(
                    connection,
                    document_id,
                    attempt,
                )
            )

            timestamp = (
                self._transition_timestamp(
                    document
                )
            )

            cursor = connection.execute(
                """
                UPDATE documents
                SET status = ?,
                    last_error = ?,
                    indexed_at = NULL,
                    updated_at = ?
                WHERE document_id = ?
                  AND status = ?
                  AND attempt_count = ?
                """,
                (
                    DocumentStatus.FAILED.value,
                    error,
                    timestamp.isoformat(),
                    document_id,
                    DocumentStatus.INDEXING.value,
                    attempt,
                ),
            )

            self._require_updated_row(cursor)

            self._insert_event(
                connection,
                DocumentEvent(
                    document_id=document_id,
                    event_type="indexing_failed",
                    previous_status=DocumentStatus.INDEXING,
                    new_status=DocumentStatus.FAILED,
                    details={
                        "attempt": attempt,
                        "error": error,
                    },
                    created_at=timestamp,
                ),
            )

            return (
                self._require_document_in_transaction(
                    connection,
                    document_id,
                )
            )


@lru_cache(maxsize=1)
def get_document_repository():

    return DocumentRepository()
