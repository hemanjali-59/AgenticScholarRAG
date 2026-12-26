
from functools import lru_cache
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
from qdrant_client import models

from backend.ingestion.pipeline import DocumentIngestionPipeline
from backend.indexing.indexing_service import get_vector_indexing_service
from backend.indexing.payload_indexes import PayloadIndexManager
from backend.registry.configuration import (
    get_processing_configuration,
    sha256_json,
)
from backend.registry.duplicate_service import DuplicateDetectionService
from backend.registry.migrations import RegistryMigrationManager
from backend.registry.repository import get_document_repository
from backend.registry.models import (
    DocumentRegistration,
    DocumentManifest,
    ChunkManifestEntry,
)


class DocumentService:

    def __init__(self):

        RegistryMigrationManager().migrate()

        self.repository = get_document_repository()
        self.configuration = get_processing_configuration()

        self.detector = DuplicateDetectionService(
            repository=self.repository,
            configuration=self.configuration,
        )

        self.indexer = get_vector_indexing_service()
        self.qdrant = self.indexer.qdrant_service
        self.point_builder = self.indexer.point_builder

        self.pipeline = DocumentIngestionPipeline()
        self.lock = RLock()

    def build_manifest(self, ingestion):

        entries = []

        for chunk in ingestion.chunks:

            payload = self.point_builder.build_payload(chunk)

            if hasattr(payload, "model_dump"):
                payload = payload.model_dump(mode="json")

            entries.append(
                ChunkManifestEntry(
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    payload_sha256=sha256_json(payload),
                )
            )

        return DocumentManifest(
            document_id=ingestion.metadata.document_id,
            total_pages=ingestion.metadata.total_pages,
            entries=tuple(entries),
        )

    def verify_manifest(self, manifest):

        self.qdrant.validate_collection()

        client = self.qdrant.client
        collection = self.qdrant.collection_name

        expected = {
            entry.chunk_id: entry.payload_sha256
            for entry in manifest.entries
        }

        count = self.indexer.count_document_points(
            manifest.document_id
        )

        if count != len(expected):
            return False

        ids = list(expected)

        for start in range(0, len(ids), 32):

            batch = ids[start:start + 32]

            records = client.retrieve(
                collection_name=collection,
                ids=batch,
                with_payload=True,
                with_vectors=True,
            )

            if len(records) != len(batch):
                return False

            if {str(r.id) for r in records} != set(batch):
                return False

            for record in records:

                point_id = str(record.id)
                payload = record.payload

                if not isinstance(payload, dict):
                    return False

                if payload.get("document_id") != manifest.document_id:
                    return False

                if payload.get("chunk_id") != point_id:
                    return False

                if sha256_json(payload) != expected[point_id]:
                    return False

                if not isinstance(record.vector, list):
                    return False

                vector = np.asarray(
                    record.vector,
                    dtype=np.float32,
                )

                if vector.shape != (self.qdrant.dimensions,):
                    return False

                if not np.isfinite(vector).all():
                    return False

                if not np.isclose(
                    np.linalg.norm(vector),
                    1.0,
                    atol=1e-5,
                    rtol=0,
                ):
                    return False

        return (
            self.indexer.count_document_points(
                manifest.document_id
            ) == len(expected)
        )

    def ingest_document(self, file_path):

        started = perf_counter()

        with self.lock:

            candidate = self.detector.build_candidate(
                file_path
            )

            registration = DocumentRegistration(
                document_id=candidate.document_id,
                filename=candidate.filename,
                file_size_bytes=candidate.file_size_bytes,
                configuration_fingerprint=(
                    candidate.configuration_fingerprint
                ),
                collection_name=candidate.collection_name,
            )

            registered = self.repository.register(
                registration
            )

            document = registered.document

            if not registered.configuration_matches:
                raise RuntimeError(
                    "Processing configuration mismatch. "
                    "Explicit reindexing is required."
                )

            if document.status.value == "indexing":
                raise RuntimeError(
                    "An indexing attempt is already active."
                )

            if document.status.value == "indexed":

                manifest = self.repository.get_manifest(
                    document.document_id
                )

                if manifest is None:
                    raise RuntimeError(
                        "Indexed document has no manifest."
                    )

                if not self.verify_manifest(manifest):
                    raise RuntimeError(
                        "Stored document failed integrity "
                        "verification. Manual recovery required."
                    )

                return {
                    "status": "duplicate",
                    "document_id": document.document_id,
                    "filename": document.filename,
                    "total_chunks": document.expected_chunks,
                    "verified": True,
                    "elapsed_seconds": round(
                        perf_counter() - started, 4
                    ),
                }

            if document.status.value == "failed":
                raise RuntimeError(
                    "Previous indexing attempt failed. "
                    "Explicit recovery is required."
                )

            if document.filename != candidate.filename:
                raise RuntimeError(
                    "Use the original registered filename "
                    "for unfinished documents."
                )

            ingestion = self.pipeline.ingest(file_path)

            if (
                ingestion.metadata.document_id
                != candidate.document_id
            ):
                raise RuntimeError(
                    "Document changed during ingestion."
                )

            manifest = self.build_manifest(ingestion)

            PayloadIndexManager(
                qdrant_service=self.qdrant
            ).ensure_indexes()

            # Existing unregistered vectors may only be
            # adopted if their entire manifest matches.
            existing_count = (
                self.indexer.count_document_points(
                    candidate.document_id
                )
            )

            if existing_count and not self.verify_manifest(
                manifest
            ):
                raise RuntimeError(
                    "Existing storage does not match the "
                    "expected manifest. Manual review required."
                )

            active = self.repository.start_indexing(
                document.document_id
            )

            attempt = active.attempt_count

            try:

                self.repository.save_manifest(
                    document.document_id,
                    attempt,
                    manifest,
                )

                if existing_count == 0:

                    self.indexer.index_document(
                        ingestion
                    )

                if not self.verify_manifest(manifest):
                    raise RuntimeError(
                        "Final manifest verification failed."
                    )

                self.repository.mark_indexed(
                    document.document_id,
                    attempt,
                    manifest,
                )

            except Exception as error:

                self.repository.mark_failed(
                    document.document_id,
                    attempt,
                    str(error) or type(error).__name__,
                )

                raise

            return {
                "status": "indexed",
                "document_id": document.document_id,
                "filename": document.filename,
                "total_pages": manifest.total_pages,
                "total_chunks": manifest.total_chunks,
                "verified": True,
                "adopted_existing_points": existing_count > 0,
                "elapsed_seconds": round(
                    perf_counter() - started, 4
                ),
            }

    def list_documents(self):

        return [
            document.model_dump(mode="json")
            for document in self.repository.list_documents()
        ]


@lru_cache(maxsize=1)
def get_document_service():

    return DocumentService()
