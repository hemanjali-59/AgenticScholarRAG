
from backend.registry.duplicate_models import (
    DuplicateCandidate,
    DuplicateDecision,
    DuplicateDetectionResult,
)

from backend.registry.exceptions import (
    RegistryIntegrityError,
)


class DuplicateDetector:

    """
    Classify document identity and registry state.

    This classifier does not modify the registry,
    generate embeddings, or access Qdrant.
    """

    def classify(
        self,
        candidate: DuplicateCandidate,
        existing_document=None,
    ) -> DuplicateDetectionResult:

        if not isinstance(
            candidate,
            DuplicateCandidate,
        ):

            raise TypeError(
                "Expected a DuplicateCandidate."
            )

        if existing_document is None:

            return DuplicateDetectionResult(
                document_id=candidate.document_id,
                incoming_filename=candidate.filename,
                canonical_filename=candidate.filename,
                decision=DuplicateDecision.NEW_DOCUMENT,
                registered=False,
                reason=(
                    "No existing registry record "
                    "matches this document fingerprint."
                ),
            )

        if (
            existing_document.document_id
            != candidate.document_id
        ):

            raise RegistryIntegrityError(
                "Registry document identity does not "
                "match the incoming document."
            )

        if (
            existing_document.file_size_bytes
            != candidate.file_size_bytes
        ):

            raise RegistryIntegrityError(
                "Matching document fingerprints have "
                "inconsistent file sizes."
            )

        configuration_matches = (
            existing_document.configuration_fingerprint
            == candidate.configuration_fingerprint
        )

        collection_matches = (
            existing_document.collection_name
            == candidate.collection_name
        )

        filename_matches = (
            existing_document.filename
            == candidate.filename
        )

        raw_status = existing_document.status

        status = getattr(
            raw_status,
            "value",
            raw_status,
        )

        if status not in {
            "pending",
            "indexing",
            "indexed",
            "failed",
        }:

            raise RegistryIntegrityError(
                f"Unknown document status: {status}"
            )

        if not configuration_matches:

            decision = (
                DuplicateDecision.CONFIGURATION_MISMATCH
            )

            reason = (
                "The document was registered under "
                "a different processing configuration. "
                "Explicit reindexing is required."
            )

        elif not collection_matches:

            decision = (
                DuplicateDecision.CONFIGURATION_MISMATCH
            )

            reason = (
                "The registered vector collection "
                "does not match the requested collection."
            )

        elif status == "pending":

            decision = (
                DuplicateDecision.PENDING_DOCUMENT
            )

            reason = (
                "The document is registered but "
                "indexing has not started."
            )

        elif status == "indexing":

            decision = (
                DuplicateDecision.INDEXING_IN_PROGRESS
            )

            reason = (
                "An indexing attempt already exists. "
                "Automatic worker takeover is prohibited."
            )

        elif status == "failed":

            decision = (
                DuplicateDecision.RETRY_REQUIRED
            )

            reason = (
                "A previous indexing attempt failed. "
                "The document is eligible for a controlled retry."
            )

        else:

            decision = (
                DuplicateDecision.VERIFICATION_REQUIRED
            )

            reason = (
                "The document is marked indexed. "
                "Stored vectors and payloads must be "
                "verified before processing can be skipped."
            )

        if not filename_matches:

            reason += (
                " Identical content was supplied under "
                "a different filename. The original "
                "registered filename remains canonical."
            )

        return DuplicateDetectionResult(
            document_id=candidate.document_id,
            incoming_filename=candidate.filename,
            canonical_filename=existing_document.filename,
            decision=decision,
            registered=True,
            configuration_matches=configuration_matches,
            collection_matches=collection_matches,
            filename_matches=filename_matches,
            registry_status=status,
            attempt_count=existing_document.attempt_count,
            expected_chunks=existing_document.expected_chunks,
            reason=reason,
        )
