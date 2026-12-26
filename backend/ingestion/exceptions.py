
class IngestionError(Exception):
    """Base exception for document ingestion errors."""


class DocumentValidationError(IngestionError):
    """Raised when a document fails validation."""


class UnsupportedFileTypeError(DocumentValidationError):
    """Raised when the file type is unsupported."""


class DocumentNotFoundError(DocumentValidationError):
    """Raised when the document does not exist."""


class EmptyDocumentError(DocumentValidationError):
    """Raised when a document is empty."""


class FileTooLargeError(DocumentValidationError):
    """Raised when a document exceeds the size limit."""


class CorruptedPDFError(DocumentValidationError):
    """Raised when a PDF is invalid or corrupted."""


class EncryptedPDFError(DocumentValidationError):
    """Raised when a PDF requires authentication."""


class DuplicateDocumentError(IngestionError):
    """Raised when a document has already been ingested."""


class FingerprintError(IngestionError):
    """Raised when document fingerprinting fails."""


class PDFParsingError(IngestionError):
    """Raised when PDF extraction fails."""


class NoExtractableTextError(PDFParsingError):
    """Raised when no usable text can be extracted."""


class PreprocessingError(IngestionError):
    """Raised when text preprocessing fails."""


class ChunkingError(IngestionError):
    """Raised when document chunking fails."""


class PageLimitExceededError(DocumentValidationError):
    """Raised when a PDF exceeds the maximum page count."""


class DocumentAccessError(DocumentValidationError):
    """Raised when a document cannot be accessed."""


class IngestionIntegrityError(IngestionError):
    """Raised when finalized ingestion output violates
    required integrity constraints."""
