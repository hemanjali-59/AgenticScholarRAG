

class RegistryError(Exception):
    """Base exception for document registry errors."""


class RegistryConfigurationError(RegistryError):
    """Invalid registry configuration."""


class RegistryConnectionError(RegistryError):
    """Could not connect to the registry database."""


class RegistryInitializationError(RegistryError):
    """Could not initialize the registry database."""


class RegistrySchemaError(RegistryError):
    """Unsupported or incompatible database schema."""


class RegistryTransactionError(RegistryError):
    """Registry transaction failed."""


class RegistryIntegrityError(RegistryError):
    """Registry integrity validation failed."""


class DocumentRegistryError(RegistryError):
    """Document registry operation failed."""


class DocumentNotRegisteredError(DocumentRegistryError):
    """Requested document is not registered."""


class DocumentStateError(DocumentRegistryError):
    """Invalid document lifecycle transition."""


class RegistryRepositoryError(RegistryError):
    """Base exception for repository operations."""


class RegistryDocumentNotFoundError(RegistryRepositoryError):
    """Requested document does not exist."""


class RegistryRecordError(RegistryRepositoryError):
    """Stored registry record is inconsistent."""


class RegistryStateTransitionError(RegistryRepositoryError):
    """Requested lifecycle transition is invalid."""


class StorageInspectionError(RegistryError):
    """Base error for document storage inspection."""


class StorageInspectionInputError(StorageInspectionError):
    """Invalid storage inspection input."""


class StorageInspectionUnavailableError(StorageInspectionError):
    """Storage could not be accessed or inspected."""


class StorageInspectionIntegrityError(StorageInspectionError):
    """Inconsistent or malformed storage response."""


class StorageInspectionLimitError(StorageInspectionError):
    """Configured inspection safety limit exceeded."""


class ManifestVerificationError(RegistryError):
    """Base error for manifest verification."""


class ManifestVerificationInputError(
    ManifestVerificationError
):
    """Invalid manifest verification input."""


class ManifestVerificationIntegrityError(
    ManifestVerificationError
):
    """Inconsistent verification evidence."""
