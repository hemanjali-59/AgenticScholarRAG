
SCHEMA_VERSION = 1

DOCUMENT_STATUSES = (
    "pending",
    "indexing",
    "indexed",
    "failed",
)

REQUIRED_TABLES = {
    "documents",
    "document_chunks",
    "document_events",
}

REQUIRED_INDEXES = {
    "idx_documents_status",
    "idx_documents_filename",
    "idx_documents_updated_at",
    "idx_document_chunks_page",
    "idx_document_events_document",
    "idx_document_events_created_at",
}

CREATE_DOCUMENTS_TABLE = """
CREATE TABLE documents (

    document_id TEXT PRIMARY KEY NOT NULL
        CHECK (
            length(document_id) = 64
            AND document_id NOT GLOB '*[^0-9a-f]*'
        ),

    filename TEXT NOT NULL
        CHECK (length(trim(filename)) > 0),

    file_size_bytes INTEGER NOT NULL
        CHECK (file_size_bytes > 0),

    total_pages INTEGER
        CHECK (total_pages > 0),

    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (
            status IN (
                'pending',
                'indexing',
                'indexed',
                'failed'
            )
        ),

    configuration_fingerprint TEXT NOT NULL
        CHECK (
            length(configuration_fingerprint) = 64
            AND configuration_fingerprint
                NOT GLOB '*[^0-9a-f]*'
        ),

    collection_name TEXT NOT NULL
        CHECK (length(trim(collection_name)) > 0),

    expected_chunks INTEGER NOT NULL DEFAULT 0
        CHECK (expected_chunks >= 0),

    attempt_count INTEGER NOT NULL DEFAULT 0
        CHECK (attempt_count >= 0),

    last_error TEXT,

    created_at TEXT NOT NULL,

    updated_at TEXT NOT NULL,

    indexed_at TEXT,

    CHECK (
        status != 'indexed'
        OR (
            expected_chunks > 0
            AND total_pages IS NOT NULL
            AND indexed_at IS NOT NULL
            AND last_error IS NULL
        )
    ),

    CHECK (
        status != 'failed'
        OR (
            last_error IS NOT NULL
            AND length(trim(last_error)) > 0
        )
    )

) STRICT
"""

CREATE_DOCUMENT_CHUNKS_TABLE = """
CREATE TABLE document_chunks (

    document_id TEXT NOT NULL,

    chunk_id TEXT NOT NULL
        CHECK (length(chunk_id) = 36),

    chunk_index INTEGER NOT NULL
        CHECK (chunk_index >= 0),

    page_number INTEGER NOT NULL
        CHECK (page_number > 0),

    payload_sha256 TEXT NOT NULL
        CHECK (
            length(payload_sha256) = 64
            AND payload_sha256
                NOT GLOB '*[^0-9a-f]*'
        ),

    PRIMARY KEY (
        document_id,
        chunk_id
    ),

    UNIQUE (
        document_id,
        chunk_index
    ),

    FOREIGN KEY (document_id)
        REFERENCES documents(document_id)
        ON DELETE CASCADE

) STRICT
"""

CREATE_DOCUMENT_EVENTS_TABLE = """
CREATE TABLE document_events (

    event_id INTEGER PRIMARY KEY,

    document_id TEXT NOT NULL,

    event_type TEXT NOT NULL
        CHECK (length(trim(event_type)) > 0),

    previous_status TEXT
        CHECK (
            previous_status IS NULL
            OR previous_status IN (
                'pending',
                'indexing',
                'indexed',
                'failed'
            )
        ),

    new_status TEXT
        CHECK (
            new_status IS NULL
            OR new_status IN (
                'pending',
                'indexing',
                'indexed',
                'failed'
            )
        ),

    details TEXT NOT NULL DEFAULT '{}'
        CHECK (
            CASE
                WHEN json_valid(details)
                THEN json_type(details) = 'object'
                ELSE 0
            END
        ),

    created_at TEXT NOT NULL,

    FOREIGN KEY (document_id)
        REFERENCES documents(document_id)
        ON DELETE CASCADE

) STRICT
"""

CREATE_INDEX_STATEMENTS = (

    """
    CREATE INDEX idx_documents_status
    ON documents(status)
    """,

    """
    CREATE INDEX idx_documents_filename
    ON documents(filename)
    """,

    """
    CREATE INDEX idx_documents_updated_at
    ON documents(updated_at)
    """,

    """
    CREATE INDEX idx_document_chunks_page
    ON document_chunks(
        document_id,
        page_number
    )
    """,

    """
    CREATE INDEX idx_document_events_document
    ON document_events(
        document_id,
        event_id
    )
    """,

    """
    CREATE INDEX idx_document_events_created_at
    ON document_events(created_at)
    """,

)

MIGRATION_1_STATEMENTS = (

    CREATE_DOCUMENTS_TABLE,

    CREATE_DOCUMENT_CHUNKS_TABLE,

    CREATE_DOCUMENT_EVENTS_TABLE,

    *CREATE_INDEX_STATEMENTS,

)
