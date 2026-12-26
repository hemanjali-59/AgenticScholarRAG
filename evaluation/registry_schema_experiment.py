
import json
import sqlite3

from pathlib import Path
from tempfile import TemporaryDirectory

from backend.registry.database import RegistryDatabase

from backend.registry.exceptions import (
    RegistrySchemaError,
    RegistryTransactionError,
)

from backend.registry.migrations import (
    RegistryMigrationManager,
)

from backend.registry.schema import (
    REQUIRED_TABLES,
    REQUIRED_INDEXES,
)

DOCUMENT_ID = "a" * 64

CONFIG_FINGERPRINT = "b" * 64

PAYLOAD_HASH = "c" * 64

TIMESTAMP = "2026-12-26T12:00:00+00:00"

CHUNK_ID = "f93e6499-5cb8-5ebd-80c9-5ae3be2c93e6"


def insert_document(
    connection,
    document_id=DOCUMENT_ID,
    filename="sample.pdf",
    file_size_bytes=1024,
    status="pending",
):

    connection.execute(
        """
        INSERT INTO documents (
            document_id,
            filename,
            file_size_bytes,
            status,
            configuration_fingerprint,
            collection_name,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            document_id,
            filename,
            file_size_bytes,
            status,
            CONFIG_FINGERPRINT,
            "scholar_documents",
            TIMESTAMP,
            TIMESTAMP,
        ),
    )


def insert_chunk(
    connection,
    document_id=DOCUMENT_ID,
    chunk_id=CHUNK_ID,
    chunk_index=0,
    page_number=1,
):

    connection.execute(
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
        (
            document_id,
            chunk_id,
            chunk_index,
            page_number,
            PAYLOAD_HASH,
        ),
    )


def insert_event(
    connection,
    details="{}",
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
            DOCUMENT_ID,
            "registered",
            None,
            "pending",
            details,
            TIMESTAMP,
        ),
    )


def count_rows(database, table):

    if table not in REQUIRED_TABLES:

        raise ValueError("Invalid table name.")

    with database.connection() as connection:

        return connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]


def constraint_rejected(database, operation):

    try:

        with database.transaction() as connection:

            operation(connection)

    except RegistryTransactionError as exc:

        return isinstance(
            exc.__cause__,
            sqlite3.IntegrityError,
        )

    return False


def schema_rejected(operation):

    try:

        operation()

    except RegistrySchemaError:

        return True

    return False


def main():

    checks = {}

    with TemporaryDirectory() as directory:

        root = Path(directory)

        database = RegistryDatabase(
            db_path=root / "registry.sqlite3"
        )

        manager = RegistryMigrationManager(
            database=database
        )

        first = manager.migrate()

        checks["initial_migration"] = (
            first["initial_version"] == 0
            and first["current_version"] == 1
            and first["applied_versions"] == [1]
        )

        checks["all_tables_created"] = (
            set(first["tables"]) == REQUIRED_TABLES
        )

        checks["all_indexes_created"] = (
            set(first["indexes"]) == REQUIRED_INDEXES
        )

        checks["schema_compatible"] = (
            first["compatible"]
        )

        second = manager.migrate()

        checks["idempotent_migration"] = (
            second["initial_version"] == 1
            and second["applied_versions"] == []
            and not second["migrated"]
        )

        with database.transaction() as connection:

            insert_document(connection)

            insert_chunk(connection)

            insert_event(connection)

        checks["valid_document_inserted"] = (
            count_rows(database, "documents") == 1
        )

        checks["valid_chunk_inserted"] = (
            count_rows(database, "document_chunks") == 1
        )

        checks["valid_event_inserted"] = (
            count_rows(database, "document_events") == 1
        )

        checks["duplicate_document_rejected"] = (
            constraint_rejected(
                database,
                insert_document,
            )
        )

        checks["invalid_document_hash_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_document(
                    c,
                    document_id="invalid",
                ),
            )
        )

        checks["nonhex_document_hash_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_document(
                    c,
                    document_id="z" * 64,
                ),
            )
        )

        checks["empty_filename_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_document(
                    c,
                    document_id="d" * 64,
                    filename=" ",
                ),
            )
        )

        checks["invalid_file_size_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_document(
                    c,
                    document_id="d" * 64,
                    file_size_bytes=0,
                ),
            )
        )

        checks["invalid_status_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_document(
                    c,
                    document_id="d" * 64,
                    status="unknown",
                ),
            )
        )

        checks["incomplete_indexed_state_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_document(
                    c,
                    document_id="d" * 64,
                    status="indexed",
                ),
            )
        )

        checks["failed_without_error_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_document(
                    c,
                    document_id="d" * 64,
                    status="failed",
                ),
            )
        )

        checks["orphan_chunk_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_chunk(
                    c,
                    document_id="e" * 64,
                ),
            )
        )

        checks["duplicate_chunk_rejected"] = (
            constraint_rejected(
                database,
                insert_chunk,
            )
        )

        checks["duplicate_chunk_index_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_chunk(
                    c,
                    chunk_id=(
                        "11111111-1111-5111-"
                        "8111-111111111111"
                    ),
                ),
            )
        )

        checks["invalid_page_number_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_chunk(
                    c,
                    chunk_id=(
                        "11111111-1111-5111-"
                        "8111-111111111111"
                    ),
                    chunk_index=1,
                    page_number=0,
                ),
            )
        )

        checks["invalid_json_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_event(
                    c,
                    details="invalid json",
                ),
            )
        )

        checks["nonobject_json_rejected"] = (
            constraint_rejected(
                database,
                lambda c: insert_event(
                    c,
                    details="[]",
                ),
            )
        )

        reopened = RegistryDatabase(
            db_path=database.db_path
        )

        checks["persistent_document"] = (
            count_rows(reopened, "documents") == 1
        )

        checks["persistent_chunk"] = (
            count_rows(
                reopened,
                "document_chunks",
            ) == 1
        )

        checks["persistent_event"] = (
            count_rows(
                reopened,
                "document_events",
            ) == 1
        )

        reopened_manager = RegistryMigrationManager(
            database=reopened
        )

        checks["persistent_schema_version"] = (
            reopened_manager.current_version() == 1
        )

        checks["database_integrity"] = (
            reopened.integrity_check()
        )

        # Verify cascading deletion.

        with reopened.transaction() as connection:

            connection.execute(
                """
                DELETE FROM documents
                WHERE document_id = ?
                """,
                (DOCUMENT_ID,),
            )

        checks["cascade_delete_chunks"] = (
            count_rows(
                reopened,
                "document_chunks",
            ) == 0
        )

        checks["cascade_delete_events"] = (
            count_rows(
                reopened,
                "document_events",
            ) == 0
        )

        checks["no_foreign_key_violations"] = (
            reopened_manager.validate_schema()[
                "foreign_key_violations"
            ] == 0
        )

        # Reject unsupported future versions.

        future_db = RegistryDatabase(
            db_path=root / "future.sqlite3"
        )

        future_db.initialize()

        with future_db.transaction() as connection:

            connection.execute(
                "PRAGMA user_version=999"
            )

        future_manager = RegistryMigrationManager(
            database=future_db
        )

        checks["future_version_rejected"] = (
            schema_rejected(
                future_manager.migrate
            )
        )

        checks["future_version_preserved"] = (
            future_manager.current_version() == 999
        )

        # Reject unknown unversioned schemas.

        unknown_db = RegistryDatabase(
            db_path=root / "unknown.sqlite3"
        )

        unknown_db.initialize()

        with unknown_db.transaction() as connection:

            connection.execute(
                """
                CREATE TABLE unrelated_data (
                    id INTEGER PRIMARY KEY
                )
                """
            )

        unknown_manager = RegistryMigrationManager(
            database=unknown_db
        )

        checks["unknown_schema_rejected"] = (
            schema_rejected(
                unknown_manager.migrate
            )
        )

        checks["unknown_schema_preserved"] = (
            unknown_db.database_info()["tables"]
            == ["unrelated_data"]
        )

        # Detect missing schema components.

        damaged_db = RegistryDatabase(
            db_path=root / "damaged.sqlite3"
        )

        damaged_manager = RegistryMigrationManager(
            database=damaged_db
        )

        damaged_manager.migrate()

        with damaged_db.transaction() as connection:

            connection.execute(
                "DROP INDEX idx_documents_status"
            )

        checks["missing_index_detected"] = (
            schema_rejected(
                damaged_manager.validate_schema
            )
        )

    print("REGISTRY SCHEMA EXPERIMENT")

    print("=" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:5} | {name}")

    report = {
        "sqlite_version": sqlite3.sqlite_version,
        "schema_version": 1,
        "checks": checks,
        "passed": all(checks.values()),
        "production_database_modified": False,
    }

    output = Path(
        "data/evaluation/"
        "registry_schema_experiment.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(
        f"\nPassed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print("Report saved to:", output)

    if not report["passed"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
