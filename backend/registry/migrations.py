
import logging

from backend.core.config import settings

from backend.registry.database import (
    RegistryDatabase,
    get_registry_database,
)

from backend.registry.exceptions import (
    RegistrySchemaError,
    RegistryTransactionError,
)

from backend.registry.schema import (
    SCHEMA_VERSION,
    REQUIRED_TABLES,
    REQUIRED_INDEXES,
    MIGRATION_1_STATEMENTS,
)

logger = logging.getLogger(__name__)

MIGRATIONS = {
    1: MIGRATION_1_STATEMENTS,
}


class RegistryMigrationManager:

    def __init__(
        self,
        database: RegistryDatabase | None=None,
        target_version: int | None=None,
    ):

        self.database = (
            database
            if database is not None
            else get_registry_database()
        )

        self.target_version = (
            settings.registry_schema_version
            if target_version is None
            else target_version
        )

        if (
            type(self.target_version) is not int
            or self.target_version <= 0
        ):

            raise RegistrySchemaError(
                "Target schema version must be "
                "a positive integer."
            )

        if self.target_version != SCHEMA_VERSION:

            raise RegistrySchemaError(
                f"Unsupported target schema version: "
                f"{self.target_version}. "
                f"Supported version: {SCHEMA_VERSION}."
            )

    @staticmethod
    def _get_version(connection):

        return connection.execute(
            "PRAGMA user_version"
        ).fetchone()[0]

    @staticmethod
    def _get_tables(connection):

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            """
        ).fetchall()

        return {
            row[0]
            for row in rows
        }

    @staticmethod
    def _get_indexes(connection):

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'index'
              AND name NOT LIKE 'sqlite_%'
            """
        ).fetchall()

        return {
            row[0]
            for row in rows
        }

    def _validate_schema(self, connection):

        current_version = self._get_version(
            connection
        )

        if current_version != self.target_version:

            raise RegistrySchemaError(
                f"Schema version mismatch. "
                f"Expected {self.target_version}, "
                f"received {current_version}."
            )

        tables = self._get_tables(
            connection
        )

        missing_tables = (
            REQUIRED_TABLES - tables
        )

        if missing_tables:

            raise RegistrySchemaError(
                f"Missing registry tables: "
                f"{sorted(missing_tables)}"
            )

        indexes = self._get_indexes(
            connection
        )

        missing_indexes = (
            REQUIRED_INDEXES - indexes
        )

        if missing_indexes:

            raise RegistrySchemaError(
                f"Missing registry indexes: "
                f"{sorted(missing_indexes)}"
            )

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if violations:

            raise RegistrySchemaError(
                "Registry contains foreign key "
                "violations."
            )

        return {
            "schema_version": current_version,
            "tables": sorted(tables),
            "indexes": sorted(indexes),
            "foreign_key_violations": len(
                violations
            ),
            "compatible": True,
        }

    def current_version(self):

        with self.database.connection() as connection:

            return self._get_version(
                connection
            )

    def validate_schema(self):

        with self.database.transaction(
            immediate=False
        ) as connection:

            return self._validate_schema(
                connection
            )

    def migrate(self):

        self.database.initialize()

        applied_versions = []

        try:

            with self.database.transaction() as connection:

                initial_version = self._get_version(
                    connection
                )

                if initial_version > self.target_version:

                    raise RegistrySchemaError(
                        "Database schema is newer than "
                        "the supported application schema."
                    )

                if (
                    initial_version == 0
                    and self._get_tables(connection)
                ):

                    raise RegistrySchemaError(
                        "Unversioned database already "
                        "contains tables. Refusing "
                        "automatic migration."
                    )

                for version in range(
                    initial_version + 1,
                    self.target_version + 1,
                ):

                    statements = MIGRATIONS.get(
                        version
                    )

                    if statements is None:

                        raise RegistrySchemaError(
                            f"Missing migration: {version}"
                        )

                    for statement in statements:

                        connection.execute(
                            statement
                        )

                    connection.execute(
                        f"PRAGMA user_version={version}"
                    )

                    applied_versions.append(
                        version
                    )

                validation = self._validate_schema(
                    connection
                )

        except RegistryTransactionError as exc:

            raise RegistrySchemaError(
                "Registry schema migration failed. "
                "Transaction was rolled back."
            ) from exc

        logger.info(
            "Registry migration completed: %s -> %s",
            initial_version,
            self.target_version,
        )

        return {
            "initial_version": initial_version,
            "current_version": self.target_version,
            "applied_versions": applied_versions,
            "migrated": bool(applied_versions),
            **validation,
        }
