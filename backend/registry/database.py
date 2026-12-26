
import logging
import sqlite3

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from backend.core.config import BASE_DIR, settings

from backend.registry.exceptions import (
    RegistryConfigurationError,
    RegistryConnectionError,
    RegistryInitializationError,
    RegistryIntegrityError,
    RegistryTransactionError,
)

logger = logging.getLogger(__name__)


class RegistryDatabase:

    SUPPORTED_JOURNAL_MODES = {
        "WAL",
        "DELETE",
    }

    SUPPORTED_SYNCHRONOUS_MODES = {
        "NORMAL",
        "FULL",
        "EXTRA",
    }

    def __init__(
        self,
        db_path: str | Path | None=None,
        busy_timeout_ms: int | None=None,
        journal_mode: str | None=None,
        synchronous: str | None=None,
    ):

        configured_path = (
            settings.registry_db_path
            if db_path is None
            else db_path
        )

        if not str(configured_path).strip():

            raise RegistryConfigurationError(
                "Database path must not be empty."
            )

        if str(configured_path) == ":memory:":

            raise RegistryConfigurationError(
                "The document registry requires "
                "persistent file storage."
            )

        path = Path(configured_path).expanduser()

        if not path.is_absolute():

            path = BASE_DIR / path

        self.db_path = path.resolve()

        self.busy_timeout_ms = (
            settings.registry_busy_timeout_ms
            if busy_timeout_ms is None
            else busy_timeout_ms
        )

        self.journal_mode = (
            settings.registry_journal_mode
            if journal_mode is None
            else journal_mode
        ).upper()

        self.synchronous = (
            settings.registry_synchronous
            if synchronous is None
            else synchronous
        ).upper()

        self._validate_configuration()

    def _validate_configuration(self):

        if (
            type(self.busy_timeout_ms) is not int
            or self.busy_timeout_ms <= 0
        ):

            raise RegistryConfigurationError(
                "Busy timeout must be a positive integer."
            )

        if (
            self.journal_mode
            not in self.SUPPORTED_JOURNAL_MODES
        ):

            raise RegistryConfigurationError(
                f"Unsupported journal mode: "
                f"{self.journal_mode}"
            )

        if (
            self.synchronous
            not in self.SUPPORTED_SYNCHRONOUS_MODES
        ):

            raise RegistryConfigurationError(
                f"Unsupported synchronous mode: "
                f"{self.synchronous}"
            )

        if self.db_path.is_dir():

            raise RegistryConfigurationError(
                "Database path points to a directory."
            )

    def _connect(self) -> sqlite3.Connection:

        connection = None

        try:

            self.db_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            connection = sqlite3.connect(
                str(self.db_path),
                timeout=self.busy_timeout_ms / 1000,
                isolation_level=None,
            )

            connection.row_factory = sqlite3.Row

            connection.execute(
                f"PRAGMA busy_timeout="
                f"{self.busy_timeout_ms}"
            )

            connection.execute(
                "PRAGMA foreign_keys=ON"
            )

            connection.execute(
                f"PRAGMA synchronous="
                f"{self.synchronous}"
            )

            return connection

        except (sqlite3.Error, OSError) as exc:

            if connection is not None:

                connection.close()

            raise RegistryConnectionError(
                f"Could not connect to registry: "
                f"{self.db_path}"
            ) from exc

    @contextmanager
    def connection(
        self,
    ) -> Iterator[sqlite3.Connection]:

        connection = self._connect()

        try:

            yield connection

        finally:

            connection.close()

    @contextmanager
    def transaction(
        self,
        immediate: bool=True,
    ) -> Iterator[sqlite3.Connection]:

        with self.connection() as connection:

            try:

                connection.execute(
                    "BEGIN IMMEDIATE"
                    if immediate
                    else "BEGIN"
                )

                yield connection

                connection.commit()

            except BaseException as exc:

                if connection.in_transaction:

                    try:

                        connection.rollback()

                    except sqlite3.Error:

                        logger.exception(
                            "Registry rollback failed."
                        )

                if isinstance(exc, sqlite3.Error):

                    raise RegistryTransactionError(
                        "Registry transaction failed."
                    ) from exc

                raise

    def initialize(self) -> dict:

        try:

            with self.connection() as connection:

                actual_mode = connection.execute(
                    f"PRAGMA journal_mode="
                    f"{self.journal_mode}"
                ).fetchone()[0].upper()

                if actual_mode != self.journal_mode:

                    raise RegistryInitializationError(
                        "Requested journal mode was "
                        "not enabled."
                    )

            info = self.database_info()

            logger.info(
                "Registry initialized at %s",
                self.db_path,
            )

            return info

        except sqlite3.Error as exc:

            raise RegistryInitializationError(
                "Could not initialize registry."
            ) from exc

    def health_check(self) -> bool:

        if not self.db_path.is_file():

            return False

        try:

            with self.connection() as connection:

                result = connection.execute(
                    "SELECT 1"
                ).fetchone()[0]

                return result == 1

        except (
            RegistryConnectionError,
            sqlite3.Error,
        ):

            logger.exception(
                "Registry health check failed."
            )

            return False

    def integrity_check(self) -> bool:

        if not self.db_path.is_file():

            raise RegistryIntegrityError(
                "Registry database does not exist."
            )

        try:

            with self.connection() as connection:

                results = connection.execute(
                    "PRAGMA integrity_check"
                ).fetchall()

                messages = [
                    row[0]
                    for row in results
                ]

                if messages != ["ok"]:

                    raise RegistryIntegrityError(
                        f"Integrity check failed: "
                        f"{messages}"
                    )

                return True

        except sqlite3.Error as exc:

            raise RegistryIntegrityError(
                "Could not check database integrity."
            ) from exc

    def database_info(self) -> dict:

        if not self.db_path.is_file():

            raise RegistryConnectionError(
                "Registry database does not exist."
            )

        with self.connection() as connection:

            journal_mode = connection.execute(
                "PRAGMA journal_mode"
            ).fetchone()[0]

            synchronous = connection.execute(
                "PRAGMA synchronous"
            ).fetchone()[0]

            foreign_keys = connection.execute(
                "PRAGMA foreign_keys"
            ).fetchone()[0]

            busy_timeout = connection.execute(
                "PRAGMA busy_timeout"
            ).fetchone()[0]

            schema_version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

            page_size = connection.execute(
                "PRAGMA page_size"
            ).fetchone()[0]

            page_count = connection.execute(
                "PRAGMA page_count"
            ).fetchone()[0]

            tables = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            ).fetchall()

            return {
                "database_path": str(self.db_path),
                "sqlite_version": sqlite3.sqlite_version,
                "journal_mode": journal_mode.upper(),
                "synchronous": {
                    0: "OFF",
                    1: "NORMAL",
                    2: "FULL",
                    3: "EXTRA",
                }.get(synchronous, "UNKNOWN"),
                "foreign_keys_enabled": bool(
                    foreign_keys
                ),
                "busy_timeout_ms": busy_timeout,
                "schema_version": schema_version,
                "page_size_bytes": page_size,
                "page_count": page_count,
                "logical_size_bytes": (
                    page_size * page_count
                ),
                "tables": [
                    row["name"]
                    for row in tables
                ],
            }


@lru_cache(maxsize=1)
def get_registry_database() -> RegistryDatabase:

    return RegistryDatabase()
