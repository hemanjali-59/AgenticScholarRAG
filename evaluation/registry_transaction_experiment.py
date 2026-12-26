
import json
import sqlite3

from pathlib import Path
from tempfile import TemporaryDirectory

from backend.registry.database import RegistryDatabase

from backend.registry.exceptions import (
    RegistryTransactionError,
)


def count_rows(database):

    with database.connection() as connection:

        return connection.execute(
            "SELECT COUNT(*) FROM transaction_test"
        ).fetchone()[0]


def main():

    checks = {}

    with TemporaryDirectory() as directory:

        path = (
            Path(directory)
            / "transaction_test.sqlite3"
        )

        database = RegistryDatabase(
            db_path=path
        )

        info = database.initialize()

        checks["database_created"] = (
            path.is_file()
        )

        checks["wal_enabled"] = (
            info["journal_mode"] == "WAL"
        )

        checks["foreign_keys_enabled"] = (
            info["foreign_keys_enabled"]
        )

        checks["full_synchronous"] = (
            info["synchronous"] == "FULL"
        )

        with database.transaction() as connection:

            connection.execute(
                """
                CREATE TABLE transaction_test (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE
                )
                """
            )

        # Successful transaction.

        with database.transaction() as connection:

            connection.execute(
                """
                INSERT INTO transaction_test (name)
                VALUES (?)
                """,
                ("ScholarRAG",),
            )

        checks["successful_commit"] = (
            count_rows(database) == 1
        )

        # Application exception triggers rollback.

        try:

            with database.transaction() as connection:

                connection.execute(
                    """
                    INSERT INTO transaction_test (name)
                    VALUES (?)
                    """,
                    ("Rollback example",),
                )

                raise RuntimeError(
                    "Simulated application failure"
                )

        except RuntimeError:

            checks["application_error_rollback"] = (
                count_rows(database) == 1
            )

        else:

            checks["application_error_rollback"] = False

        # Constraint failure triggers rollback.

        try:

            with database.transaction() as connection:

                connection.execute(
                    """
                    INSERT INTO transaction_test (name)
                    VALUES (?)
                    """,
                    ("Temporary insert",),
                )

                connection.execute(
                    """
                    INSERT INTO transaction_test (name)
                    VALUES (?)
                    """,
                    ("ScholarRAG",),
                )

        except RegistryTransactionError as exc:

            checks["constraint_error_wrapped"] = (
                isinstance(
                    exc.__cause__,
                    sqlite3.IntegrityError,
                )
            )

            checks["constraint_error_rollback"] = (
                count_rows(database) == 1
            )

        else:

            checks["constraint_error_wrapped"] = False

            checks["constraint_error_rollback"] = False

        # Verify persistence with a new manager.

        reopened = RegistryDatabase(
            db_path=path
        )

        checks["persistent_committed_data"] = (
            count_rows(reopened) == 1
        )

        checks["database_health"] = (
            reopened.health_check()
        )

        checks["database_integrity"] = (
            reopened.integrity_check()
        )

        # Verify connection-specific configuration.

        with reopened.connection() as connection:

            checks["foreign_keys_on_new_connection"] = (
                connection.execute(
                    "PRAGMA foreign_keys"
                ).fetchone()[0] == 1
            )

        print("REGISTRY TRANSACTION EXPERIMENT")
        print("=" * 65)

        for name, passed in checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"{status:5} | {name}")

        report = {
            "sqlite_version": sqlite3.sqlite_version,
            "checks": checks,
            "passed": all(checks.values()),
            "production_database_modified": False,
        }

        output = Path(
            "data/evaluation/"
            "registry_transaction_experiment.json"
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
