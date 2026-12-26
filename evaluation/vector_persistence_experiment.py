
import argparse
import hashlib
import json

from pathlib import Path
from time import perf_counter

import numpy as np

from qdrant_client import models

from backend.services.qdrant_service import (
    get_qdrant_service,
)


def canonical_json(value) -> bytes:

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256(value: bytes) -> str:

    return hashlib.sha256(value).hexdigest()


def capture_snapshot(document_id: str) -> dict:

    service = get_qdrant_service()

    if not service.health_check():
        raise RuntimeError(
            "Qdrant is unavailable."
        )

    service.ensure_collection()

    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(
                    value=document_id
                ),
            )
        ]
    )

    count_before = service.client.count(
        collection_name=service.collection_name,
        count_filter=document_filter,
        exact=True,
    ).count

    if count_before == 0:
        raise RuntimeError(
            "No points found for this document."
        )

    points = []

    offset = None

    seen_ids = set()

    seen_offsets = set()

    pages_fetched = 0

    start = perf_counter()

    while True:

        records, next_offset = service.client.scroll(
            collection_name=service.collection_name,
            scroll_filter=document_filter,
            limit=10,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )

        pages_fetched += 1

        for record in records:

            point_id = str(record.id)

            if point_id in seen_ids:
                raise RuntimeError(
                    f"Duplicate point ID: {point_id}"
                )

            seen_ids.add(point_id)

            if record.payload is None:
                raise RuntimeError(
                    f"Missing payload: {point_id}"
                )

            if (
                record.payload.get("document_id")
                != document_id
            ):
                raise RuntimeError(
                    "Unexpected document identity."
                )

            if (
                record.payload.get("chunk_id")
                != point_id
            ):
                raise RuntimeError(
                    "Point and payload ID mismatch."
                )

            if not isinstance(record.vector, list):
                raise RuntimeError(
                    f"Missing dense vector: {point_id}"
                )

            vector = np.asarray(
                record.vector,
                dtype=np.float32,
            )

            if vector.shape != (service.dimensions,):
                raise RuntimeError(
                    "Incorrect vector dimensions."
                )

            if not np.isfinite(vector).all():
                raise RuntimeError(
                    "Non-finite stored vector."
                )

            norm = float(np.linalg.norm(vector))

            if not np.isclose(
                norm,
                1.0,
                atol=1e-5,
                rtol=0,
            ):
                raise RuntimeError(
                    "Stored vector is not normalized."
                )

            points.append({
                "id": point_id,
                "payload": record.payload,
                "vector": vector.tolist(),
                "vector_norm": norm,
                "payload_sha256": sha256(
                    canonical_json(record.payload)
                ),
                "vector_sha256": sha256(
                    vector.astype("<f4").tobytes()
                ),
            })

        if next_offset is None:
            break

        offset_key = str(next_offset)

        if offset_key in seen_offsets:
            raise RuntimeError(
                "Repeated pagination offset."
            )

        seen_offsets.add(offset_key)

        offset = next_offset

    elapsed = perf_counter() - start

    count_after = service.client.count(
        collection_name=service.collection_name,
        count_filter=document_filter,
        exact=True,
    ).count

    if not (
        count_before
        == count_after
        == len(points)
    ):
        raise RuntimeError(
            "Point count changed or scroll "
            "did not retrieve all points."
        )

    points.sort(key=lambda point: point["id"])

    stats = service.collection_stats()

    snapshot = {
        "collection_name": service.collection_name,
        "document_id": document_id,
        "point_count": len(points),
        "dimensions": service.dimensions,
        "collection_metadata": stats["metadata"],
        "pagination_requests": pages_fetched,
        "scroll_seconds": round(elapsed, 6),
        "points": points,
        "snapshot_sha256": sha256(
            canonical_json(points)
        ),
    }

    return snapshot


def compare_snapshots(
    baseline: dict,
    current: dict,
    require_exact: bool=False,
) -> dict:

    old_points = {
        point["id"]: point
        for point in baseline["points"]
    }

    new_points = {
        point["id"]: point
        for point in current["points"]
    }

    common_ids = (
        set(old_points) & set(new_points)
    )

    max_absolute_difference = 0.0

    cosine_similarities = []

    payloads_equal = True

    vectors_close = True

    vector_checksums_equal = True

    for point_id in sorted(common_ids):

        old = old_points[point_id]

        new = new_points[point_id]

        if old["payload"] != new["payload"]:
            payloads_equal = False

        old_vector = np.asarray(
            old["vector"],
            dtype=np.float32,
        )

        new_vector = np.asarray(
            new["vector"],
            dtype=np.float32,
        )

        difference = float(
            np.max(
                np.abs(old_vector - new_vector)
            )
        )

        max_absolute_difference = max(
            max_absolute_difference,
            difference,
        )

        cosine = float(
            np.dot(old_vector, new_vector)
            / (
                np.linalg.norm(old_vector)
                * np.linalg.norm(new_vector)
            )
        )

        cosine_similarities.append(cosine)

        if not np.allclose(
            old_vector,
            new_vector,
            atol=1e-6,
            rtol=1e-5,
        ):
            vectors_close = False

        if (
            old["vector_sha256"]
            != new["vector_sha256"]
        ):
            vector_checksums_equal = False

    checks = {
        "same_collection": (
            baseline["collection_name"]
            == current["collection_name"]
        ),
        "same_document": (
            baseline["document_id"]
            == current["document_id"]
        ),
        "same_collection_metadata": (
            baseline["collection_metadata"]
            == current["collection_metadata"]
        ),
        "same_point_count": (
            baseline["point_count"]
            == current["point_count"]
        ),
        "same_point_ids": (
            set(old_points) == set(new_points)
        ),
        "all_payloads_preserved": payloads_equal,
        "all_vectors_numerically_equivalent": (
            vectors_close
        ),
        "cosine_similarity_preserved": (
            bool(cosine_similarities)
            and all(
                abs(value - 1.0) <= 1e-5
                for value in cosine_similarities
            )
        ),
    }

    if require_exact:

        checks["exact_vector_checksums"] = (
            vector_checksums_equal
        )

        checks["exact_snapshot_checksum"] = (
            baseline["snapshot_sha256"]
            == current["snapshot_sha256"]
        )

    return {
        "checks": checks,
        "compared_points": len(common_ids),
        "maximum_absolute_difference": (
            max_absolute_difference
        ),
        "minimum_cosine_similarity": (
            min(cosine_similarities)
            if cosine_similarities
            else None
        ),
        "exact_vector_checksums_equal": (
            vector_checksums_equal
        ),
        "exact_snapshot_checksum_equal": (
            baseline["snapshot_sha256"]
            == current["snapshot_sha256"]
        ),
        "missing_ids": sorted(
            set(old_points) - set(new_points)
        ),
        "unexpected_ids": sorted(
            set(new_points) - set(old_points)
        ),
        "passed": all(checks.values()),
    }


def save_json(path: str, data: dict) -> None:

    output = Path(path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--document-id",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--baseline",
        default=None,
    )

    parser.add_argument(
        "--require-exact",
        action="store_true",
    )

    args = parser.parse_args()

    if args.require_exact and not args.baseline:
        parser.error(
            "--require-exact requires --baseline"
        )

    if args.baseline and (
        Path(args.baseline).resolve()
        == Path(args.output).resolve()
    ):
        parser.error(
            "Baseline and output must differ."
        )

    print("VECTOR PERSISTENCE EXPERIMENT")
    print("=" * 65)

    snapshot = capture_snapshot(
        args.document_id
    )

    save_json(args.output, snapshot)

    print("Collection:", snapshot["collection_name"])
    print("Document ID:", snapshot["document_id"])
    print("Points:", snapshot["point_count"])
    print("Dimensions:", snapshot["dimensions"])

    print(
        "Pagination requests:",
        snapshot["pagination_requests"],
    )

    print(
        "Scroll seconds:",
        snapshot["scroll_seconds"],
    )

    print(
        "Snapshot SHA256:",
        snapshot["snapshot_sha256"],
    )

    print("Snapshot saved to:", args.output)

    if args.baseline:

        baseline = json.loads(
            Path(args.baseline).read_text(
                encoding="utf-8"
            )
        )

        report = compare_snapshots(
            baseline,
            snapshot,
            require_exact=args.require_exact,
        )

        print("\nCOMPARISON RESULTS")
        print("=" * 65)

        for name, passed in report["checks"].items():

            status = "PASS" if passed else "FAIL"

            print(f"{status:5} | {name}")

        print(
            "\nCompared points:",
            report["compared_points"],
        )

        print(
            "Maximum absolute difference:",
            report["maximum_absolute_difference"],
        )

        print(
            "Minimum cosine similarity:",
            report["minimum_cosine_similarity"],
        )

        print(
            "Exact vector checksums equal:",
            report["exact_vector_checksums_equal"],
        )

        print(
            "Exact snapshot checksum equal:",
            report["exact_snapshot_checksum_equal"],
        )

        checks = report["checks"]

        print(
            f"Passed: "
            f"{sum(checks.values())}/{len(checks)}"
        )

        report_path = str(
            Path(args.output).with_suffix(
                ".comparison.json"
            )
        )

        save_json(report_path, report)

        print("Comparison saved to:", report_path)

        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
