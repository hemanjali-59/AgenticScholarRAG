
import argparse
import json
import statistics

from pathlib import Path
from time import perf_counter

from qdrant_client import QdrantClient

from backend.core.config import settings

URLS = {
    "localhost": "http://localhost:6333",
    "ipv4": "http://127.0.0.1:6333",
}


def measure(operation):

    start = perf_counter()

    operation()

    return (perf_counter() - start) * 1000


def summarize(samples):

    ordered = sorted(samples)

    p95_index = max(
        0,
        (95 * len(ordered) + 99) // 100 - 1,
    )

    return {
        "requests": len(samples),
        "mean_ms": round(
            statistics.mean(samples), 4
        ),
        "median_ms": round(
            statistics.median(samples), 4
        ),
        "min_ms": round(min(samples), 4),
        "max_ms": round(max(samples), 4),
        "p95_ms": round(
            ordered[p95_index], 4
        ),
        "samples_ms": [
            round(value, 4)
            for value in samples
        ],
    }


def get_operations(client):

    collection = settings.qdrant_collection

    return {
        "list_collections": (
            lambda: client.get_collections()
        ),
        "collection_exists": (
            lambda: client.collection_exists(
                collection_name=collection
            )
        ),
        "collection_info": (
            lambda: client.get_collection(
                collection_name=collection
            )
        ),
        "exact_count": (
            lambda: client.count(
                collection_name=collection,
                exact=True,
            )
        ),
        "scroll_payloads": (
            lambda: client.scroll(
                collection_name=collection,
                limit=10,
                with_payload=True,
                with_vectors=False,
            )
        ),
        "scroll_vectors": (
            lambda: client.scroll(
                collection_name=collection,
                limit=10,
                with_payload=True,
                with_vectors=True,
            )
        ),
    }


def run_benchmark(repeats):

    clients = {}

    try:

        for name, url in URLS.items():

            clients[name] = QdrantClient(
                url=url,
                timeout=30,
                prefer_grpc=False,
            )

        operations = {
            name: get_operations(client)
            for name, client in clients.items()
        }

        samples = {
            name: {
                operation: []
                for operation in operations[name]
            }
            for name in clients
        }

        # Warm up every operation.

        for name in clients:

            for operation in operations[name].values():

                operation()

        # Alternate execution order to reduce
        # systematic ordering effects.

        for repeat in range(repeats):

            order = list(clients)

            if repeat % 2:

                order.reverse()

            for operation_name in operations["ipv4"]:

                for name in order:

                    latency = measure(
                        operations[name][operation_name]
                    )

                    samples[name][operation_name].append(
                        latency
                    )

        results = {
            name: {
                operation: summarize(values)
                for operation, values
                in operation_samples.items()
            }
            for name, operation_samples
            in samples.items()
        }

        comparisons = {}

        for operation in results["localhost"]:

            old = results["localhost"][operation][
                "mean_ms"
            ]

            new = results["ipv4"][operation][
                "mean_ms"
            ]

            comparisons[operation] = {
                "localhost_mean_ms": old,
                "ipv4_mean_ms": new,
                "speedup": round(old / new, 4),
                "latency_reduction_percent": round(
                    (1 - new / old) * 100,
                    4,
                ),
            }

        return {
            "collection": settings.qdrant_collection,
            "repeats": repeats,
            "results": results,
            "comparisons": comparisons,
        }

    finally:

        for client in clients.values():

            client.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--output",
        default=(
            "data/evaluation/"
            "qdrant_latency_benchmark.json"
        ),
    )

    args = parser.parse_args()

    if args.repeats <= 0:

        parser.error(
            "--repeats must be positive"
        )

    report = run_benchmark(args.repeats)

    print("QDRANT LATENCY BENCHMARK")
    print("=" * 75)

    for name, result in report[
        "comparisons"
    ].items():

        print(f"\n{name}")

        print(
            "  localhost:",
            result["localhost_mean_ms"],
            "ms",
        )

        print(
            "  IPv4:",
            result["ipv4_mean_ms"],
            "ms",
        )

        print(
            "  Speedup:",
            result["speedup"],
            "x",
        )

        print(
            "  Reduction:",
            result["latency_reduction_percent"],
            "%",
        )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nReport saved to:", output)


if __name__ == "__main__":
    main()
