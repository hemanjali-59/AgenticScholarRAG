
import argparse
import gc
import json
import platform
import statistics
import threading

from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from backend.core.config import settings

from backend.ingestion.pipeline import (
    DocumentIngestionPipeline,
)

from backend.services.embedding_service import (
    EmbeddingService,
)

MIB = 1024 ** 2
MIN_AVAILABLE_RAM_MIB = 1500


class MemoryMonitor:
    """Sample process RSS during an inference workload."""

    def __init__(self, interval=0.02):
        self.process = psutil.Process()
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.baseline = 0
        self.peak = 0

    def _sample(self):
        rss = self.process.memory_info().rss
        self.peak = max(self.peak, rss)

    def _monitor(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self._monitor,
            daemon=True,
        )

        self.thread.start()

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()
        self.thread.join()
        self._sample()

    @property
    def baseline_mb(self):
        return self.baseline / MIB

    @property
    def peak_mb(self):
        return self.peak / MIB

    @property
    def increase_mb(self):
        return (self.peak - self.baseline) / MIB


def percentile(values, p):
    return float(np.percentile(values, p))


def create_workload(service, texts, name):
    token_counts = [
        service.tokenizer.count_tokens(
            text,
            add_special_tokens=True,
        )
        for text in texts
    ]

    return {
        "name": name,
        "texts": texts,
        "token_counts": token_counts,
        "total_tokens": sum(token_counts),
    }


def estimate_padding(token_counts, batch_size):
    # Sentence Transformers groups inputs by length.
    # Token-length sorting is an approximation of
    # its internal batching behavior.

    ordered = sorted(
        token_counts,
        reverse=True,
    )

    padded_tokens = 0

    for start in range(
        0,
        len(ordered),
        batch_size,
    ):
        batch = ordered[start:start + batch_size]

        padded_tokens += max(batch) * len(batch)

    actual_tokens = sum(token_counts)

    padding_tokens = padded_tokens - actual_tokens

    return {
        "actual_tokens": actual_tokens,
        "estimated_padded_tokens": padded_tokens,
        "estimated_padding_tokens": padding_tokens,
        "estimated_padding_percentage": round(
            100 * padding_tokens / padded_tokens,
            4,
        ),
    }


def benchmark_workload(
    service,
    workload,
    batch_sizes,
    repeats,
):
    texts = workload["texts"]
    token_counts = workload["token_counts"]

    print("\n" + "=" * 70)
    print("WORKLOAD:", workload["name"])
    print("=" * 70)

    print("Documents:", len(texts))
    print("Total tokens:", sum(token_counts))
    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))
    print(
        "Mean tokens:",
        round(statistics.mean(token_counts), 2),
    )
    
    available_ram = (
        psutil.virtual_memory().available / MIB
    )

    if available_ram < MIN_AVAILABLE_RAM_MIB:
        reason = (
            "Insufficient available memory before "
            "reference embedding generation: "
            f"{available_ram:.2f} MiB"
        )

        print("Skipping workload:", reason)

        return {
            "workload": workload["name"],
            "document_count": len(texts),
            "token_counts": token_counts,
            "results": [],
            "fastest_consistent_batch_size": None,
            "status": "skipped",
            "reason": reason,
        }

    # Establish a numerical reference using batch size 1.
    service.batch_size = 1

    reference = service.embed_documents(texts)

    results = []

    for batch_size in batch_sizes:
        service.batch_size = batch_size

        gc.collect()

        available_ram = (
            psutil.virtual_memory().available / MIB
        )

        if available_ram < MIN_AVAILABLE_RAM_MIB:
            print(
                f"Skipping batch size {batch_size}: "
                f"available RAM is only "
                f"{available_ram:.2f} MiB"
            )
            break

        print(f"\nBatch size: {batch_size}")

        # Warm up this batch configuration.
        service.embed_documents(
            texts[:batch_size]
        )

        durations = []
        peaks = []
        increases = []
        max_differences = []
        minimum_similarities = []

        for repeat in range(repeats):
            with MemoryMonitor() as memory:
                start = perf_counter()

                embeddings = service.embed_documents(
                    texts
                )

                elapsed = perf_counter() - start

            durations.append(elapsed)
            peaks.append(memory.peak_mb)
            increases.append(memory.increase_mb)

            difference = np.max(
                np.abs(embeddings - reference)
            )

            similarities = np.sum(
                embeddings * reference,
                axis=1,
            )

            max_differences.append(
                float(difference)
            )

            minimum_similarities.append(
                float(np.min(similarities))
            )

            print(
                f"  Run {repeat + 1}/{repeats}: "
                f"{elapsed:.4f}s | "
                f"Peak RSS: {memory.peak_mb:.2f} MiB"
            )

            del embeddings

        mean_duration = statistics.mean(durations)

        max_difference = max(max_differences)

        min_similarity = min(
            minimum_similarities
        )

        consistent = bool(
            max_difference <= 1e-4
            and min_similarity >= 0.9999
        )

        result = {
            "batch_size": batch_size,
            "documents": len(texts),
            "total_tokens": sum(token_counts),
            "repeats": repeats,
            "mean_seconds": mean_duration,
            "median_seconds": statistics.median(
                durations
            ),
            "p95_seconds": percentile(
                durations,
                95,
            ),
            "documents_per_second": (
                len(texts) / mean_duration
            ),
            "tokens_per_second": (
                sum(token_counts) / mean_duration
            ),
            "sampled_peak_rss_mib": max(peaks),
            "sampled_peak_rss_increase_mib": max(
                increases
            ),
            "maximum_absolute_difference": (
                max_difference
            ),
            "minimum_reference_similarity": (
                min_similarity
            ),
            "numerically_consistent": consistent,
            "padding": estimate_padding(
                token_counts,
                batch_size,
            ),
            "raw_durations_seconds": durations,
        }

        results.append(result)

        print(
            "  Documents/sec:",
            round(
                result["documents_per_second"],
                2,
            ),
        )

        print(
            "  Tokens/sec:",
            round(
                result["tokens_per_second"],
                2,
            ),
        )

        print(
            "  Numerical consistency:",
            consistent,
        )

    valid_results = [
        result
        for result in results
        if result["numerically_consistent"]
    ]

    best = (
        max(
            valid_results,
            key=lambda item: item[
                "documents_per_second"
            ],
        )
        if valid_results
        else None
    )

    print("\nBENCHMARK SUMMARY")
    print("-" * 70)

    print(
        f"{'Batch':>6}"
        f"{'Mean(s)':>12}"
        f"{'Docs/s':>12}"
        f"{'Tokens/s':>12}"
        f"{'RSS(MiB)':>12}"
        f"{'Stable':>10}"
    )

    for result in results:
        print(
            f"{result['batch_size']:>6}"
            f"{result['mean_seconds']:>12.4f}"
            f"{result['documents_per_second']:>12.2f}"
            f"{result['tokens_per_second']:>12.2f}"
            f"{result['sampled_peak_rss_mib']:>12.2f}"
            f"{str(result['numerically_consistent']):>10}"
        )

    if best:
        print(
            "\nFastest consistent batch size:",
            best["batch_size"],
        )

    return {
        "workload": workload["name"],
        "document_count": len(texts),
        "token_counts": token_counts,
        "results": results,
        "fastest_consistent_batch_size": (
            best["batch_size"]
            if best
            else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        required=True,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16],
    )

    parser.add_argument(
        "--output",
        default=(
            "data/evaluation/"
            "embedding_batch_benchmark.json"
        ),
    )

    args = parser.parse_args()
    
    available_ram = (
        psutil.virtual_memory().available / MIB
    )

    if available_ram < MIN_AVAILABLE_RAM_MIB:
        parser.exit(
            status=1,
            message=(
                "Benchmark aborted: insufficient "
                "available system memory.\n"
                f"Available: {available_ram:.2f} MiB\n"
                f"Required: {MIN_AVAILABLE_RAM_MIB} MiB\n"
                "Close unnecessary applications "
                "and retry.\n"
            ),
        )

    if args.repeats <= 0:
        parser.error(
            "--repeats must be positive"
        )

    if any(
        size <= 0
        for size in args.batch_sizes
    ):
        parser.error(
            "Batch sizes must be positive"
        )

    torch.set_num_threads(
        settings.embedding_torch_threads
    )

    torch.set_num_interop_threads(2)

    print("SYSTEM INFORMATION")
    print("-" * 70)

    print("Platform:", platform.platform())
    print("Processor:", platform.processor())
    print("PyTorch:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())
    print(
        "Interop threads:",
        torch.get_num_interop_threads(),
    )

    print(
        "Total RAM MiB:",
        round(
            psutil.virtual_memory().total / MIB,
            2,
        ),
    )

    print(
        "Available RAM MiB:",
        round(
            psutil.virtual_memory().available / MIB,
            2,
        ),
    )

    print("\nINGESTING RESEARCH PDF")
    print("-" * 70)

    pipeline = DocumentIngestionPipeline()

    ingestion = pipeline.ingest(args.pdf)

    academic_texts = [
        chunk.text
        for chunk in ingestion.chunks
    ]

    print("Document:", ingestion.metadata.filename)
    print("Pages:", ingestion.metadata.total_pages)
    print("Chunks:", len(academic_texts))

    service = EmbeddingService(batch_size=1)

    print("\nFIRST MODEL INFERENCE")
    print("-" * 70)

    with MemoryMonitor() as memory:
        start = perf_counter()

        service.warmup()

        first_inference_seconds = (
            perf_counter() - start
        )

    print(
        "First inference including model loading:",
        round(first_inference_seconds, 4),
        "seconds",
    )

    print(
        "Sampled peak RSS:",
        round(memory.peak_mb, 2),
        "MiB",
    )

    # Controlled sequence-length workloads.
    short_texts = [
        "machine " * 32
        for _ in range(32)
    ]

    medium_texts = [
        "machine " * 128
        for _ in range(32)
    ]

    long_texts = [
        "machine " * 448
        for _ in range(32)
    ]

    workloads = [
        create_workload(
            service,
            short_texts,
            "synthetic_short",
        ),
        create_workload(
            service,
            medium_texts,
            "synthetic_medium",
        ),
        create_workload(
            service,
            long_texts,
            "synthetic_long",
        ),
        create_workload(
            service,
            academic_texts,
            "academic_pdf",
        ),
    ]

    report = {
        "model": service.model_info(),
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "interop_threads": (
                torch.get_num_interop_threads()
            ),
            "total_ram_mib": (
                psutil.virtual_memory().total / MIB
            ),
        },
        "document": {
            "filename": ingestion.metadata.filename,
            "document_id": (
                ingestion.metadata.document_id
            ),
            "pages": ingestion.metadata.total_pages,
            "chunks": len(academic_texts),
        },
        "first_inference_seconds": (
            first_inference_seconds
        ),
        "first_inference_peak_rss_mib": (
            memory.peak_mb
        ),
        "workloads": [],
    }

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for workload in workloads:
        result = benchmark_workload(
            service,
            workload,
            args.batch_sizes,
            args.repeats,
        )

        report["workloads"].append(result)

        # Preserve completed benchmark results.
        output.write_text(
            json.dumps(
                report,
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\nFINAL BATCH SIZE COMPARISON")
    print("-" * 70)

    for result in report["workloads"]:
        print(
            result["workload"],
            "->",
            result[
                "fastest_consistent_batch_size"
            ],
        )

    print("\nReport saved to:", output)
    
    incomplete_workloads = [
        result["workload"]
        for result in report["workloads"]
        if (
            len(result["results"])
            != len(args.batch_sizes)
            or not all(
                item["numerically_consistent"]
                for item in result["results"]
            )
        )
    ]

    if incomplete_workloads:
        print(
            "\nBenchmark incomplete:",
            ", ".join(incomplete_workloads),
        )

        raise SystemExit(1)

    print("\nAll benchmark configurations completed.")


if __name__ == "__main__":
    main()
