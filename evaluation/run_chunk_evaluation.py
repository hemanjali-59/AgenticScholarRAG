
import argparse
import json

from pathlib import Path
from time import perf_counter

from backend.ingestion.validator import PDFValidator
from backend.ingestion.fingerprint import DocumentFingerprinter
from backend.ingestion.pdf_parser import PDFParser
from backend.ingestion.preprocessor import DocumentPreprocessor
from backend.ingestion.chunker import TokenAwareChunker
from backend.ingestion.chunk_finalizer import ChunkFinalizer

from evaluation.chunk_quality import ChunkQualityEvaluator


def run_evaluation(
    pdf_path: str,
    output_path: str,
    target_tokens: int=384,
    max_tokens: int=448,
    overlap_tokens: int=64,
) -> dict:

    chunker = TokenAwareChunker(
        target_tokens=target_tokens,
        max_tokens=max_tokens,
    )

    finalizer = ChunkFinalizer(
        tokenizer=chunker.tokenizer,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )

    evaluator = ChunkQualityEvaluator(
        tokenizer=chunker.tokenizer,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )

    started = perf_counter()

    path = PDFValidator().validate(pdf_path)

    document_id = DocumentFingerprinter().generate(path)

    parsed = PDFParser().parse(
        path,
        document_id,
    )

    document = DocumentPreprocessor().preprocess(
        parsed
    )

    preprocessing_finished = perf_counter()

    drafts = chunker.chunk(document)

    chunking_finished = perf_counter()

    chunks = finalizer.finalize(drafts)

    finalization_finished = perf_counter()

    repeated_drafts = chunker.chunk(document)

    repeated_chunks = finalizer.finalize(
        repeated_drafts
    )

    report = evaluator.evaluate(
        document=document,
        chunks=chunks,
        repeated_chunks=repeated_chunks,
    )

    report["performance"] = {
        "preprocessing_seconds": round(
            preprocessing_finished - started,
            6,
        ),
        "chunking_seconds": round(
            chunking_finished - preprocessing_finished,
            6,
        ),
        "finalization_seconds": round(
            finalization_finished - chunking_finished,
            6,
        ),
        "total_ingestion_seconds": round(
            finalization_finished - started,
            6,
        ),
    }

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nScholarRAG Chunk Quality Evaluation")
    print("=" * 55)

    for category, values in report.items():

        if isinstance(values, dict):

            print(f"\n{category.upper()}")

            for key, value in values.items():

                print(f"  {key}: {value}")

        else:

            print(f"\n{category}: {values}")

    print(f"\nReport saved to: {output}")

    return report


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Evaluate ScholarRAG chunk quality"
    )

    parser.add_argument(
        "--pdf",
        required=True,
    )

    parser.add_argument(
        "--output",
        default="data/evaluation/chunk_quality.json",
    )

    parser.add_argument(
        "--target",
        type=int,
        default=384,
    )

    parser.add_argument(
        "--maximum",
        type=int,
        default=448,
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=64,
    )

    args = parser.parse_args()

    report = run_evaluation(
        pdf_path=args.pdf,
        output_path=args.output,
        target_tokens=args.target,
        max_tokens=args.maximum,
        overlap_tokens=args.overlap,
    )

    raise SystemExit(
        0 if report["passed"] else 1
    )


if __name__ == "__main__":
    main()
