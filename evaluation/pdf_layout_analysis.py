
import argparse
import json
from pathlib import Path
from time import perf_counter

import pymupdf


def extract_text(
    page: pymupdf.Page,
    strategy: str,
) -> str:

    if strategy == "sorted":
        return page.get_text(
            "text",
            sort=True,
        )

    if strategy == "original":
        return page.get_text(
            "text",
            sort=False,
        )

    if strategy == "blocks":

        blocks = page.get_text(
            "blocks",
            sort=False,
        )

        return "\n".join(
            block[4].strip()
            for block in blocks
            if block[6] == 0
            and block[4].strip()
        )

    raise ValueError(
        f"Unknown extraction strategy: {strategy}"
    )


def analyze_pdf(
    pdf_path: Path,
    output_dir: Path,
) -> None:

    strategies = [
        "sorted",
        "original",
        "blocks",
    ]

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "filename": pdf_path.name,
        "strategies": {},
    }

    with pymupdf.open(str(pdf_path)) as document:

        report["total_pages"] = document.page_count

        for strategy in strategies:

            start_time = perf_counter()

            extracted_pages = []

            for page_number, page in enumerate(
                document,
                start=1,
            ):

                text = extract_text(
                    page,
                    strategy,
                )

                extracted_pages.append({
                    "page_number": page_number,
                    "text": text,
                    "characters": len(text),
                    "words": len(text.split()),
                    "lines": len(text.splitlines()),
                })

            duration = perf_counter() - start_time

            report["strategies"][strategy] = {
                "total_characters": sum(
                    page["characters"]
                    for page in extracted_pages
                ),
                "total_words": sum(
                    page["words"]
                    for page in extracted_pages
                ),
                "total_lines": sum(
                    page["lines"]
                    for page in extracted_pages
                ),
                "empty_pages": sum(
                    not page["text"].strip()
                    for page in extracted_pages
                ),
                "extraction_time_seconds": round(
                    duration,
                    4,
                ),
                "pages": [
                    {
                        key: value
                        for key, value in page.items()
                        if key != "text"
                    }
                    for page in extracted_pages
                ],
            }

            output_file = (
                output_dir / f"{strategy}.txt"
            )

            with output_file.open(
                "w",
                encoding="utf-8",
            ) as file:

                for page in extracted_pages:

                    file.write(
                        f"\n{'=' * 60}\n"
                    )

                    file.write(
                        f"PAGE {page['page_number']}\n"
                    )

                    file.write(
                        f"{'=' * 60}\n\n"
                    )

                    file.write(page["text"])

                    file.write("\n")

    report_path = output_dir / "report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    print(
        f"\nResults saved to: "
        f"{output_dir.resolve()}"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Compare PDF text extraction strategies"
        )
    )

    parser.add_argument(
        "--pdf",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/layout_analysis"),
    )

    args = parser.parse_args()

    analyze_pdf(
        pdf_path=args.pdf,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
