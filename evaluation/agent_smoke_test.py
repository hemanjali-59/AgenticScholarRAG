
import json

from pathlib import Path

from backend.agent.workflow import get_scholar_agent

TEST_CASES = [
    {
        "question": (
            "What machine learning algorithms "
            "are used in the proposed system?"
        ),
        "expected_status": "answered",
    },
    {
        "question": (
            "How does the proposed system "
            "address class imbalance?"
        ),
        "expected_status": "answered",
    },
    {
        "question": (
            "What was the population of Japan in 1850?"
        ),
        "expected_status": "insufficient_evidence",
    },
    {
        "question": (
            "How are nutrient-level recommendations generated?"
        ),
        "expected_status": "answered",
    },
    {
        "question": (
            "What future work is proposed?"
        ),
        "expected_status": "answered",
    },
]


def main():

    agent = get_scholar_agent()

    results = []

    for index, case in enumerate(TEST_CASES, start=1):

        print("\n" + "=" * 70)
        print(f"TEST {index}/{len(TEST_CASES)}")
        print(case["question"])

        try:

            response = agent.ask(case["question"])

            passed = (
                response.status == case["expected_status"]
            )

            if case["expected_status"] == "answered":

                passed = (
                    passed
                    and response.citation_ids_valid
                    and bool(response.citations)
                )

            else:

                passed = (
                    passed
                    and not response.citations
                )

            record = {
                "expected_status": case["expected_status"],
                "passed": passed,
                **response.model_dump(mode="json"),
            }

            print("Status:", response.status)
            print("Answer:", response.answer)
            print("Citations:", len(response.citations))
            print("Attempts:", response.retrieval_attempts)
            print(
                "Latency:",
                round(response.elapsed_ms / 1000, 2),
                "seconds",
            )

            for citation in response.citations:

                print(
                    f"[{citation.citation_id}]",
                    citation.filename,
                    "Page",
                    citation.page_number,
                    citation.section_title,
                )

            print("Result:", "PASS" if passed else "FAIL")

        except Exception as error:

            record = {
                "question": case["question"],
                "expected_status": case["expected_status"],
                "passed": False,
                "error": str(error),
            }

            print("ERROR:", error)

        results.append(record)

    passed_count = sum(
        result["passed"] for result in results
    )

    report = {
        "total_tests": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "results": results,
    }

    output = Path(
        "data/evaluation/agent_smoke_test.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(f"PASSED: {passed_count}/{len(results)}")
    print("Report:", output)

    if passed_count != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
