from datetime import datetime
from pathlib import Path
import time

from chatbot import (
    REFUSAL_TEXT,
    process_question,
)


REPORT_DIR = Path("evaluation_reports")
REPORT_DIR.mkdir(exist_ok=True)


MISSING_DURATION_TESTS = [
    "Digit-Symbol Substitution Test",
    "Psychomotor Vigilance Test",
    "Penn Trailmaking Test B",
    "Stroop Test",
    "Penn List Learning Test",
    "Penn Conditional Exclusion Test",
    "Penn Reading Assessment",
    "Automatic Balloon Analogue Risk Test",
    "Penn Trailmaking Test A",
]


CASES = [
    {
        "id": "H01",
        "name": (
            "Structured selection plus prose "
            "for each selected test"
        ),
        "question": (
            "Which working-memory tests take more than 5 minutes, "
            "and what does each one measure?"
        ),
        "expected_route": "hybrid",
        "expected_step_types": [
            "structured",
            "rag",
        ],
        "required": [
            ["Abstraction Inhibition and Memory Test"],
            ["Penn N-Back Test"],
            ["Working Memory"],
        ],
        "forbidden": [
            "Effort Discounting Test",
        ],
        "expected_result_tests": [
            "Abstraction Inhibition and Memory Test",
            "Penn N-Back Test",
        ],
    },
    {
        "id": "H02",
        "name": (
            "Structured selected set plus prose "
            "for one named test"
        ),
        "question": (
            "Which Executive Function tests are 5 minutes or longer, "
            "and what does the Penn N-Back Test measure?"
        ),
        "expected_route": "hybrid",
        "expected_step_types": [
            "structured",
            "rag",
        ],
        "required": [
            ["Abstraction Inhibition and Memory Test"],
            ["Penn Continuous Performance Test"],
            ["Go/No-Go Test"],
            ["Penn N-Back Test"],
            ["working memory"],
        ],
        "forbidden": [
            "Effort Discounting Test",
        ],
        "expected_result_tests": [
            "Abstraction Inhibition and Memory Test",
            "Penn Continuous Performance Test",
            "Go/No-Go Test",
            "Penn N-Back Test",
        ],
    },
    {
        "id": "H03",
        "name": (
            "Structured intersection controls "
            "prose enrichment scope"
        ),
        "question": (
            "Which tests longer than 5 minutes are associated with "
            "Working Memory, and what does each test involve?"
        ),
        "expected_route": "hybrid",
        "expected_step_types": [
            "structured",
            "rag",
        ],
        "required": [
            ["Abstraction Inhibition and Memory Test"],
            ["Penn N-Back Test"],
            ["shape", "shapes"],
            ["letter", "letters", "fractal", "fractals"],
        ],
        "forbidden": [
            "Effort Discounting Test",
        ],
        "expected_result_tests": [
            "Abstraction Inhibition and Memory Test",
            "Penn N-Back Test",
        ],
    },
    {
        "id": "H04",
        "name": (
            "Multi-step missing value plus Stroop prose "
            "without duration invention"
        ),
        "question": (
            "Which tests have no duration listed, what does the "
            "Stroop Test measure, and is a duration listed for Stroop?"
        ),
        "expected_route": "hybrid",
        "expected_step_types": [
            "structured",
            "structured",
            "rag",
        ],
        "required": [
            ["Stroop Test"],
            ["interference"],
            [
                "not listed",
                "no duration",
                "does not list",
                "duration is not listed",
            ],
        ],
        "forbidden": [
            "Stroop Test (5 minutes)",
            "Stroop Test 5 minutes",
            "Stroop Test is listed as 5 minutes",
            "Stroop Test takes 5 minutes",
        ],
        "expected_result_tests": MISSING_DURATION_TESTS,
    },
    {
        "id": "H05",
        "name": (
            "Two independent structured operations "
            "remain structured"
        ),
        "question": (
            "Which tests have no duration listed, and how long does "
            "the Stroop Test take?"
        ),
        "expected_route": "structured",
        "expected_step_types": [
            "structured",
            "structured",
        ],
        "required": [
            ["Stroop Test"],
            [
                "not listed",
                "no duration",
                "does not list",
                "duration is not listed",
            ],
        ],
        "forbidden": [
            "Stroop Test (5 minutes)",
            "Stroop Test 5 minutes",
            "Stroop Test is listed as 5 minutes",
            "Stroop Test takes 5 minutes",
        ],
        "expected_result_tests": MISSING_DURATION_TESTS,
    },
    {
        "id": "H06",
        "name": (
            "Structured result set plus independent "
            "global procedure"
        ),
        "question": (
            "Which tests take more than 5 minutes, and how do I "
            "skip a test?"
        ),
        "expected_route": "hybrid",
        "expected_step_types": [
            "structured",
            "rag",
        ],
        "required": [
            ["Abstraction Inhibition and Memory Test"],
            ["Penn N-Back Test"],
            ["Effort Discounting Test"],
            ["Command", "command key", "⌘"],
            ["Ctrl", "Control"],
            [
                "period",
                "⌘ + .",
                "Command + .",
                "Ctrl + .",
                "Control + .",
            ],
        ],
        "forbidden": [],
        "expected_result_tests": [
            "Abstraction Inhibition and Memory Test",
            "Penn N-Back Test",
            "Effort Discounting Test",
        ],
    },
]


def normalize_text(text):
    if text is None:
        return ""

    text = str(text).lower()

    for apostrophe in [
        "'",
        "\u2018",
        "\u2019",
        "\u02bc",
    ]:
        text = text.replace(
            apostrophe,
            "",
        )

    for dash in [
        "-",
        "\u2010",
        "\u2011",
        "\u2012",
        "\u2013",
        "\u2014",
    ]:
        text = text.replace(
            dash,
            " ",
        )

    for punctuation in [
        ",",
        ".",
        ":",
        ";",
        "(",
        ")",
        "[",
        "]",
        "*",
        "#",
        "`",
        "\\",
    ]:
        text = text.replace(
            punctuation,
            " ",
        )

    return " ".join(
        text.split()
    )


def group_matches(text, group):
    normalized = normalize_text(text)

    if isinstance(group, str):
        group = [group]

    return any(
        normalize_text(term)
        in normalized
        for term in group
        if normalize_text(term)
    )


def evaluate_case(case):
    started = time.time()

    trace = process_question(
        case["question"]
    )

    runtime = time.time() - started
    answer = trace["answer"]
    failures = []

    if trace["route"] != case[
        "expected_route"
    ]:
        failures.append(
            "Route mismatch: expected "
            f"{case['expected_route']}, "
            f"got {trace['route']}."
        )

    missing = [
        group
        for group in case["required"]
        if not group_matches(
            answer,
            group,
        )
    ]

    if missing:
        failures.append(
            "Missing required answer content: "
            f"{missing}"
        )

    forbidden_found = [
        value
        for value in case["forbidden"]
        if group_matches(
            answer,
            [value],
        )
    ]

    if forbidden_found:
        failures.append(
            "Forbidden answer content found: "
            f"{forbidden_found}"
        )

    actual_names = set(
        trace.get(
            "result_test_names",
            [],
        )
    )
    expected_names = set(
        case[
            "expected_result_tests"
        ]
    )

    if actual_names != expected_names:
        failures.append(
            "Primary structured result-set mismatch. "
            f"Expected {sorted(expected_names)}, "
            f"got {sorted(actual_names)}."
        )

    planner_plan = trace.get(
        "planner_plan"
    )
    planned_result = trace.get(
        "planned_result"
    )

    if not (
        planner_plan
        and planner_plan.get("use_plan")
    ):
        failures.append(
            "No multi-need execution plan was returned."
        )

    if not planned_result:
        failures.append(
            "No planned execution trace was returned."
        )
    else:
        assessment_trace = planned_result.get(
            "evidence_assessment"
        ) or {}
        final_assessment = assessment_trace.get(
            "final"
        ) or {}

        if not final_assessment:
            failures.append(
                "No final evidence sufficiency assessment was returned."
            )
        elif final_assessment.get(
            "overall_status"
        ) != "sufficient":
            failures.append(
                "Expected sufficient final evidence assessment, got "
                f"{final_assessment.get('overall_status')}."
            )

    if planner_plan:
        actual_step_types = [
            step.get("type")
            for step in planner_plan.get(
                "steps",
                [],
            )
        ]

        if actual_step_types != case[
            "expected_step_types"
        ]:
            failures.append(
                "Plan step-type mismatch. Expected "
                f"{case['expected_step_types']}, "
                f"got {actual_step_types}."
            )

    if answer.strip() == REFUSAL_TEXT.strip():
        failures.append(
            "Compound question returned total refusal."
        )

    passed = not failures

    return {
        "case": case,
        "trace": trace,
        "runtime": runtime,
        "passed": passed,
        "failures": failures,
    }


def format_result(result):
    case = result["case"]
    trace = result["trace"]

    lines = [
        "-" * 80,
        f"{case['id']} - "
        f"{'PASS' if result['passed'] else 'FAIL'}",
        case["name"],
        "",
        f"Runtime: {result['runtime']:.2f} seconds",
        "Question:",
        case["question"],
        "",
        f"Route: {trace['route']}",
        "Primary result test names:",
        repr(
            trace.get(
                "result_test_names",
                [],
            )
        ),
        "",
        "Answer:",
        trace["answer"],
    ]

    planner_plan = trace.get(
        "planner_plan"
    )

    if planner_plan:
        lines.extend(
            [
                "",
                "Planner plan:",
                repr(planner_plan),
            ]
        )

    planned_result = trace.get(
        "planned_result"
    )

    if planned_result:
        lines.extend(
            [
                "",
                "Structured step results:",
                repr(
                    {
                        step_id: {
                            "count": result.get("count"),
                            "return_fields": result.get(
                                "return_fields"
                            ),
                            "projected_records": result.get(
                                "projected_records"
                            ),
                        }
                        for step_id, result in planned_result[
                            "step_results"
                        ].items()
                    }
                ),
                "RAG targets by step:",
                repr(
                    planned_result.get(
                        "rag_targets_by_step",
                        {},
                    )
                ),
                "Evidence assessment:",
                repr(
                    planned_result.get(
                        "evidence_assessment",
                        {},
                    )
                ),
            ]
        )

    if result["failures"]:
        lines.extend(
            [
                "",
                "Failure reason(s):",
            ]
        )

        for failure in result["failures"]:
            lines.append(
                f"- {failure}"
            )

    return "\n".join(lines)


def main():
    run_started = datetime.now()
    results = []

    for case in CASES:
        result = evaluate_case(case)
        results.append(result)

        print(
            format_result(result)
        )
        print()

    passed = sum(
        1
        for result in results
        if result["passed"]
    )

    total = len(results)
    accuracy = (
        100.0 * passed / total
        if total
        else 0.0
    )

    header = [
        "PENNCNB KNOWLEDGE ASSISTANT - PLANNER/HYBRID EVALUATION",
        "",
        f"Run started: {run_started:%Y-%m-%d %H:%M:%S}",
        "",
        "=" * 80,
        "SUMMARY",
        "=" * 80,
        "",
        f"Tests passed: {passed}/{total}",
        f"Accuracy: {accuracy:.1f}%",
        "",
        "=" * 80,
        "DETAILED RESULTS",
        "=" * 80,
        "",
    ]

    report_text = "\n".join(header)
    report_text += "\n\n".join(
        format_result(result)
        for result in results
    )
    report_text += "\n"

    timestamp = run_started.strftime(
        "%Y%m%d_%H%M%S"
    )
    report_path = REPORT_DIR / (
        f"evaluation_hybrid_{timestamp}.txt"
    )

    report_path.write_text(
        report_text,
        encoding="utf-8",
    )

    print("=" * 80)
    print(
        f"Passed: {passed}/{total} "
        f"({accuracy:.1f}%)"
    )
    print(
        f"Report: {report_path}"
    )


if __name__ == "__main__":
    main()
