from datetime import datetime
from pathlib import Path
import time

from chatbot import process_question, retrieve_evidence
from evidence import EvidenceBundle, EvidenceItem
from evidence_assessor import (
    assess_and_refine_evidence,
    assess_execution,
)


REPORT_DIR = Path("evaluation_reports")
REPORT_DIR.mkdir(exist_ok=True)


PIPELINE_CASES = [
    {
        "id": "E01",
        "name": "Known missing structured value is explicit and answerable",
        "question": (
            "Which tests have no duration listed, what does the "
            "Stroop Test measure, and is a duration listed for Stroop?"
        ),
        "expected_overall": "sufficient",
        "required_statuses": {"known_missing", "sufficient"},
        "expected_step_statuses": {
            "S1": "sufficient",
            "S2": "known_missing",
        },
        "required_answer": [
            ["Stroop Test"],
            ["interference"],
            ["not listed", "no duration", "does not list"],
        ],
    },
    {
        "id": "E02",
        "name": "Supported structured plus global procedure is sufficient",
        "question": (
            "Which tests take more than 5 minutes, and how do I skip a test?"
        ),
        "expected_overall": "sufficient",
        "required_statuses": {"sufficient"},
        "required_answer": [
            ["Abstraction Inhibition and Memory Test"],
            ["Penn N-Back Test"],
            ["Effort Discounting Test"],
            ["Command", "command key", "⌘"],
            ["Ctrl", "Control"],
        ],
    },
    {
        "id": "E03",
        "name": "Unsupported named relationship yields partial answer",
        "question": (
            "Which tests take more than 5 minutes, and who created the "
            "Penn N-Back Test?"
        ),
        "expected_overall": "partial",
        "required_statuses": {"sufficient", "insufficient"},
        "required_answer": [
            ["Abstraction Inhibition and Memory Test"],
            ["Penn N-Back Test"],
            ["Effort Discounting Test"],
            [
                "cannot be established",
                "could not establish",
                "do not establish",
                "does not establish",
                "not establish",
                "could not find enough information",
                "not enough information",
                "available PennCNB resources",
                "available resources do not establish",
            ],
        ],
    },
    {
        "id": "E04",
        "name": "Unsupported global relationship yields partial answer",
        "question": (
            "Which tests take more than 5 minutes, and who runs PennCNB?"
        ),
        "expected_overall": "partial",
        "required_statuses": {"sufficient", "insufficient"},
        "required_answer": [
            ["Abstraction Inhibition and Memory Test"],
            ["Penn N-Back Test"],
            ["Effort Discounting Test"],
            [
                "cannot be established",
                "could not establish",
                "do not establish",
                "does not establish",
                "not establish",
                "could not find enough information",
                "not enough information",
                "available PennCNB resources",
                "available resources do not establish",
            ],
        ],
    },
]


def normalize(text):
    return " ".join(str(text or "").lower().split())


def group_matches(text, group):
    normalized = normalize(text)
    return any(
        normalize(term) in normalized
        for term in group
    )


def get_final_assessment(trace):
    planned = trace.get("planned_result") or {}
    assessment_trace = planned.get(
        "evidence_assessment"
    ) or {}
    return assessment_trace.get("final")


def evaluate_pipeline_case(case):
    started = time.time()
    trace = process_question(case["question"])
    runtime = time.time() - started
    failures = []

    assessment = get_final_assessment(trace)

    if not assessment:
        failures.append(
            "No final evidence assessment was returned."
        )
        statuses = set()
    else:
        if assessment.get("overall_status") != case[
            "expected_overall"
        ]:
            failures.append(
                "Evidence status mismatch: expected "
                f"{case['expected_overall']}, got "
                f"{assessment.get('overall_status')}."
            )

        statuses = {
            unit.get("status")
            for unit in assessment.get("units", [])
        }

        missing_statuses = (
            case["required_statuses"] - statuses
        )

        if missing_statuses:
            failures.append(
                "Missing required unit statuses: "
                f"{sorted(missing_statuses)}."
            )

        expected_step_statuses = case.get(
            "expected_step_statuses",
            {},
        )

        if expected_step_statuses:
            actual_by_step = {
                unit.get("step_id"): unit.get("status")
                for unit in assessment.get("units", [])
                if unit.get("step_type") == "structured"
            }

            for step_id, expected_status in (
                expected_step_statuses.items()
            ):
                actual_status = actual_by_step.get(
                    step_id
                )

                if actual_status != expected_status:
                    failures.append(
                        "Structured step status mismatch for "
                        f"{step_id}: expected {expected_status}, "
                        f"got {actual_status}."
                    )

    answer = trace.get("answer", "")

    missing_answer = [
        group
        for group in case["required_answer"]
        if not group_matches(answer, group)
    ]

    if missing_answer:
        failures.append(
            "Missing required answer content: "
            f"{missing_answer}."
        )

    return {
        "case": case,
        "runtime": runtime,
        "trace": trace,
        "assessment": assessment,
        "passed": not failures,
        "failures": failures,
    }


def evaluate_synthetic_conflict():
    """
    Deliberately inject contradictory prose into a test fixture.

    This does NOT modify the production corpus. It checks the authority
    policy in isolation: structured duration=NULL must outrank prose that
    explicitly claims a duration.
    """

    started = time.time()

    plan = {
        "use_plan": True,
        "primary_result_step_id": "S1",
        "steps": [
            {
                "id": "S1",
                "type": "structured",
                "purpose": "Look up the Stroop Test duration",
                "use_conversation_scope": False,
                "query": {
                    "filters": [
                        {
                            "field": "test_name",
                            "operator": "equals",
                            "value": "Stroop Test",
                        }
                    ],
                    "return_fields": [
                        "test_name",
                        "duration_minutes",
                    ],
                    "include_count": False,
                    "distinct": False,
                    "sort": None,
                    "limit": None,
                    "comparison": None,
                },
            },
            {
                "id": "R1",
                "type": "rag",
                "purpose": "Check prose for Stroop duration",
                "rag_request": {
                    "target_mode": "named_tests",
                    "source_step_id": None,
                    "test_names": ["Stroop Test"],
                    "question_template": (
                        "How long does the {test_name} take?"
                    ),
                },
            },
        ],
    }

    bundle = EvidenceBundle(
        question="How long does the Stroop Test take?"
    )
    bundle.result_sets["S1"] = ["Stroop Test"]
    bundle.extend(
        [
            EvidenceItem(
                evidence_id="S1",
                evidence_type="structured",
                source="Explore_Tests_Content.pdf",
                page_start=1,
                page_end=1,
                entity="Stroop Test",
                data={
                    "test_name": "Stroop Test",
                    "domain": "Executive Function",
                    "subdomain": "Interference",
                    "duration_minutes": None,
                },
                need_id="S1",
                purpose="Look up the Stroop Test duration",
                authority="authoritative_structured_catalog",
            ),
            EvidenceItem(
                evidence_id="R1",
                evidence_type="rag",
                source="synthetic_conflict_fixture.txt",
                page_start=1,
                page_end=1,
                entity="Stroop Test",
                text="The Stroop Test takes 5 minutes.",
                need_id="R1",
                purpose="Check prose for Stroop duration",
                authority="supporting_prose",
            ),
        ]
    )

    execution = {
        "bundle": bundle,
        "structured_results": {
            "S1": {
                "records": [
                    {
                        "test_name": "Stroop Test",
                        "domain": "Executive Function",
                        "subdomain": "Interference",
                        "duration_minutes": None,
                        "source": "Explore_Tests_Content.pdf",
                        "page": 1,
                    }
                ],
                "return_fields": [
                    "test_name",
                    "duration_minutes",
                ],
                "count": None,
            }
        },
        "rag_targets_by_step": {
            "R1": [
                {
                    "entity": "Stroop Test",
                    "question": (
                        "How long does the Stroop Test take?"
                    ),
                }
            ]
        },
        "raw_rag_results": [],
    }

    assessment = assess_execution(
        bundle.question,
        plan,
        execution,
        allow_retry=False,
    )

    runtime = time.time() - started
    failures = []
    statuses = {
        unit["status"]
        for unit in assessment["units"]
    }

    if "known_missing" not in statuses:
        failures.append(
            "Structured NULL was not classified as known_missing."
        )

    if "conflict_resolved" not in statuses:
        failures.append(
            "Contradictory prose was not classified as conflict_resolved."
        )

    resolved = [
        conflict
        for conflict in assessment.get(
            "conflicts",
            [],
        )
        if conflict.get("resolved_by")
        == "structured_catalog"
    ]

    if not resolved:
        failures.append(
            "No conflict was explicitly resolved by structured_catalog."
        )

    return {
        "case": {
            "id": "E05",
            "name": (
                "Synthetic structured-versus-prose conflict "
                "resolves to structured authority"
            ),
        },
        "runtime": runtime,
        "assessment": assessment,
        "trace": None,
        "passed": not failures,
        "failures": failures,
    }


def evaluate_retry_recovery():
    """
    Exercise the real bounded retry loop against the approved corpus.

    The initial evidence is deliberately on-topic but incomplete: it
    establishes local storage but not the exact export directory. The
    assessor should request one focused retry, after which normal PennCNB
    retrieval should recover the exact /Users/Shared/webcnp/uploads path.
    """

    started = time.time()

    question = (
        "What exact directory path does Upload Sessions use for "
        "exported local-laptop upload files?"
    )

    plan = {
        "use_plan": True,
        "primary_result_step_id": None,
        "steps": [
            {
                "id": "R1",
                "type": "rag",
                "purpose": (
                    "Find the exact export directory for local-laptop "
                    "Upload Sessions files"
                ),
                "rag_request": {
                    "target_mode": "global",
                    "source_step_id": None,
                    "test_names": [],
                    "question_template": question,
                },
            }
        ],
    }

    bundle = EvidenceBundle(
        question=question
    )
    bundle.add(
        EvidenceItem(
            evidence_id="R1",
            evidence_type="rag",
            source="Administrator_Manual.pdf",
            page_start=4,
            page_end=5,
            entity=None,
            text=(
                "During offline administration on specially configured "
                "local laptops, data are stored locally and periodically "
                "uploaded."
            ),
            need_id="R1",
            purpose=(
                "Find the exact export directory for local-laptop "
                "Upload Sessions files"
            ),
            authority="supporting_prose",
        )
    )

    execution = {
        "bundle": bundle,
        "structured_results": {},
        "rag_targets_by_step": {
            "R1": [
                {
                    "entity": None,
                    "question": question,
                }
            ]
        },
        "raw_rag_results": [],
    }

    assessment_trace = assess_and_refine_evidence(
        question,
        plan,
        execution,
        retrieve_evidence,
    )

    final = assessment_trace["final"]
    runtime = time.time() - started
    failures = []

    if not assessment_trace.get(
        "retry_attempted"
    ):
        failures.append(
            "The assessor did not trigger the bounded retrieval retry."
        )

    retries = assessment_trace.get(
        "retrieval_retries",
        [],
    )

    if len(retries) > 1:
        failures.append(
            "More than one retrieval retry was executed for the single "
            "information need."
        )

    if final.get("overall_status") != "sufficient":
        failures.append(
            "The final assessment did not become sufficient after retry."
        )

    final_units = final.get(
        "units",
        [],
    )

    if not any(
        unit.get("status") == "sufficient"
        for unit in final_units
    ):
        failures.append(
            "The retried information need was not classified sufficient."
        )

    recovered_path = any(
        "/Users/Shared/webcnp/uploads"
        in (item.text or "")
        for item in execution["bundle"].items
        if item.evidence_type == "rag"
    )

    if not recovered_path:
        failures.append(
            "The retry did not recover evidence containing the exact "
            "/Users/Shared/webcnp/uploads path."
        )

    return {
        "case": {
            "id": "E06",
            "name": (
                "Insufficient operational evidence triggers one focused "
                "retry and recovers the exact path"
            ),
        },
        "runtime": runtime,
        "assessment": final,
        "trace": {
            "evidence_assessment": assessment_trace,
            "recovered_path": recovered_path,
        },
        "passed": not failures,
        "failures": failures,
    }


def format_result(result):
    case = result["case"]
    lines = [
        "-" * 80,
        f"{case['id']} - "
        f"{'PASS' if result['passed'] else 'FAIL'}",
        case["name"],
        "",
        f"Runtime: {result['runtime']:.2f} seconds",
    ]

    if "question" in case:
        lines.extend(
            [
                "Question:",
                case["question"],
                "",
                "Answer:",
                result["trace"].get("answer", ""),
            ]
        )

    lines.extend(
        [
            "",
            "Final evidence assessment:",
            str(result.get("assessment")),
        ]
    )

    if result["failures"]:
        lines.extend(
            [
                "",
                "Failure reason(s):",
            ]
        )

        lines.extend(
            f"- {failure}"
            for failure in result["failures"]
        )

    return "\n".join(lines)


def main():
    started_at = datetime.now()

    results = [
        evaluate_pipeline_case(case)
        for case in PIPELINE_CASES
    ]
    results.append(
        evaluate_synthetic_conflict()
    )
    results.append(
        evaluate_retry_recovery()
    )

    passed = sum(
        1
        for result in results
        if result["passed"]
    )

    lines = [
        "PENNCNB KNOWLEDGE ASSISTANT - EVIDENCE EVALUATION",
        "",
        f"Run started: {started_at:%Y-%m-%d %H:%M:%S}",
        "",
        "=" * 80,
        "SUMMARY",
        "=" * 80,
        "",
        f"Tests passed: {passed}/{len(results)}",
        f"Accuracy: {100 * passed / len(results):.1f}%",
        "",
        "=" * 80,
        "DETAILED RESULTS",
        "=" * 80,
    ]

    for result in results:
        lines.extend(
            [
                format_result(result),
                "",
            ]
        )

    report = "\n".join(lines)
    print(report)

    stamp = started_at.strftime(
        "%Y%m%d_%H%M%S"
    )
    path = REPORT_DIR / (
        f"evaluation_evidence_{stamp}.txt"
    )
    path.write_text(report)

    print(f"\nSaved report: {path}")


if __name__ == "__main__":
    main()
