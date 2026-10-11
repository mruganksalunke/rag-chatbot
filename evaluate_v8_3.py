from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

from chatbot import process_question


REPORT_DIR = Path("evaluation_reports")


@dataclass
class Case:
    case_id: str
    name: str
    question: str
    expected_routes: Set[str]
    check: Callable[[Dict[str, Any]], List[str]]


@dataclass
class CaseResult:
    case: Case
    trace: Dict[str, Any]
    failures: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def _norm(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _answer(trace: Dict[str, Any]) -> str:
    return str(trace.get("answer") or "")


def _dynamic_result(trace: Dict[str, Any]) -> Dict[str, Any]:
    value = trace.get("dynamic_structured_result")
    return value if isinstance(value, dict) else {}


def _dynamic_route(trace: Dict[str, Any]) -> Dict[str, Any]:
    value = trace.get("dynamic_structured_route")
    return value if isinstance(value, dict) else {}


def _dataset_id(trace: Dict[str, Any]) -> str:
    result = _dynamic_result(trace)
    if result.get("dataset_id"):
        return str(result["dataset_id"])

    query = _dynamic_route(trace).get("query") or {}
    return str(query.get("dataset_id") or "")


def _projected(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = _dynamic_result(trace).get("projected_records", []) or []
    return [row for row in rows if isinstance(row, dict)]


def _values(trace: Dict[str, Any], field_name: str) -> List[Any]:
    return [row.get(field_name) for row in _projected(trace)]


def _str_set(values: Iterable[Any]) -> Set[str]:
    return {_norm(value) for value in values if value is not None}


def _contains_all(answer: str, phrases: Sequence[str]) -> List[str]:
    answer_norm = _norm(answer)
    missing = [phrase for phrase in phrases if _norm(phrase) not in answer_norm]
    if missing:
        return ["Answer missing expected content: " + ", ".join(repr(x) for x in missing)]
    return []


def _contains_any(answer: str, phrases: Sequence[str], label: str) -> List[str]:
    answer_norm = _norm(answer)
    if any(_norm(phrase) in answer_norm for phrase in phrases):
        return []
    return [
        f"Answer missing expected semantic content for {label}: "
        + ", ".join(repr(x) for x in phrases)
    ]


def _citation_check(answer: str, source: str) -> List[str]:
    if _norm(source) not in _norm(answer):
        return [f"Answer does not cite {source}"]
    return []


def _dataset_contains(trace: Dict[str, Any], token: str) -> List[str]:
    dataset_id = _dataset_id(trace)
    if _norm(token) not in _norm(dataset_id):
        return [f"Expected dynamic dataset containing {token!r}, got {dataset_id!r}"]
    return []


def _exact_field_values(
    trace: Dict[str, Any],
    field_name: str,
    expected: Sequence[str],
) -> List[str]:
    actual = _str_set(_values(trace, field_name))
    wanted = _str_set(expected)
    if actual != wanted:
        return [
            f"Unexpected {field_name} values. "
            f"Expected {sorted(wanted)}, got {sorted(actual)}"
        ]
    return []


def _matched_count(trace: Dict[str, Any], expected: int) -> List[str]:
    result = _dynamic_result(trace)
    matched = result.get("matched_record_count")
    if matched != expected:
        return [f"Expected matched_record_count={expected}, got {matched!r}"]
    return []


def _count_value(trace: Dict[str, Any], expected: int) -> List[str]:
    result = _dynamic_result(trace)
    value = result.get("count")
    if value != expected:
        return [f"Expected count={expected}, got {value!r}"]
    return []


def _provenance_pages(trace: Dict[str, Any]) -> Set[int]:
    pages: Set[int] = set()
    for item in _dynamic_result(trace).get("record_provenance", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("page") is not None:
            pages.add(int(item["page"]))
        for page in item.get("pages", []) or []:
            if page is not None:
                pages.add(int(page))
    return pages


PNC_TESTS = [
    "Motor Praxis Test",
    "Penn Emotion Differentiation Test",
    "Penn Verbal Reasoning Test",
    "Penn Face Memory Test",
    "Penn Emotion Recognition Test",
    "Penn N-Back Test",
    "Penn Word Memory Test",
    "Penn Age Differentiation Test",
    "Penn Line Orientation Test",
    "Visual Object Learning Test",
    "Penn Matrix Analysis Test",
    "Penn Continuous Performance Test",
    "Penn Conditional Exclusion Test",
    "Finger Tapping Test",
]

EXECUTIVE_TESTS = [
    "Abstraction Inhibition and Memory Test",
    "Penn Continuous Performance Test",
    "Digit-Symbol Substitution Test",
    "Digit Symbol Recall Test",
    "Psychomotor Vigilance Test",
    "Penn Trailmaking Test B",
]


# Each check deliberately validates architecture-level behavior rather than
# exact answer prose. The LLM may phrase an answer differently while still
# selecting and executing the correct deterministic source/query.
def check_pnc_list(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    failures += _dataset_contains(trace, "philadelphia_neurodevelopmental_cohort_pnc_battery")
    failures += _matched_count(trace, 14)
    failures += _exact_field_values(trace, "test", PNC_TESTS)
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_pnc_count(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    failures += _dataset_contains(trace, "philadelphia_neurodevelopmental_cohort_pnc_battery")
    failures += _matched_count(trace, 14)
    failures += _count_value(trace, 14)
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_executive_list(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    failures += _dataset_contains(trace, "__executive__")
    failures += _matched_count(trace, 6)
    failures += _exact_field_values(trace, "test", EXECUTIVE_TESTS)

    # Catch the specific class of cross-page continuation bug without checking
    # answer formatting or punctuation.
    actual = _str_set(_values(trace, "test"))
    for forbidden in ("Digit-Symbol", "Substitution Test"):
        if _norm(forbidden) in actual:
            failures.append(f"Cross-page fragment was published as a standalone row: {forbidden!r}")

    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_pnc_exec_filter(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    failures += _dataset_contains(trace, "philadelphia_neurodevelopmental_cohort_pnc_battery")
    failures += _matched_count(trace, 2)
    failures += _exact_field_values(
        trace,
        "test",
        ["Penn N-Back Test", "Penn Continuous Performance Test"],
    )
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_pnc_definition(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    if trace.get("dynamic_structured_result"):
        failures.append("Definition question incorrectly produced a dynamic structured result")

    # This test protects the prose-vs-table routing boundary, not exact LLM
    # wording. "Pediatric" and "children/young adults" are equivalent
    # descriptions of the source population for this regression purpose.
    failures += _contains_all(_answer(trace), ["psychiatric"])
    failures += _contains_any(
        _answer(trace),
        ["pediatric", "children", "young adults"],
        "PNC pediatric/young population",
    )
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_global_catalog_guard(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    if trace.get("dynamic_structured_result"):
        failures.append("Global Executive Function question was hijacked by a context-bound PDF table")
    failures += _contains_all(
        _answer(trace),
        [
            "Abstraction Inhibition and Memory Test",
            "Penn N-Back Test",
            "Stroop Test",
        ],
    )
    failures += _citation_check(_answer(trace), "Explore_Tests_Content.pdf")
    return failures


def check_amp_list(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    failures += _dataset_contains(trace, "accelerating_medicines_partnership_schizophrenia_amp_scz_battery")
    if not _projected(trace):
        failures.append("AMP-SCZ structured query returned no projected records")
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_epinet_count(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    failures += _dataset_contains(trace, "epinet_early_psychosis_intervention_network")
    failures += _matched_count(trace, 18)
    failures += _count_value(trace, 18)
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_cross_page_lookup(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    failures += _dataset_contains(trace, "__executive__")
    failures += _matched_count(trace, 1)
    failures += _exact_field_values(trace, "test", ["Digit-Symbol Substitution Test"])
    pages = _provenance_pages(trace)
    if not {11, 12}.issubset(pages):
        failures.append(f"Expected stitched row provenance to include pages 11 and 12, got {sorted(pages)}")
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


def check_amp_prose(trace: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    if trace.get("dynamic_structured_result"):
        failures.append("Narrative AMP-SCZ administration question incorrectly used a structured table")
    failures += _contains_all(_answer(trace), ["Zoom", "supervision"])
    failures += _citation_check(_answer(trace), "standard_batteries.pdf")
    return failures


CASES = [
    Case(
        "V83-01",
        "PNC list uses extracted structured table",
        "Which tests are in the PNC battery?",
        {"structured_dynamic"},
        check_pnc_list,
    ),
    Case(
        "V83-02",
        "PNC count is deterministic",
        "How many tests are in the PNC battery?",
        {"structured_dynamic"},
        check_pnc_count,
    ),
    Case(
        "V83-03",
        "Executive table has six logical rows",
        "Which tests are in the Executive battery?",
        {"structured_dynamic"},
        check_executive_list,
    ),
    Case(
        "V83-04",
        "PNC section filter stays inside PNC table",
        "Which PNC tests are in the Executive Function domain?",
        {"structured_dynamic"},
        check_pnc_exec_filter,
    ),
    Case(
        "V83-05",
        "PNC definition stays on prose RAG",
        "What is the PNC battery?",
        {"rag"},
        check_pnc_definition,
    ),
    Case(
        "V83-06",
        "Global catalog question is not hijacked by PDF tables",
        "Which tests are in the Executive Function domain?",
        {"structured"},
        check_global_catalog_guard,
    ),
    Case(
        "V83-07",
        "AMP-SCZ list selects its extracted table",
        "Which tests are in the AMP-SCZ battery?",
        {"structured_dynamic"},
        check_amp_list,
    ),
    Case(
        "V83-08",
        "EPINET count uses extracted table",
        "How many tests are in EPINET?",
        {"structured_dynamic"},
        check_epinet_count,
    ),
    Case(
        "V83-09",
        "Cross-page stitched row preserves provenance",
        "Which test is order 3-1 in the Executive battery?",
        {"structured_dynamic"},
        check_cross_page_lookup,
    ),
    Case(
        "V83-10",
        "AMP-SCZ administration remains prose",
        "How is AMP-SCZ administered?",
        {"rag"},
        check_amp_prose,
    ),
]


def run_case(case: Case) -> CaseResult:
    trace = process_question(case.question)
    failures: List[str] = []

    route = str(trace.get("route") or "")
    if route not in case.expected_routes:
        failures.append(
            f"Expected route in {sorted(case.expected_routes)}, got {route!r}"
        )

    try:
        failures.extend(case.check(trace))
    except Exception as exc:  # keep the whole suite running and report diagnostics
        failures.append(f"Evaluator check raised {type(exc).__name__}: {exc}")

    return CaseResult(case=case, trace=trace, failures=failures)


def _format_query(trace: Dict[str, Any]) -> str:
    query = (_dynamic_route(trace).get("query") or {})
    return repr(query) if query else "None"


def _format_result_summary(trace: Dict[str, Any]) -> str:
    result = _dynamic_result(trace)
    if not result:
        return "None"
    return repr(
        {
            "dataset_id": result.get("dataset_id"),
            "matched_record_count": result.get("matched_record_count"),
            "count": result.get("count"),
            "return_fields": result.get("return_fields"),
            "projected_records": result.get("projected_records"),
            "record_provenance": result.get("record_provenance"),
        }
    )


def build_report(results: Sequence[CaseResult], started: datetime) -> str:
    passed = sum(1 for result in results if result.passed)
    total = len(results)
    lines: List[str] = []

    lines.extend(
        [
            "PENNCNB KNOWLEDGE ASSISTANT - V8.3 MIXED-PDF REGRESSION EVALUATION",
            "",
            f"Run started: {started.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "=" * 80,
            "SUMMARY",
            "=" * 80,
            "",
            f"Tests passed: {passed}/{total}",
            f"Accuracy: {(100.0 * passed / total if total else 0.0):.1f}%",
            "",
            "=" * 80,
            "FAILED TESTS",
            "=" * 80,
            "",
        ]
    )

    failed = [result for result in results if not result.passed]
    if not failed:
        lines.append("None.")
    else:
        for result in failed:
            lines.extend(
                [
                    "-" * 80,
                    f"{result.case.case_id} - {result.case.name}",
                    f"Question: {result.case.question}",
                    f"Expected route(s): {sorted(result.case.expected_routes)}",
                    f"Actual route: {result.trace.get('route')}",
                    "Failure reason(s):",
                ]
            )
            lines.extend(f"- {failure}" for failure in result.failures)
            lines.extend(
                [
                    f"Answer: {_answer(result.trace)}",
                    f"Dynamic dataset: {_dataset_id(result.trace) or 'None'}",
                    f"Dynamic query: {_format_query(result.trace)}",
                    f"Dynamic result: {_format_result_summary(result.trace)}",
                    "",
                ]
            )

    lines.extend(
        [
            "",
            "=" * 80,
            "DETAILED RESULTS",
            "=" * 80,
            "",
        ]
    )

    for result in results:
        lines.extend(
            [
                "-" * 80,
                f"{result.case.case_id} - {'PASS' if result.passed else 'FAIL'}",
                f"Name: {result.case.name}",
                f"Question: {result.case.question}",
                f"Expected route(s): {sorted(result.case.expected_routes)}",
                f"Actual route: {result.trace.get('route')}",
                f"Dynamic dataset: {_dataset_id(result.trace) or 'None'}",
                f"Answer: {_answer(result.trace)}",
                f"Dynamic query: {_format_query(result.trace)}",
                f"Dynamic result: {_format_result_summary(result.trace)}",
            ]
        )
        if result.failures:
            lines.append("Failures:")
            lines.extend(f"- {failure}" for failure in result.failures)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    started = datetime.now()
    results: List[CaseResult] = []

    print("=" * 72)
    print("PENNCNB V8.3 MIXED-PDF REGRESSION EVALUATION")
    print("=" * 72)

    for case in CASES:
        print(f"{case.case_id}: {case.name} ... ", end="", flush=True)
        result = run_case(case)
        results.append(result)
        print("PASS" if result.passed else "FAIL")
        if result.failures:
            for failure in result.failures:
                print(f"  - {failure}")

    passed = sum(1 for result in results if result.passed)
    total = len(results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"evaluation_v8_3_{started.strftime('%Y%m%d_%H%M%S')}.txt"
    report_path.write_text(build_report(results, started), encoding="utf-8")

    print()
    print(f"Result: {'PASS' if passed == total else 'FAIL'}")
    print(f"Tests passed: {passed}/{total}")
    print(f"Report: {report_path}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
