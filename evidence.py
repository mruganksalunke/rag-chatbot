from dataclasses import dataclass, field
from typing import Any


STRUCTURED_FIELDS = (
    "test_name",
    "domain",
    "subdomain",
    "duration_minutes",
)


@dataclass
class EvidenceItem:
    evidence_id: str
    evidence_type: str
    source: str
    page_start: int | None = None
    page_end: int | None = None
    entity: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    text: str | None = None
    need_id: str | None = None
    purpose: str | None = None
    authority: str = "supporting"

    def page_display(self):
        if self.page_start is None:
            return "unknown"

        if (
            self.page_end is None
            or self.page_end == self.page_start
        ):
            return str(self.page_start)

        return f"{self.page_start}-{self.page_end}"

    def to_prompt_block(self):
        lines = [
            f"EVIDENCE ID: {self.evidence_id}",
            f"Type: {self.evidence_type}",
            f"Source: {self.source}",
            f"Pages: {self.page_display()}",
            f"Authority: {self.authority}",
        ]

        if self.need_id:
            lines.append(
                f"Plan step: {self.need_id}"
            )

        if self.purpose:
            lines.append(
                f"Purpose: {self.purpose}"
            )

        if self.entity:
            lines.append(
                f"Entity: {self.entity}"
            )

        if self.data:
            lines.append("Structured facts:")

            for key, value in self.data.items():
                display = (
                    "NOT LISTED"
                    if value is None
                    else value
                )
                lines.append(
                    f"- {key}: {display}"
                )

        if self.text:
            lines.append("Text:")
            lines.append(self.text)

        return "\n".join(lines)


@dataclass
class EvidenceBundle:
    question: str
    selected_test_names: list[str] = field(
        default_factory=list
    )
    items: list[EvidenceItem] = field(
        default_factory=list
    )
    # Multi-step planner metadata. These are deliberately optional so
    # the v5 hybrid executor remains backward-compatible.
    result_sets: dict[str, list[str]] = field(
        default_factory=dict
    )
    step_summaries: list[dict[str, Any]] = field(
        default_factory=list
    )
    assessment: dict[str, Any] | None = None
    retrieval_history: list[dict[str, Any]] = field(
        default_factory=list
    )

    def add(self, item):
        self.items.append(item)

    def extend(self, items):
        self.items.extend(items)

    def format_for_prompt(self):
        selected = (
            "\n".join(
                f"- {name}"
                for name in self.selected_test_names
            )
            if self.selected_test_names
            else "(none)"
        )

        evidence_text = "\n\n".join(
            item.to_prompt_block()
            for item in self.items
        )

        parts = [
            "PRIMARY AUTHORITATIVE RESULT SET:",
            selected,
        ]

        if self.result_sets:
            parts.extend(
                ["", "AUTHORITATIVE RESULT SETS BY PLAN STEP:"]
            )

            for step_id, names in self.result_sets.items():
                display = (
                    ", ".join(names)
                    if names
                    else "(no test names)"
                )
                parts.append(
                    f"- {step_id}: {display}"
                )

        if self.step_summaries:
            parts.extend(
                ["", "PLAN STEP EXECUTION SUMMARIES:"]
            )

            for summary in self.step_summaries:
                parts.append(
                    _format_step_summary(summary)
                )

        if self.assessment:
            parts.extend(
                [
                    "",
                    "EVIDENCE SUFFICIENCY ASSESSMENT:",
                    _format_assessment(self.assessment),
                ]
            )

        if self.retrieval_history:
            parts.extend(
                [
                    "",
                    "BOUNDED RETRIEVAL RETRIES:",
                ]
            )

            for item in self.retrieval_history:
                parts.append(str(item))

        parts.extend(
            [
                "",
                "EVIDENCE ITEMS:",
                "",
                evidence_text,
            ]
        )

        return "\n".join(parts)


def _format_assessment(assessment):
    lines = [
        f"Overall status: {assessment.get('overall_status')}",
    ]

    for unit in assessment.get("units", []):
        lines.extend(
            [
                f"- Unit {unit.get('unit_id')}",
                f"  Step: {unit.get('step_id')}",
                f"  Type: {unit.get('step_type')}",
                f"  Entity: {unit.get('entity')}",
                f"  Question: {unit.get('question')}",
                f"  Status: {unit.get('status')}",
                f"  Authority: {unit.get('authority')}",
                "  Supporting evidence: "
                f"{unit.get('supporting_evidence_ids', [])}",
                "  Conflicting evidence: "
                f"{unit.get('conflicting_evidence_ids', [])}",
                f"  Missing fields: {unit.get('missing_fields', [])}",
                f"  Reason: {unit.get('reason')}",
            ]
        )

    if assessment.get("conflicts"):
        lines.append("Conflicts:")

        for conflict in assessment["conflicts"]:
            lines.append(f"- {conflict}")

    return "\n".join(lines)


def _format_step_summary(summary):
    lines = [
        f"STEP {summary.get('step_id')}",
        f"Type: {summary.get('step_type')}",
        f"Purpose: {summary.get('purpose')}",
    ]

    if summary.get("step_type") == "structured":
        lines.append(
            f"Query: {summary.get('query')}"
        )
        lines.append(
            f"Count: {summary.get('count')}"
        )
        lines.append(
            f"Return fields: {summary.get('return_fields')}"
        )
        lines.append(
            f"Comparison result: {summary.get('comparison_result')}"
        )
        lines.append(
            "Result test names: "
            f"{summary.get('result_test_names', [])}"
        )

    elif summary.get("step_type") == "rag":
        lines.append(
            f"Target mode: {summary.get('target_mode')}"
        )
        lines.append(
            f"Target entities: {summary.get('target_entities', [])}"
        )
        lines.append(
            f"Questions: {summary.get('questions', [])}"
        )

    return "\n".join(lines)


def structured_items_from_records(
    records,
    start_index=1,
    need_id=None,
    purpose=None,
    prefix="S",
):
    items = []

    for offset, record in enumerate(
        records,
        start=start_index,
    ):
        data = {
            field: record.get(field)
            for field in STRUCTURED_FIELDS
        }

        page = record.get("page")

        items.append(
            EvidenceItem(
                evidence_id=f"{prefix}{offset}",
                evidence_type="structured",
                source=record.get(
                    "source",
                    "Explore_Tests_Content.pdf",
                ),
                page_start=page,
                page_end=page,
                entity=record.get("test_name"),
                data=data,
                need_id=need_id,
                purpose=purpose,
                authority="authoritative_structured_catalog",
            )
        )

    return items


def rag_items_from_results(
    results,
    start_index=1,
    entity=None,
    need_id=None,
    purpose=None,
    prefix="R",
):
    items = []

    for offset, result in enumerate(
        results,
        start=start_index,
    ):
        items.append(
            EvidenceItem(
                evidence_id=f"{prefix}{offset}",
                evidence_type="rag",
                source=result["source"],
                page_start=result.get("page_start"),
                page_end=result.get("page_end"),
                entity=entity,
                data={},
                text=result["text"],
                need_id=need_id,
                purpose=purpose,
                authority="supporting_prose",
            )
        )

    return items
