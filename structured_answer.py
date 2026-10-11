from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List


LEGACY_TEST_DATASET_ID = "explore_tests_catalog"


def _humanize(field: str) -> str:
    return field.replace("_", " ").strip().title()


def _value(value: Any) -> str:
    if value is None:
        return "not listed"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value)


def _citation(result: Dict[str, Any]) -> str:
    source = result.get("citation_name") or result.get("display_name") or "structured source"
    provenance = result.get("record_provenance", []) or []
    if not provenance:
        return f"({source})"

    # Mixed-PDF extracted tables cite the original PDF page(s), not an
    # intermediate generated table file.
    page_values = set()
    for item in provenance:
        if item.get("page") is not None:
            page_values.add(int(item["page"]))
        for page in item.get("pages", []) or []:
            if page is not None:
                page_values.add(int(page))

    pages = sorted(page_values)
    if pages:
        if len(pages) == 1:
            return f"({source}, p. {pages[0]})"
        return f"({source}, pp. {', '.join(str(page) for page in pages)})"

    by_sheet = defaultdict(list)
    generic_rows = []
    record_indexes = []

    for item in provenance:
        sheet = item.get("sheet")
        row = item.get("row")
        record_index = item.get("record_index")
        if sheet and row is not None:
            by_sheet[sheet].append(row)
        elif row is not None:
            generic_rows.append(row)
        elif record_index is not None:
            record_indexes.append(record_index)

    parts: List[str] = []
    for sheet, rows in by_sheet.items():
        unique = sorted(set(rows))
        label = ", ".join(str(row) for row in unique[:10])
        if len(unique) > 10:
            label += ", ..."
        parts.append(f"sheet {sheet}, rows {label}")

    if generic_rows:
        unique = sorted(set(generic_rows))
        label = ", ".join(str(row) for row in unique[:10])
        if len(unique) > 10:
            label += ", ..."
        parts.append(f"rows {label}")

    if record_indexes and not parts:
        unique = sorted(set(record_indexes))
        label = ", ".join(str(row) for row in unique[:10])
        if len(unique) > 10:
            label += ", ..."
        parts.append(f"records {label}")

    return f"({source}{', ' + '; '.join(parts) if parts else ''})"


def answer_structured_result(question: str, result: Dict[str, Any]) -> str:
    display_name = result.get("display_name") or result.get("dataset_id") or "structured dataset"
    projected = result.get("projected_records", []) or []
    count = result.get("count")
    comparison = result.get("comparison")
    citation = _citation(result)

    if comparison is not None:
        field = _humanize(comparison["field"])
        verdict = "Yes" if comparison.get("result") else "No"
        return f"{verdict}. The matching records have {'the same' if comparison.get('result') else 'different'} {field.lower()} values. {citation}"

    if not projected:
        if count is not None:
            return f"The {display_name} dataset contains {count} matching record{'s' if count != 1 else ''}. {citation}"
        return f"No matching records were found in the {display_name} dataset. {citation}"

    return_fields = result.get("return_fields", []) or []
    if result.get("distinct") and len(return_fields) == 1:
        field = return_fields[0]
        values = [_value(record.get(field)) for record in projected]
        prefix = f"The distinct {_humanize(field).lower()} values in {display_name} are"
        return f"{prefix}: {', '.join(values)}. {citation}"

    count_prefix = ""
    if count is not None:
        count_prefix = f"{count} matching record{'s' if count != 1 else ''} were found. "

    if len(projected) == 1:
        record = projected[0]
        details = "; ".join(
            f"{_humanize(field)}: {_value(record.get(field))}"
            for field in return_fields
        )
        return f"{count_prefix}{details}. {citation}".strip()

    lines = []
    for record in projected:
        details = "; ".join(
            f"{_humanize(field)}: {_value(record.get(field))}"
            for field in return_fields
        )
        lines.append(f"- {details}")

    heading = f"{count_prefix}Matching records from {display_name}:".strip()
    return heading + "\n\n" + "\n".join(lines) + f"\n\n{citation}"
