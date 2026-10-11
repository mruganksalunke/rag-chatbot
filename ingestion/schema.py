from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List


RESERVED_FIELDS = {"_provenance"}
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$"
)


def infer_scalar_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) and not isinstance(value, bool):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        text = value.strip()
        if ISO_DATETIME_RE.match(text):
            return "datetime"
        if ISO_DATE_RE.match(text):
            return "date"
        return "string"
    return "string"


def merge_types(types: Iterable[str]) -> str:
    values = {value for value in types if value != "null"}
    if not values:
        return "null"
    if values <= {"integer"}:
        return "integer"
    if values <= {"integer", "number"}:
        return "number"
    if len(values) == 1:
        return next(iter(values))
    return "mixed"


def _distinct_key(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError:
        return repr(value)


def build_schema_profile(
    source_id: str,
    display_name: str,
    citation_name: str,
    authority: str,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    field_order: List[str] = []
    for record in records:
        for field in record:
            if field in RESERVED_FIELDS:
                continue
            if field not in field_order:
                field_order.append(field)

    fields: List[Dict[str, Any]] = []
    record_count = len(records)

    for field in field_order:
        values = [record.get(field) for record in records]
        non_null = [value for value in values if value is not None]
        inferred_type = merge_types(infer_scalar_type(value) for value in values)

        distinct_seen = set()
        samples = []
        for value in non_null:
            key = _distinct_key(value)
            if key in distinct_seen:
                continue
            distinct_seen.add(key)
            if len(samples) < 5:
                samples.append(value)

        field_profile: Dict[str, Any] = {
            "name": field,
            "type": inferred_type,
            "nullable": len(non_null) != record_count,
            "null_count": record_count - len(non_null),
            "distinct_count": len(distinct_seen),
            "samples": samples,
            "identifier_candidate": bool(
                record_count
                and len(non_null) == record_count
                and len(distinct_seen) == record_count
            ),
        }

        numeric_values = [
            float(value)
            for value in non_null
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if numeric_values:
            field_profile["min"] = min(numeric_values)
            field_profile["max"] = max(numeric_values)

        fields.append(field_profile)

    return {
        "schema_version": 1,
        "dataset_id": source_id,
        "display_name": display_name,
        "citation_name": citation_name,
        "authority": authority,
        "record_count": record_count,
        "fields": fields,
    }
