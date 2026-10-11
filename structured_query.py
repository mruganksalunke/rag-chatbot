from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


MANIFEST_PATH = Path("stores/structured_manifest.json")
ALLOWED_OPERATORS = {
    "equals",
    "not_equals",
    "greater_than",
    "greater_than_or_equal",
    "less_than",
    "less_than_or_equal",
    "contains",
    "is_null",
    "is_not_null",
}
ALLOWED_COMPARISONS = {"all_equal"}
NUMERIC_TYPES = {"integer", "number"}
RESERVED_FIELDS = {"_provenance"}


def _rooted(project_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def load_manifest(project_root: Path = Path(".")) -> Dict[str, Any]:
    path = _rooted(project_root.resolve(), MANIFEST_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Structured manifest not found: {path}. Run `python ingest.py` first."
        )
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("datasets"), list):
        raise ValueError(f"Invalid structured manifest: {path}")
    return manifest


def list_datasets(project_root: Path = Path(".")) -> List[Dict[str, Any]]:
    return load_manifest(project_root).get("datasets", [])


def get_dataset(dataset_id: str, project_root: Path = Path(".")) -> Dict[str, Any]:
    matches = [
        item
        for item in list_datasets(project_root)
        if item.get("dataset_id") == dataset_id
    ]
    if not matches:
        raise ValueError(f"Unknown structured dataset_id: {dataset_id}")
    return matches[0]


def get_dataset_profile(dataset_id: str, project_root: Path = Path(".")) -> Dict[str, Any]:
    return get_dataset(dataset_id, project_root).get("profile", {})


def _field_map(dataset: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    profile = dataset.get("profile", {})
    return {
        field["name"]: field
        for field in profile.get("fields", [])
        if isinstance(field, dict) and field.get("name")
    }


def _coerce_numeric(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    left_num = _coerce_numeric(left)
    right_num = _coerce_numeric(right)
    if left_num is not None and right_num is not None:
        return left_num == right_num
    if isinstance(left, str) and isinstance(right, str):
        return left.strip().casefold() == right.strip().casefold()
    return left == right


def _matches(value: Any, operator: str, target: Any) -> bool:
    if operator == "is_null":
        return value is None
    if operator == "is_not_null":
        return value is not None
    if operator == "equals":
        return _equal(value, target)
    if operator == "not_equals":
        return not _equal(value, target)
    if operator == "contains":
        if value is None or target is None:
            return False
        return str(target).casefold() in str(value).casefold()

    left = _coerce_numeric(value)
    right = _coerce_numeric(target)
    if left is None or right is None:
        return False
    if operator == "greater_than":
        return left > right
    if operator == "greater_than_or_equal":
        return left >= right
    if operator == "less_than":
        return left < right
    if operator == "less_than_or_equal":
        return left <= right
    raise ValueError(f"Unsupported operator: {operator}")


def validate_structured_query(
    query: Dict[str, Any],
    project_root: Path = Path("."),
) -> Dict[str, Any]:
    if not isinstance(query, dict):
        raise TypeError("Structured query must be an object.")

    dataset_id = query.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id is required.")
    dataset = get_dataset(dataset_id.strip(), project_root)
    fields = _field_map(dataset)
    field_names = set(fields)

    filters = query.get("filters", []) or []
    if not isinstance(filters, list):
        raise ValueError("filters must be a list.")
    for item in filters:
        if not isinstance(item, dict):
            raise ValueError("Each filter must be an object.")
        field = item.get("field")
        operator = item.get("operator")
        if field not in field_names:
            raise ValueError(f"Unknown field '{field}' for dataset '{dataset_id}'.")
        if operator not in ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported filter operator: {operator}")
        if operator in {
            "greater_than", "greater_than_or_equal", "less_than", "less_than_or_equal"
        } and fields[field].get("type") not in NUMERIC_TYPES | {"mixed"}:
            raise ValueError(
                f"Numeric operator '{operator}' cannot be used on field '{field}' "
                f"with inferred type '{fields[field].get('type')}'."
            )

    return_fields = query.get("return_fields", []) or []
    if not isinstance(return_fields, list):
        raise ValueError("return_fields must be a list.")
    for field in return_fields:
        if field not in field_names:
            raise ValueError(f"Unknown return field '{field}' for dataset '{dataset_id}'.")

    include_count = query.get("include_count", False)
    distinct = query.get("distinct", False)
    if not isinstance(include_count, bool) or not isinstance(distinct, bool):
        raise ValueError("include_count and distinct must be booleans.")

    sort = query.get("sort")
    if sort is not None:
        if not isinstance(sort, dict):
            raise ValueError("sort must be null or an object.")
        if sort.get("field") not in field_names:
            raise ValueError("sort.field must be a field in the selected dataset.")
        if sort.get("direction") not in {"asc", "desc"}:
            raise ValueError("sort.direction must be 'asc' or 'desc'.")

    limit = query.get("limit")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
    ):
        raise ValueError("limit must be null or a positive integer.")

    comparison = query.get("comparison")
    if comparison is not None:
        if not isinstance(comparison, dict):
            raise ValueError("comparison must be null or an object.")
        if comparison.get("field") not in field_names:
            raise ValueError("comparison.field must be a field in the selected dataset.")
        if comparison.get("operator") not in ALLOWED_COMPARISONS:
            raise ValueError("Unsupported comparison operator.")

    if not return_fields and not include_count and comparison is None:
        raise ValueError(
            "Query must request return_fields, include_count, or a comparison."
        )

    normalized = {
        "dataset_id": dataset_id.strip(),
        "filters": filters,
        "return_fields": return_fields,
        "include_count": include_count,
        "distinct": distinct,
        "sort": sort,
        "limit": limit,
        "comparison": comparison,
    }
    return normalized


def _load_records(dataset: Dict[str, Any], project_root: Path) -> List[Dict[str, Any]]:
    path = _rooted(project_root.resolve(), Path(dataset["store_path"]))
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"Invalid normalized structured store: {path}")
    return records


def _sort_key(value: Any) -> Tuple[int, Any]:
    if value is None:
        return (1, "")
    numeric = _coerce_numeric(value)
    if numeric is not None:
        return (0, numeric)
    return (0, str(value).casefold())


def _project(record: Dict[str, Any], fields: List[str]) -> Dict[str, Any]:
    return {field: record.get(field) for field in fields}


def _distinct_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    seen = set()
    for record in records:
        key = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
        if key in seen:
            continue
        seen.add(key)
        output.append(record)
    return output


def _apply_limit_with_ties(
    records: List[Dict[str, Any]],
    limit: Optional[int],
    sort: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if limit is None or len(records) <= limit:
        return records
    if not sort:
        return records[:limit]

    field = sort["field"]
    cutoff = records[limit - 1].get(field)
    output = records[:limit]
    for record in records[limit:]:
        if _equal(record.get(field), cutoff):
            output.append(record)
        else:
            break
    return output


def execute_structured_query(
    query: Dict[str, Any],
    project_root: Path = Path("."),
) -> Dict[str, Any]:
    project_root = project_root.resolve()
    normalized = validate_structured_query(query, project_root)
    dataset = get_dataset(normalized["dataset_id"], project_root)
    records = _load_records(dataset, project_root)

    matched = []
    for record in records:
        if all(
            _matches(record.get(item["field"]), item["operator"], item.get("value"))
            for item in normalized["filters"]
        ):
            matched.append(record)

    sort = normalized["sort"]
    if sort:
        matched = sorted(
            matched,
            key=lambda record: _sort_key(record.get(sort["field"])),
            reverse=sort["direction"] == "desc",
        )

    matched = _apply_limit_with_ties(matched, normalized["limit"], sort)

    projected = [
        _project(record, normalized["return_fields"])
        for record in matched
    ] if normalized["return_fields"] else []

    if normalized["distinct"]:
        projected = _distinct_records(projected)

    comparison_result = None
    if normalized["comparison"]:
        field = normalized["comparison"]["field"]
        values = [record.get(field) for record in matched]
        comparison_result = {
            "field": field,
            "operator": "all_equal",
            "result": len(values) <= 1 or all(_equal(values[0], value) for value in values[1:]),
            "values": values,
        }

    provenance = [record.get("_provenance", {}) for record in matched]
    count_value = len(projected) if normalized["distinct"] and projected else len(matched)

    return {
        "dataset_id": normalized["dataset_id"],
        "display_name": dataset.get("display_name"),
        "citation_name": dataset.get("citation_name"),
        "authority": dataset.get("authority"),
        "query": normalized,
        "matched_record_count": len(matched),
        "count": count_value if normalized["include_count"] else None,
        "return_fields": normalized["return_fields"],
        "distinct": normalized["distinct"],
        "projected_records": projected,
        "comparison": comparison_result,
        "record_provenance": provenance,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect/query normalized structured datasets.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--list", action="store_true", help="List available structured datasets.")
    parser.add_argument("--query", help="JSON structured query object.")
    args = parser.parse_args()

    root = Path(args.root)
    if args.list:
        for dataset in list_datasets(root):
            profile = dataset.get("profile", {})
            fields = ", ".join(field["name"] for field in profile.get("fields", []))
            print(f"{dataset['dataset_id']}: {profile.get('record_count', 0)} records | {fields}")
    elif args.query:
        print(json.dumps(execute_structured_query(json.loads(args.query), root), indent=2, ensure_ascii=False))
    else:
        parser.error("Use --list or --query.")
