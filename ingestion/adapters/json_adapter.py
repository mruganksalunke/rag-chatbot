from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from ..models import SourceConfig


def load_json_source(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _record_list(data: Any) -> List[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # Preserve a dictionary as one structured object. This keeps the
        # adapter generic while schema-specific validation can be layered on top.
        return [data]
    raise ValueError("JSON source must contain a top-level list or object.")


def validate_explore_tests_catalog(data: Any) -> List[str]:
    errors: List[str] = []
    if not isinstance(data, list):
        return ["Explore Tests catalog must contain a top-level JSON list."]

    required = {
        "test_name",
        "domain",
        "subdomain",
        "duration_minutes",
        "source",
        "page",
    }
    seen_names = set()

    for index, record in enumerate(data, start=1):
        if not isinstance(record, dict):
            errors.append(f"Record {index} must be an object.")
            continue

        missing = required - set(record)
        if missing:
            errors.append(
                f"Record {index} missing field(s): {', '.join(sorted(missing))}."
            )
            continue

        test_name = record.get("test_name")
        if not isinstance(test_name, str) or not test_name.strip():
            errors.append(f"Record {index}: test_name must be a non-empty string.")
        elif test_name in seen_names:
            errors.append(f"Duplicate test_name: {test_name}")
        else:
            seen_names.add(test_name)

        duration = record.get("duration_minutes")
        if duration is not None and (
            isinstance(duration, bool) or not isinstance(duration, (int, float))
        ):
            errors.append(
                f"Record {index}: duration_minutes must be numeric or null."
            )

        page = record.get("page")
        if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
            errors.append(f"Record {index}: page must be a positive integer.")

    return errors


def validate_json_schema(source: SourceConfig, data: Any) -> List[str]:
    if source.schema == "explore_tests_catalog":
        return validate_explore_tests_catalog(data)
    return []


def build_json_chunks(source: SourceConfig, data: Any) -> List[Dict]:
    """
    Optional RAG representation for JSON sources.

    Phase 8.1 primarily uses JSON for structured data, but this makes the
    adapter future-safe for registry entries with index_mode='rag' or 'both'.
    Each record is rendered deterministically as compact JSON text.

    Current PennCNB citations are page-oriented, so structured-only JSON is
    recommended until the UI/citation layer supports record-based locations.
    """
    chunks: List[Dict] = []
    records = _record_list(data)

    for index, record in enumerate(records, start=1):
        text = json.dumps(record, ensure_ascii=False, sort_keys=True)
        chunks.append(
            {
                "source": source.citation_name,
                "page_start": index,
                "page_end": index,
                "chunk": 1,
                "text": text,
                "chunk_id": (
                    f"{source.source_id}:v{source.version}:record{index:06d}"
                ),
                "source_id": source.source_id,
                "source_version": source.version,
                "display_name": source.display_name,
                "authority": source.authority,
                "topics": list(source.topics),
                "sequence": index,
                "section": "structured record",
                "record_index": index,
            }
        )

    return chunks
