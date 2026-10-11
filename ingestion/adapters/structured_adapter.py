from __future__ import annotations

import csv
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..models import SourceConfig


def normalize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return None
        lowered = text.casefold()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        # Parse ordinary numeric cells while preserving identifier-like values
        # with leading zeroes (e.g. subject/site IDs).
        if re.fullmatch(r"[-+]?(?:0|[1-9]\d*)", text):
            try:
                return int(text)
            except ValueError:
                pass
        if re.fullmatch(
            r"[-+]?(?:(?:\d+\.\d*)|(?:\d*\.\d+))(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+",
            text,
        ):
            try:
                return float(text)
            except ValueError:
                pass
        return text
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for raw_key, value in record.items():
        key = str(raw_key).strip()
        if not key:
            continue
        normalized[key] = normalize_value(value)
    return normalized


def _unique_headers(values: Iterable[Any]) -> List[str]:
    used: Dict[str, int] = {}
    headers: List[str] = []
    for index, value in enumerate(values, start=1):
        base = str(value).strip() if value is not None else ""
        if not base:
            base = f"column_{index}"
        count = used.get(base, 0) + 1
        used[base] = count
        headers.append(base if count == 1 else f"{base}_{count}")
    return headers


def _with_provenance(
    source: SourceConfig,
    record: Dict[str, Any],
    record_index: int,
    row: Optional[int] = None,
    sheet: Optional[str] = None,
) -> Dict[str, Any]:
    output = dict(record)
    provenance: Dict[str, Any] = {
        "source_id": source.source_id,
        "source": source.citation_name,
        "record_index": record_index,
    }
    if row is not None:
        provenance["row"] = row
    if sheet is not None:
        provenance["sheet"] = sheet
    output["_provenance"] = provenance
    return output


def _records_from_json_payload(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        list_candidates = [
            value
            for value in payload.values()
            if isinstance(value, list)
            and all(isinstance(item, dict) for item in value)
        ]
        rows = list_candidates[0] if len(list_candidates) == 1 else [payload]
    else:
        raise ValueError("JSON structured source must contain a top-level list or object.")

    records: List[Dict[str, Any]] = []
    for index, item in enumerate(rows, start=1):
        if isinstance(item, dict):
            record = normalize_record(item)
        else:
            record = {"value": normalize_value(item)}
        records.append(record)
    return records


def load_json_records(source: SourceConfig, path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = _records_from_json_payload(payload)
    return [
        _with_provenance(source, record, index)
        for index, record in enumerate(records, start=1)
    ]


def load_csv_records(source: SourceConfig, path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV source does not contain a header row.")
        records: List[Dict[str, Any]] = []
        for record_index, raw in enumerate(reader, start=1):
            record = normalize_record(raw)
            records.append(
                _with_provenance(
                    source,
                    record,
                    record_index,
                    row=record_index + 1,
                )
            )
    return records


def load_xlsx_records(source: SourceConfig, path: Path) -> List[Dict[str, Any]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError(
            "XLSX ingestion requires openpyxl. Install it with: pip install openpyxl"
        ) from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    records: List[Dict[str, Any]] = []
    record_index = 0

    try:
        for worksheet in workbook.worksheets:
            rows = worksheet.iter_rows(values_only=True)
            try:
                first_row = next(rows)
            except StopIteration:
                continue

            if not first_row or not any(value is not None for value in first_row):
                continue

            headers = _unique_headers(first_row)
            for row_number, row_values in enumerate(rows, start=2):
                if not any(value is not None for value in row_values):
                    continue
                record_index += 1
                raw = {
                    header: row_values[index] if index < len(row_values) else None
                    for index, header in enumerate(headers)
                }
                records.append(
                    _with_provenance(
                        source,
                        normalize_record(raw),
                        record_index,
                        row=row_number,
                        sheet=worksheet.title,
                    )
                )
    finally:
        workbook.close()

    return records


def load_structured_records(source: SourceConfig, path: Path) -> List[Dict[str, Any]]:
    if source.source_type == "json":
        return load_json_records(source, path)
    if source.source_type == "csv":
        return load_csv_records(source, path)
    if source.source_type == "xlsx":
        return load_xlsx_records(source, path)
    raise ValueError(f"Unsupported structured source_type: {source.source_type}")


def build_structured_chunks(
    source: SourceConfig,
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        visible = {key: value for key, value in record.items() if key != "_provenance"}
        provenance = record.get("_provenance", {})
        text = json.dumps(visible, ensure_ascii=False, sort_keys=True)
        chunks.append(
            {
                "source": source.citation_name,
                "page_start": index,
                "page_end": index,
                "chunk": 1,
                "text": text,
                "chunk_id": f"{source.source_id}:v{source.version}:record{index:06d}",
                "source_id": source.source_id,
                "source_version": source.version,
                "display_name": source.display_name,
                "authority": source.authority,
                "topics": list(source.topics),
                "sequence": index,
                "section": "structured record",
                "record_index": index,
                "record_provenance": provenance,
            }
        )
    return chunks
