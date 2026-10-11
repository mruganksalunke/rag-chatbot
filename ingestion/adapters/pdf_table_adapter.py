from __future__ import annotations

import logging
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..models import SourceConfig


PDF_TABLE_FORMAT_VERSION = "8.3.1"
GENERIC_SECTION_HEADINGS = {
    "description",
    "tasks",
    "tests",
    "available languages",
    "notable publications",
    "publications",
    "references",
    "notes",
}


@dataclass
class _ActiveTable:
    dataset_id: str
    display_name: str
    section_heading: Optional[str]
    context_text: Optional[str]
    context_terms: List[str]
    headers: List[str]
    original_headers: List[str]
    width: int
    records: List[Dict[str, Any]]
    pages: List[int]
    segments: List[Dict[str, Any]]


def _clean_line(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text


def _clean_multiline_cell(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).replace("\u00a0", " ").strip()
    if not text:
        return None

    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None

    output = lines[0]
    for line in lines[1:]:
        if output.endswith("-"):
            output += line
            continue

        previous_token = output.split()[-1] if output.split() else ""
        next_token = line.split()[0] if line.split() else ""
        common_words = {"and", "or", "of", "in", "to", "for", "the", "a", "an", "by"}
        if (
            previous_token.isalpha()
            and len(previous_token) >= 6
            and next_token.isalpha()
            and next_token[:1].islower()
            and len(next_token) <= 4
            and next_token.casefold() not in common_words
        ):
            output += line
        elif (
            re.fullmatch(r"[A-Za-z_]{6,}", previous_token)
            and re.match(r"^[a-z](?:[-_]|$)", next_token)
        ):
            output += line
        else:
            output += " " + line

    output = re.sub(r"\s+", " ", output).strip()
    return output or None


def _field_name(value: Any, index: int) -> str:
    text = _clean_multiline_cell(value) or f"column_{index}"
    text = text.strip("[](){} ")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    if not text:
        text = f"column_{index}"
    if text[0].isdigit():
        text = "field_" + text
    return text


def _normalize_rows(rows: Sequence[Sequence[Any]], width: int) -> List[List[Optional[str]]]:
    normalized: List[List[Optional[str]]] = []
    for row in rows:
        values = [
            _clean_multiline_cell(row[index] if index < len(row) else None)
            for index in range(width)
        ]
        if any(value is not None for value in values):
            normalized.append(values)
    return normalized


def _stitch_wrapped_rows(rows: List[List[Optional[str]]]) -> List[List[Optional[str]]]:
    """
    Join visual continuation lines that pdfplumber sometimes emits as a new
    row with an empty key column. This keeps a wrapped cell such as
    "Digit-Symbol" / "Substitution Test" in one logical record.
    """
    output: List[List[Optional[str]]] = []
    for row in rows:
        nonempty = [index for index, value in enumerate(row) if value not in {None, ""}]
        if output and row and row[0] in {None, ""} and nonempty:
            previous = output[-1]
            for index in nonempty:
                value = row[index]
                if value is None:
                    continue
                if previous[index]:
                    previous[index] = f"{previous[index]} {value}".strip()
                else:
                    previous[index] = value
            continue
        output.append(row)
    return output


def _merge_leading_continuations_into_active(
    active: _ActiveTable,
    rows: List[List[Optional[str]]],
    page_number: int,
    table_index: int,
) -> List[List[Optional[str]]]:
    """
    Merge continuation rows that begin a headerless continuation fragment into
    the final logical record of the active table.

    pdfplumber can split one visual row across a page boundary. In that case
    the new page may start with a sparse row whose key/first column is blank
    but one or more later columns contain the rest of the previous row.
    Within-table stitching cannot catch this because the fragment begins with
    the continuation row.

    This rule is deliberately structural rather than dataset-specific:
    only leading rows with a blank first column are eligible, and they are
    merged column-by-column into the immediately preceding active record.
    """
    remaining = list(rows)
    while remaining and active.records:
        row = remaining[0]
        if not row or row[0] not in {None, ""}:
            break

        nonempty = [
            index
            for index, value in enumerate(row)
            if value not in {None, ""}
        ]
        if not nonempty:
            remaining.pop(0)
            continue

        previous = active.records[-1]
        for index in nonempty:
            if index >= len(active.headers):
                continue
            header = active.headers[index]
            value = row[index]
            if value is None:
                continue
            if previous.get(header):
                previous[header] = f"{previous[header]} {value}".strip()
            else:
                previous[header] = value

        provenance = previous.setdefault("_provenance", {})
        pages = list(provenance.get("pages") or [])
        original_page = provenance.get("page")
        if original_page is not None and original_page not in pages:
            pages.append(original_page)
        if page_number not in pages:
            pages.append(page_number)
        provenance["pages"] = sorted(pages)
        provenance["page_end"] = page_number
        provenance["continued_table_index"] = table_index

        remaining.pop(0)

    return remaining


def _header_candidate(row: Sequence[Any]) -> Tuple[bool, List[str], List[str], List[str]]:
    cleaned = [_clean_multiline_cell(value) for value in row]
    reasons: List[str] = []
    if len(cleaned) < 2:
        return False, [], [], ["fewer than two columns"]
    if any(value is None for value in cleaned):
        return False, [], [], ["header contains blank cells"]

    assert all(value is not None for value in cleaned)
    values = [str(value) for value in cleaned]

    if any(value.strip() == "?" for value in values):
        reasons.append("header contains placeholder values")
    if any(re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:-\d+)?", value.strip()) for value in values):
        reasons.append("header contains numeric-looking values")
    if any(len(value) > 80 or len(value.split()) > 8 for value in values):
        reasons.append("header cell is too long to be a field label")
    alpha_count = sum(bool(re.search(r"[A-Za-z]", value)) for value in values)
    if alpha_count < max(2, int(0.6 * len(values))):
        reasons.append("too few label-like header cells")

    fields = [_field_name(value, index + 1) for index, value in enumerate(values)]
    if any(field.startswith("column_") for field in fields):
        reasons.append("generated placeholder header")
    if len(set(fields)) != len(fields):
        reasons.append("duplicate normalized headers")

    return not reasons, fields, values, reasons


def _row_fill_ratio(rows: Sequence[Sequence[Optional[str]]], width: int) -> float:
    if not rows or width <= 0:
        return 0.0
    filled = sum(value not in {None, ""} for row in rows for value in row[:width])
    return filled / (len(rows) * width)


def _slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")
    return value or "table"


def _extract_acronyms(text: str) -> List[str]:
    terms: List[str] = []
    for match in re.findall(r"\(([A-Z][A-Z0-9-]{1,15})\)", text or ""):
        if match not in terms:
            terms.append(match)
    prefix = re.match(r"^([A-Z][A-Z0-9-]{1,15})\s*[:\-]", text or "")
    if prefix and prefix.group(1) not in terms:
        terms.append(prefix.group(1))
    return terms


def _context_terms(section_heading: Optional[str], nearby_text: Optional[str], source: SourceConfig) -> List[str]:
    candidates: List[str] = []
    base_values: List[str] = []
    if section_heading:
        cleaned_heading = _clean_line(section_heading)
        # A bare one-word heading such as "Executive" can collide with a
        # field value like "Executive Function". Require the more explicit
        # section phrase instead of a generic token.
        if len(cleaned_heading.split()) == 1:
            base_values.append(f"{cleaned_heading} battery")
        else:
            base_values.append(cleaned_heading)
        base_values.extend(_extract_acronyms(cleaned_heading))
    if nearby_text:
        base_values.append(nearby_text)
    if not section_heading:
        base_values.append(source.display_name)

    for value in base_values:
        if value:
            candidates.append(_clean_line(value))
            candidates.extend(_extract_acronyms(value))

    if nearby_text:
        for match in re.findall(r"\[(?:Battery|Batteries)\s*:\s*([^\]]+)\]", nearby_text, flags=re.I):
            candidates.append(_clean_line(match))
            for token in re.split(r"[+,/]", match):
                token = _clean_line(token)
                if token:
                    candidates.append(token)

    output: List[str] = []
    seen = set()
    for value in candidates:
        normalized = value.casefold()
        if len(value) < 2 or normalized in seen:
            continue
        seen.add(normalized)
        output.append(value)
    return output[:12]


def _group_words_into_lines(page) -> List[Dict[str, Any]]:
    try:
        words = page.extract_words(extra_attrs=["size"])
    except TypeError:
        words = page.extract_words()

    if not words:
        return []

    size_values = [float(word.get("size", 0) or 0) for word in words]
    median_size = statistics.median(size_values) if size_values else 0.0

    buckets: Dict[float, List[Dict[str, Any]]] = {}
    for word in words:
        buckets.setdefault(round(float(word.get("top", 0.0)), 1), []).append(word)

    lines: List[Dict[str, Any]] = []
    for top, items in sorted(buckets.items()):
        items = sorted(items, key=lambda item: float(item.get("x0", 0.0)))
        text = _clean_line(" ".join(str(item.get("text", "")) for item in items))
        if not text:
            continue
        size = max(float(item.get("size", median_size) or median_size) for item in items)
        lines.append(
            {
                "top": top,
                "bottom": max(float(item.get("bottom", top)) for item in items),
                "size": size,
                "text": text,
                "prominent": size >= max(12.5, median_size + 1.2),
            }
        )
    return lines


def _section_heading_between(
    lines: Sequence[Dict[str, Any]],
    lower_top: float,
    upper_top: float,
) -> Optional[str]:
    candidates = []
    for line in lines:
        if not (lower_top <= float(line["top"]) < upper_top):
            continue
        if not line.get("prominent"):
            continue
        text = _clean_line(line.get("text", ""))
        if text.casefold() in GENERIC_SECTION_HEADINGS:
            continue
        if len(text) > 140:
            continue
        candidates.append(text)
    return candidates[-1] if candidates else None


def _nearby_text_before_table(
    lines: Sequence[Dict[str, Any]],
    table_top: float,
    limit: int = 3,
) -> Optional[str]:
    values = [
        _clean_line(line.get("text", ""))
        for line in lines
        if float(line.get("bottom", 0.0)) <= table_top + 1
        and _clean_line(line.get("text", ""))
    ]
    if not values:
        return None
    return " | ".join(values[-limit:])


def _build_record(
    source: SourceConfig,
    headers: Sequence[str],
    row: Sequence[Optional[str]],
    record_index: int,
    page_number: int,
    table_index: int,
    table_row: int,
) -> Dict[str, Any]:
    record = {
        header: (row[index] if index < len(row) else None)
        for index, header in enumerate(headers)
    }
    record["_provenance"] = {
        "source_id": source.source_id,
        "source": source.citation_name,
        "record_index": record_index,
        "page": page_number,
        "table_index": table_index,
        "table_row": table_row,
    }
    return record


def _finalize_table(active: Optional[_ActiveTable]) -> Optional[Dict[str, Any]]:
    if active is None:
        return None

    width = active.width
    visible_rows = [
        [record.get(header) for header in active.headers]
        for record in active.records
    ]
    fill_ratio = _row_fill_ratio(visible_rows, width)
    record_count = len(active.records)

    reasons: List[str] = []
    if record_count < 2:
        reasons.append("fewer than two logical data rows")
    if fill_ratio < 0.30:
        reasons.append("table is too sparse")
    if width < 2:
        reasons.append("fewer than two columns")

    accepted = not reasons
    confidence = 0.0
    if accepted:
        confidence = 0.85
        if record_count >= 4:
            confidence += 0.05
        if fill_ratio >= 0.60:
            confidence += 0.05
        if len(active.segments) >= 2:
            confidence += 0.03
        confidence = min(confidence, 0.98)

    return {
        "dataset_id": active.dataset_id,
        "display_name": active.display_name,
        "section_heading": active.section_heading,
        "context_text": active.context_text,
        "context_terms": active.context_terms,
        "headers": active.headers,
        "original_headers": active.original_headers,
        "records": active.records,
        "pages": sorted(set(active.pages)),
        "segments": active.segments,
        "record_count": record_count,
        "field_count": width,
        "fill_ratio": round(fill_ratio, 4),
        "confidence": round(confidence, 4),
        "confidence_label": "high" if confidence >= 0.85 else "low",
        "accepted": accepted and confidence >= 0.85,
        "rejection_reasons": reasons,
    }


def extract_pdf_table_datasets(source: SourceConfig, pdf_path: Path) -> Dict[str, Any]:
    """
    Conservatively detect self-describing tables in a text PDF.

    The prose path is untouched. Only tables with an explicit, label-like header
    and at least two logical rows are published. Headerless fragments may be
    merged as continuations only when they immediately follow the active table
    on the same/next page and have the same width.
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError(
            "Mixed-PDF table extraction requires pdfplumber. Install it with: pip install pdfplumber"
        ) from exc

    # Some PDFs contain incomplete font descriptors that pdfminer logs loudly
    # even though text/table extraction succeeds. Keep ingestion output focused
    # on actionable source warnings.
    logging.getLogger("pdfminer.pdffont").setLevel(logging.ERROR)

    candidates: List[Dict[str, Any]] = []
    finalized: List[Dict[str, Any]] = []
    active: Optional[_ActiveTable] = None
    active_section: Optional[str] = None
    dataset_counter = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            lines = _group_words_into_lines(page)
            tables = sorted(page.find_tables(), key=lambda table: float(table.bbox[1]))
            cursor_top = 0.0

            for table_index, table in enumerate(tables, start=1):
                table_top = float(table.bbox[1])
                new_heading = _section_heading_between(lines, cursor_top, table_top)
                if new_heading:
                    if active is not None and new_heading != active.section_heading:
                        finalized_item = _finalize_table(active)
                        if finalized_item:
                            finalized.append(finalized_item)
                        active = None
                    active_section = new_heading

                raw_rows = table.extract() or []
                width = max((len(row) for row in raw_rows if row), default=0)
                candidate_summary: Dict[str, Any] = {
                    "page": page_number,
                    "table_index": table_index,
                    "bbox": [round(float(value), 3) for value in table.bbox],
                    "rows": len(raw_rows),
                    "columns": width,
                    "section_heading": active_section,
                }

                if width < 2 or not raw_rows:
                    candidate_summary.update(
                        {"accepted": False, "reason": "not a multi-column table"}
                    )
                    candidates.append(candidate_summary)
                    # One-column boxes are often page-layout containers rather
                    # than semantic tables; do not let them hide a nearby
                    # section heading from the next real table.
                    continue

                normalized_rows = _normalize_rows(raw_rows, width)
                if not normalized_rows:
                    candidate_summary.update(
                        {"accepted": False, "reason": "no non-empty rows"}
                    )
                    candidates.append(candidate_summary)
                    cursor_top = float(table.bbox[3])
                    continue

                is_header, headers, original_headers, header_reasons = _header_candidate(
                    normalized_rows[0]
                )

                if is_header:
                    if active is not None:
                        finalized_item = _finalize_table(active)
                        if finalized_item:
                            finalized.append(finalized_item)
                        active = None

                    dataset_counter += 1
                    nearby_text = _nearby_text_before_table(lines, table_top)
                    section = active_section or source.display_name
                    base_id = f"{source.source_id}__{_slug(section)}__table_{dataset_counter}"
                    display_name = f"{source.display_name} - {section}"
                    data_rows = _stitch_wrapped_rows(normalized_rows[1:])
                    records: List[Dict[str, Any]] = []
                    for row_offset, row in enumerate(data_rows, start=2):
                        records.append(
                            _build_record(
                                source,
                                headers,
                                row,
                                len(records) + 1,
                                page_number,
                                table_index,
                                row_offset,
                            )
                        )

                    active = _ActiveTable(
                        dataset_id=base_id,
                        display_name=display_name,
                        section_heading=active_section,
                        context_text=nearby_text,
                        context_terms=_context_terms(active_section, nearby_text, source),
                        headers=headers,
                        original_headers=original_headers,
                        width=width,
                        records=records,
                        pages=[page_number],
                        segments=[
                            {
                                "page": page_number,
                                "table_index": table_index,
                                "header": True,
                            }
                        ],
                    )
                    candidate_summary.update(
                        {
                            "accepted": True,
                            "reason": "explicit header candidate",
                            "dataset_id": base_id,
                            "headers": headers,
                        }
                    )
                else:
                    can_continue = (
                        active is not None
                        and active.width == width
                        and active.pages
                        and page_number - max(active.pages) <= 1
                        and (not active_section or active.section_heading == active_section)
                    )
                    if can_continue:
                        data_rows = _stitch_wrapped_rows(normalized_rows)
                        data_rows = _merge_leading_continuations_into_active(
                            active,
                            data_rows,
                            page_number,
                            table_index,
                        )
                        start_index = len(active.records)
                        for row_offset, row in enumerate(data_rows, start=1):
                            active.records.append(
                                _build_record(
                                    source,
                                    active.headers,
                                    row,
                                    start_index + row_offset,
                                    page_number,
                                    table_index,
                                    row_offset,
                                )
                            )
                        active.pages.append(page_number)
                        active.segments.append(
                            {
                                "page": page_number,
                                "table_index": table_index,
                                "header": False,
                            }
                        )
                        candidate_summary.update(
                            {
                                "accepted": True,
                                "reason": "merged continuation fragment",
                                "dataset_id": active.dataset_id,
                            }
                        )
                    else:
                        candidate_summary.update(
                            {
                                "accepted": False,
                                "reason": "; ".join(header_reasons) or "headerless fragment",
                            }
                        )

                candidates.append(candidate_summary)
                cursor_top = float(table.bbox[3])

            trailing_heading = _section_heading_between(lines, cursor_top, float(page.height) + 1)
            if trailing_heading:
                if active is not None and trailing_heading != active.section_heading:
                    finalized_item = _finalize_table(active)
                    if finalized_item:
                        finalized.append(finalized_item)
                    active = None
                active_section = trailing_heading

    finalized_item = _finalize_table(active)
    if finalized_item:
        finalized.append(finalized_item)

    published = [item for item in finalized if item.get("accepted")]
    rejected = [item for item in finalized if not item.get("accepted")]

    return {
        "format_version": PDF_TABLE_FORMAT_VERSION,
        "source_id": source.source_id,
        "source": source.citation_name,
        "candidate_segments": candidates,
        "datasets": published,
        "rejected_datasets": rejected,
        "stats": {
            "candidate_segments": len(candidates),
            "published_datasets": len(published),
            "rejected_datasets": len(rejected),
            "published_records": sum(item.get("record_count", 0) for item in published),
        },
    }
