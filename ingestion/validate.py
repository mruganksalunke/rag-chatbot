from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapters.json_adapter import validate_json_schema
from .models import SourceConfig, ValidationReport


def validate_source_file(source: SourceConfig, path: Path) -> ValidationReport:
    report = ValidationReport(source_id=source.source_id)

    if not path.exists():
        report.errors.append(f"Source file does not exist: {path}")
        return report
    if not path.is_file():
        report.errors.append(f"Source path is not a file: {path}")
        return report
    if path.stat().st_size == 0:
        report.errors.append("Source file is empty.")
        return report

    expected_suffix = ".pdf" if source.source_type == "pdf" else ".json"
    if path.suffix.lower() != expected_suffix:
        report.errors.append(
            f"source_type '{source.source_type}' expects a {expected_suffix} file."
        )

    report.stats["bytes"] = path.stat().st_size
    return report


def validate_pdf_output(
    source: SourceConfig,
    pages: List[Dict],
    chunks: List[Dict],
) -> ValidationReport:
    report = ValidationReport(source_id=source.source_id)
    report.stats.update(
        {
            "pages": len(pages),
            "chunks": len(chunks),
            "nonempty_pages": sum(bool(page.get("text")) for page in pages),
        }
    )

    if not pages:
        report.errors.append("PDF contains no pages.")
        return report

    indexable_pages = [
        page for page in pages if page.get("page") not in set(source.skip_pages)
    ]
    nonempty_indexable = [page for page in indexable_pages if page.get("text")]

    if not nonempty_indexable:
        report.errors.append(
            "No extractable text was found on any indexable PDF page. "
            "This may be a scanned/image-only PDF."
        )

    empty_count = len(indexable_pages) - len(nonempty_indexable)
    if empty_count:
        report.warnings.append(
            f"{empty_count} indexable page(s) contained no extractable text."
        )

    if not chunks:
        report.errors.append("No RAG chunks were created from the PDF.")

    _validate_chunk_identity(chunks, report)
    return report


def validate_json_output(
    source: SourceConfig,
    data: Any,
    chunks: Optional[List[Dict]] = None,
) -> ValidationReport:
    report = ValidationReport(source_id=source.source_id)

    if not isinstance(data, (list, dict)):
        report.errors.append("JSON source must contain a top-level list or object.")
        return report

    report.stats["records"] = len(data) if isinstance(data, list) else 1
    schema_errors = validate_json_schema(source, data)
    report.errors.extend(schema_errors)

    if chunks is not None:
        report.stats["chunks"] = len(chunks)
        _validate_chunk_identity(chunks, report)

    return report


def _validate_chunk_identity(chunks: List[Dict], report: ValidationReport) -> None:
    ids = [chunk.get("chunk_id") for chunk in chunks]
    if any(not chunk_id for chunk_id in ids):
        report.errors.append("Every chunk must have a non-empty chunk_id.")

    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        report.errors.append(
            "Duplicate chunk_id value(s): " + ", ".join(duplicates[:10])
        )

    sequences = [chunk.get("sequence") for chunk in chunks]
    expected = list(range(1, len(chunks) + 1))
    if sequences != expected:
        report.errors.append(
            "Chunk sequence must be contiguous and ordered from 1..N within each source."
        )

    empty = [chunk.get("chunk_id") for chunk in chunks if not chunk.get("text")]
    if empty:
        report.errors.append(
            f"{len(empty)} chunk(s) have empty text."
        )
