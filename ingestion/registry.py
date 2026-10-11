from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .models import SourceConfig


DEFAULT_REGISTRY = Path("source_registry.json")
DEFAULT_DOCUMENTS_DIR = Path("documents")
DEFAULT_STRUCTURED_DIR = Path("structured_data")
STRUCTURED_SUFFIXES = {
    ".json": "json",
    ".csv": "csv",
    ".xlsx": "xlsx",
}


def _resolve_registry_path(
    project_root: Path,
    registry_path: Optional[Path] = None,
) -> Path:
    registry_path = registry_path or DEFAULT_REGISTRY
    if not registry_path.is_absolute():
        registry_path = project_root / registry_path
    return registry_path


def _read_registry_payload(registry_path: Path) -> Dict:
    if not registry_path.exists():
        return {"sources": []}

    with registry_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if isinstance(raw, list):
        return {"sources": raw}

    if isinstance(raw, dict) and isinstance(raw.get("sources"), list):
        return raw

    raise ValueError(
        "source_registry.json must be a list or an object with a 'sources' list."
    )


def _atomic_write_registry(registry_path: Path, payload: Dict) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=registry_path.parent,
        prefix=registry_path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        temp_path = Path(handle.name)
    temp_path.replace(registry_path)


def _normalize_registry_path(value: str) -> str:
    return Path(value).as_posix().lstrip("./")


def _source_id_from_stem(stem: str) -> str:
    value = stem.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")
    return value or "source"


def _unique_source_id(base_id: str, used_ids: set[str]) -> str:
    if base_id not in used_ids:
        return base_id
    counter = 2
    while f"{base_id}_{counter}" in used_ids:
        counter += 1
    return f"{base_id}_{counter}"


def _display_name_from_stem(stem: str) -> str:
    words = re.sub(r"[_-]+", " ", stem).strip()
    words = re.sub(r"\s+", " ", words)
    return words.title() if words else "Untitled Source"


def _relative_path(project_root: Path, source_path: Path) -> str:
    return source_path.resolve().relative_to(project_root.resolve()).as_posix()


def build_default_pdf_registry_entry(
    project_root: Path,
    pdf_path: Path,
    used_ids: set[str],
) -> Dict:
    source_id = _unique_source_id(_source_id_from_stem(pdf_path.stem), used_ids)
    return {
        "source_id": source_id,
        "path": _relative_path(project_root, pdf_path),
        "display_name": _display_name_from_stem(pdf_path.stem),
        "citation_name": pdf_path.name,
        "source_type": "pdf",
        "content_type": "mixed",
        "index_mode": "rag",
        "authority": "official_prose",
        "authoritative_for": [],
        "version": "auto",
        "active": True,
        "topics": [],
        "skip_pages": [],
    }


def build_default_structured_registry_entry(
    project_root: Path,
    source_path: Path,
    used_ids: set[str],
) -> Dict:
    source_type = STRUCTURED_SUFFIXES[source_path.suffix.lower()]
    source_id = _unique_source_id(_source_id_from_stem(source_path.stem), used_ids)
    return {
        "source_id": source_id,
        "path": _relative_path(project_root, source_path),
        "display_name": _display_name_from_stem(source_path.stem),
        "citation_name": source_path.name,
        "source_type": source_type,
        "content_type": "structured",
        "index_mode": "structured",
        "authority": "authoritative_structured",
        "authoritative_for": [],
        "version": "auto",
        "active": True,
        "topics": [],
        "schema": "auto",
        "skip_pages": [],
    }


def sync_registry_with_sources(
    project_root: Path,
    registry_path: Optional[Path] = None,
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
    structured_dir: Path = DEFAULT_STRUCTURED_DIR,
) -> List[Dict]:
    """
    Auto-register ordinary maintainer additions.

    - PDFs placed under documents/ become RAG sources.
    - JSON/CSV/XLSX files placed under structured_data/ become structured sources.

    Existing registry entries are never rewritten, removed, or deactivated.
    The registry remains the internal source manifest; maintainers normally do
    not need to edit it by hand.
    """
    project_root = project_root.resolve()
    registry_path = _resolve_registry_path(project_root, registry_path)
    payload = _read_registry_payload(registry_path)
    raw_sources = payload["sources"]

    registered_paths = {
        _normalize_registry_path(str(item.get("path", "")))
        for item in raw_sources
        if isinstance(item, dict) and item.get("path")
    }
    used_ids = {
        str(item.get("source_id", "")).strip()
        for item in raw_sources
        if isinstance(item, dict) and item.get("source_id")
    }

    discovered: List[Dict] = []

    document_root = documents_dir if documents_dir.is_absolute() else project_root / documents_dir
    if document_root.exists():
        pdf_files = sorted(
            (path for path in document_root.rglob("*.pdf") if path.is_file()),
            key=lambda path: path.as_posix().lower(),
        )
        for source_path in pdf_files:
            relative = _normalize_registry_path(_relative_path(project_root, source_path))
            if relative in registered_paths:
                continue
            entry = build_default_pdf_registry_entry(project_root, source_path, used_ids)
            raw_sources.append(entry)
            registered_paths.add(relative)
            used_ids.add(entry["source_id"])
            discovered.append({
                "source_id": entry["source_id"],
                "path": entry["path"],
                "citation_name": entry["citation_name"],
                "source_type": entry["source_type"],
                "index_mode": entry["index_mode"],
            })

    structured_root = structured_dir if structured_dir.is_absolute() else project_root / structured_dir
    if structured_root.exists():
        structured_files = sorted(
            (
                path
                for path in structured_root.rglob("*")
                if path.is_file()
                and path.suffix.lower() in STRUCTURED_SUFFIXES
                and not path.name.startswith("~$")
            ),
            key=lambda path: path.as_posix().lower(),
        )
        for source_path in structured_files:
            relative = _normalize_registry_path(_relative_path(project_root, source_path))
            if relative in registered_paths:
                continue
            entry = build_default_structured_registry_entry(project_root, source_path, used_ids)
            raw_sources.append(entry)
            registered_paths.add(relative)
            used_ids.add(entry["source_id"])
            discovered.append({
                "source_id": entry["source_id"],
                "path": entry["path"],
                "citation_name": entry["citation_name"],
                "source_type": entry["source_type"],
                "index_mode": entry["index_mode"],
            })

    if discovered:
        _atomic_write_registry(registry_path, payload)

    return discovered


# Backward-compatible name used by the v8.1 pipeline.
def sync_registry_with_documents(
    project_root: Path,
    registry_path: Optional[Path] = None,
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
) -> List[Dict]:
    return sync_registry_with_sources(
        project_root=project_root,
        registry_path=registry_path,
        documents_dir=documents_dir,
    )


def load_registry(
    project_root: Path,
    registry_path: Optional[Path] = None,
) -> List[SourceConfig]:
    registry_path = _resolve_registry_path(project_root, registry_path)
    if not registry_path.exists():
        raise FileNotFoundError(f"Source registry not found: {registry_path}")

    payload = _read_registry_payload(registry_path)
    raw_sources = payload["sources"]
    sources = [SourceConfig.from_dict(item) for item in raw_sources]

    source_ids = [source.source_id for source in sources]
    duplicates = sorted({item for item in source_ids if source_ids.count(item) > 1})
    if duplicates:
        raise ValueError("Duplicate source_id values in registry: " + ", ".join(duplicates))
    return sources


def select_sources(
    sources: Iterable[SourceConfig],
    source_ids: Optional[Iterable[str]] = None,
    include_inactive: bool = False,
) -> List[SourceConfig]:
    sources = list(sources)
    requested = set(source_ids or [])
    if requested:
        known = {source.source_id for source in sources}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError("Unknown source_id value(s): " + ", ".join(unknown))

    selected = []
    for source in sources:
        if requested and source.source_id not in requested:
            continue
        if not include_inactive and not source.active:
            continue
        selected.append(source)
    return selected
