from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .adapters import build_json_chunks, build_pdf_chunks, load_json_source
from .embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_chunks,
    load_embedding_cache,
    save_embedding_cache,
)
from .models import SourceConfig, ValidationReport
from .registry import load_registry, select_sources, sync_registry_with_documents
from .validate import (
    validate_json_output,
    validate_pdf_output,
    validate_source_file,
)


STATE_FILE = Path("stores/ingestion_state.json")
REPORT_FILE = Path("stores/last_ingestion_report.json")
COMBINED_DOCUMENT_STORE = Path("stores/documents.json")
COMBINED_EMBEDDINGS = Path("stores/embeddings.npy")
COMBINED_CHUNK_INDEX = Path("stores/chunk_index.json")
LEGACY_CHUNKS = Path("processed_chunks.json")
LEGACY_EMBEDDINGS = Path("embeddings.npy")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        temp_path = Path(handle.name)
    temp_path.replace(path)


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=path.stem + ".",
        suffix=".npy",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
    try:
        np.save(temp_path, array)
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def load_state(project_root: Path) -> Dict[str, Any]:
    path = project_root / STATE_FILE
    if not path.exists():
        return {"schema_version": 1, "sources": {}}
    with path.open("r", encoding="utf-8") as handle:
        state = json.load(handle)
    if not isinstance(state, dict) or not isinstance(state.get("sources", {}), dict):
        raise ValueError(f"Invalid ingestion state file: {path}")
    state.setdefault("schema_version", 1)
    state.setdefault("sources", {})
    return state


def source_cache_paths(project_root: Path, source: SourceConfig) -> Dict[str, Path]:
    return {
        "chunks": project_root / "stores" / "documents" / f"{source.source_id}.json",
        "structured": project_root / "stores" / "structured" / f"{source.source_id}.json",
        "embeddings": project_root / "stores" / "embeddings" / f"{source.source_id}.npy",
        "embedding_ids": project_root / "stores" / "embeddings" / f"{source.source_id}.chunk_ids.json",
    }


def source_needs_rag(source: SourceConfig) -> bool:
    return source.index_mode in {"rag", "both"}


def source_needs_structured(source: SourceConfig) -> bool:
    return source.index_mode in {"structured", "both"}


def source_is_current(
    source: SourceConfig,
    state_entry: Dict[str, Any],
    content_hash: str,
    config_hash: str,
    cache_paths: Dict[str, Path],
    embedding_model: str,
) -> bool:
    if not state_entry:
        return False
    if state_entry.get("content_hash") != content_hash:
        return False
    if state_entry.get("config_hash") != config_hash:
        return False

    if source_needs_rag(source):
        if not cache_paths["chunks"].exists():
            return False
        if not cache_paths["embeddings"].exists():
            return False
        if not cache_paths["embedding_ids"].exists():
            return False
        if state_entry.get("embedding_model") != embedding_model:
            return False

    if source_needs_structured(source) and not cache_paths["structured"].exists():
        return False

    return state_entry.get("status") == "ready"


def process_source(
    project_root: Path,
    source: SourceConfig,
    state_entry: Dict[str, Any],
    embedding_model: str,
    force: bool = False,
    force_embed: bool = False,
    no_embed: bool = False,
    validate_only: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    source_path = source.resolved_path(project_root)
    caches = source_cache_paths(project_root, source)

    file_report = validate_source_file(source, source_path)
    if not file_report.ok:
        return (
            {
                "source_id": source.source_id,
                "action": "failed",
                "validation": file_report.to_dict(),
            },
            state_entry,
        )

    content_hash = sha256_file(source_path)
    config_hash = sha256_json(source.config_fingerprint_payload())

    current = source_is_current(
        source,
        state_entry,
        content_hash,
        config_hash,
        caches,
        embedding_model,
    )

    if current and not force and not force_embed and not validate_only:
        return (
            {
                "source_id": source.source_id,
                "action": "unchanged",
                "validation": {
                    "source_id": source.source_id,
                    "ok": True,
                    "errors": [],
                    "warnings": [],
                    "stats": {
                        "chunks": state_entry.get("chunk_count", 0),
                        "records": state_entry.get("record_count", 0),
                    },
                },
            },
            state_entry,
        )

    chunks: List[Dict] = []
    structured_data: Any = None
    report: ValidationReport
    record_count = 0

    # If only embeddings are being forced and the extraction cache is valid,
    # avoid reparsing the source file.
    can_reuse_chunks = (
        force_embed
        and not force
        and state_entry.get("content_hash") == content_hash
        and state_entry.get("config_hash") == config_hash
        and caches["chunks"].exists()
    )

    if can_reuse_chunks and source_needs_rag(source):
        with caches["chunks"].open("r", encoding="utf-8") as handle:
            chunks = json.load(handle)
        report = ValidationReport(
            source_id=source.source_id,
            stats={"chunks": len(chunks), "reused_chunk_cache": True},
        )
    elif source.source_type == "pdf":
        output = build_pdf_chunks(source, source_path)
        chunks = output["chunks"] if source_needs_rag(source) else []
        report = validate_pdf_output(source, output["pages"], chunks)
    elif source.source_type == "json":
        structured_data = load_json_source(source_path)
        record_count = len(structured_data) if isinstance(structured_data, list) else 1
        if source_needs_rag(source):
            chunks = build_json_chunks(source, structured_data)
        report = validate_json_output(
            source,
            structured_data,
            chunks if source_needs_rag(source) else None,
        )
    else:
        raise ValueError(f"No adapter for source_type={source.source_type}")

    if not report.ok:
        return (
            {
                "source_id": source.source_id,
                "action": "failed",
                "validation": report.to_dict(),
            },
            state_entry,
        )

    if validate_only:
        return (
            {
                "source_id": source.source_id,
                "action": "validated",
                "validation": report.to_dict(),
            },
            state_entry,
        )

    # Persist normalized per-source stores only after successful validation.
    if source_needs_rag(source) and not can_reuse_chunks:
        atomic_write_json(caches["chunks"], chunks)

    if source_needs_structured(source):
        if structured_data is None:
            if source.source_type == "json":
                structured_data = load_json_source(source_path)
            else:
                # Phase 8.1 supports structured publication from JSON only.
                raise ValueError(
                    f"Structured publication for {source.source_type} is not supported yet."
                )
        atomic_write_json(caches["structured"], structured_data)

    if source_needs_rag(source):
        if no_embed:
            embedding_action = "skipped (--no-embed)"
        else:
            should_embed = (
                force
                or force_embed
                or not current
                or state_entry.get("embedding_model") != embedding_model
            )
            if should_embed:
                embeddings = embed_chunks(chunks, model=embedding_model)
                save_embedding_cache(
                    caches["embeddings"],
                    caches["embedding_ids"],
                    embeddings,
                    [chunk["chunk_id"] for chunk in chunks],
                )
                embedding_action = f"embedded {len(chunks)} chunk(s)"
            else:
                embedding_action = "reused"
    else:
        embedding_action = "not applicable"

    new_state = {
        "source_id": source.source_id,
        "status": "ready" if not no_embed or not source_needs_rag(source) else "processed_unpublished",
        "active": source.active,
        "source_type": source.source_type,
        "content_type": source.content_type,
        "index_mode": source.index_mode,
        "version": source.version,
        "citation_name": source.citation_name,
        "content_hash": content_hash,
        "config_hash": config_hash,
        "embedding_model": (
            embedding_model if source_needs_rag(source) and not no_embed else state_entry.get("embedding_model")
        ),
        "chunk_count": len(chunks),
        "record_count": record_count,
        "last_successful_ingestion": utc_now(),
    }

    action = "re-embedded" if can_reuse_chunks and force_embed else (
        "updated" if state_entry else "new"
    )

    return (
        {
            "source_id": source.source_id,
            "action": action,
            "embedding_action": embedding_action,
            "validation": report.to_dict(),
        },
        new_state,
    )


def load_source_chunks(project_root: Path, source: SourceConfig) -> List[Dict]:
    path = source_cache_paths(project_root, source)["chunks"]
    if not path.exists():
        raise FileNotFoundError(
            f"Missing chunk cache for active RAG source '{source.source_id}': {path}"
        )
    with path.open("r", encoding="utf-8") as handle:
        chunks = json.load(handle)
    if not isinstance(chunks, list):
        raise ValueError(f"Invalid chunk cache: {path}")
    return chunks


def build_combined_active_store(
    project_root: Path,
    sources: Sequence[SourceConfig],
    embedding_model: str,
) -> Dict[str, Any]:
    combined_chunks: List[Dict] = []
    embedding_parts: List[np.ndarray] = []

    for source in sources:
        if not source.active or not source_needs_rag(source):
            continue

        chunks = load_source_chunks(project_root, source)
        caches = source_cache_paths(project_root, source)
        embeddings, chunk_ids = load_embedding_cache(
            caches["embeddings"],
            caches["embedding_ids"],
        )
        expected_ids = [chunk.get("chunk_id") for chunk in chunks]
        if chunk_ids != expected_ids:
            raise ValueError(
                f"Embedding/chunk ID mismatch for source '{source.source_id}'. "
                "Run ingestion for that source again."
            )
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embedding row count mismatch for source '{source.source_id}'."
            )

        combined_chunks.extend(chunks)
        embedding_parts.append(embeddings)

    if embedding_parts:
        dimensions = {part.shape[1] for part in embedding_parts if part.ndim == 2}
        if len(dimensions) != 1:
            raise ValueError(
                "Active sources have incompatible embedding dimensions. "
                "Re-embed them with the same model."
            )
        combined_embeddings = np.vstack(embedding_parts).astype(np.float32, copy=False)
    else:
        combined_embeddings = np.empty((0, 0), dtype=np.float32)

    if len(combined_chunks) != len(combined_embeddings):
        raise ValueError("Combined chunks and embeddings do not align.")

    # Modern stores.
    atomic_write_json(project_root / COMBINED_DOCUMENT_STORE, combined_chunks)
    atomic_save_npy(project_root / COMBINED_EMBEDDINGS, combined_embeddings)
    atomic_write_json(
        project_root / COMBINED_CHUNK_INDEX,
        [
            {
                "row": index,
                "chunk_id": chunk.get("chunk_id"),
                "source_id": chunk.get("source_id"),
                "source": chunk.get("source"),
                "sequence": chunk.get("sequence"),
            }
            for index, chunk in enumerate(combined_chunks)
        ],
    )

    # Backward-compatible publication: current search.py/chatbot.py continue
    # to work unchanged during Phase 8.1.
    atomic_write_json(project_root / LEGACY_CHUNKS, combined_chunks)
    atomic_save_npy(project_root / LEGACY_EMBEDDINGS, combined_embeddings)

    return {
        "chunks": len(combined_chunks),
        "embedding_shape": list(combined_embeddings.shape),
        "embedding_model": embedding_model,
    }


def run_pipeline(
    project_root: Path,
    registry_path: Optional[Path] = None,
    source_ids: Optional[Iterable[str]] = None,
    force: bool = False,
    force_embed: bool = False,
    no_embed: bool = False,
    validate_only: bool = False,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> Dict[str, Any]:
    project_root = project_root.resolve()

    # Normal maintainer workflow: drop an approved PDF into documents/ and run
    # `python ingest.py`. The registry remains the internal source manifest, but
    # users no longer need to edit it for ordinary PDF additions.
    auto_registered_sources = sync_registry_with_documents(
        project_root=project_root,
        registry_path=registry_path,
    )

    sources = load_registry(project_root, registry_path)
    selected = select_sources(
        sources,
        source_ids=source_ids,
        include_inactive=bool(source_ids),
    )
    state = load_state(project_root)
    source_state = state.setdefault("sources", {})

    results = []
    failed = False

    for source in selected:
        if not source.active and not validate_only:
            results.append(
                {
                    "source_id": source.source_id,
                    "action": "inactive",
                    "validation": {
                        "source_id": source.source_id,
                        "ok": True,
                        "errors": [],
                        "warnings": [],
                        "stats": {},
                    },
                }
            )
            continue

        result, new_state = process_source(
            project_root=project_root,
            source=source,
            state_entry=source_state.get(source.source_id, {}),
            embedding_model=embedding_model,
            force=force,
            force_embed=force_embed,
            no_embed=no_embed,
            validate_only=validate_only,
        )
        results.append(result)
        if result["action"] == "failed":
            failed = True
        elif not validate_only:
            source_state[source.source_id] = new_state

    # Reflect active/inactive registry state for previously known sources.
    registry_by_id = {source.source_id: source for source in sources}
    for source_id, entry in source_state.items():
        if source_id in registry_by_id:
            entry["active"] = registry_by_id[source_id].active

    publication = None
    if not validate_only and not failed and not no_embed:
        publication = build_combined_active_store(
            project_root,
            sources,
            embedding_model,
        )

    state["last_run"] = utc_now()
    if not validate_only:
        atomic_write_json(project_root / STATE_FILE, state)

    report = {
        "run_at": utc_now(),
        "project_root": str(project_root),
        "embedding_model": embedding_model,
        "validate_only": validate_only,
        "no_embed": no_embed,
        "auto_registered_sources": auto_registered_sources,
        "sources": results,
        "publication": publication,
        "ok": not failed,
    }
    atomic_write_json(project_root / REPORT_FILE, report)
    return report


def print_report(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("PENNCNB SOURCE INGESTION")
    print("=" * 72)

    auto_registered = report.get("auto_registered_sources", [])
    if auto_registered:
        print("\nAuto-registered new PDF source(s):")
        for item in auto_registered:
            print(
                f"  {item['citation_name']} -> "
                f"source_id={item['source_id']}"
            )

    for item in report["sources"]:
        validation = item.get("validation", {})
        stats = validation.get("stats", {})
        print(f"\n{item['source_id']}: {item['action']}")
        if item.get("embedding_action"):
            print(f"  embeddings: {item['embedding_action']}")
        if stats:
            details = ", ".join(f"{key}={value}" for key, value in stats.items())
            print(f"  stats: {details}")
        for warning in validation.get("warnings", []):
            print(f"  WARNING: {warning}")
        for error in validation.get("errors", []):
            print(f"  ERROR: {error}")

    if report.get("publication"):
        publication = report["publication"]
        print("\nActive retrieval store published:")
        print(f"  chunks: {publication['chunks']}")
        print(f"  embeddings: {publication['embedding_shape']}")
        print("  compatibility outputs: processed_chunks.json, embeddings.npy")

    print("\nResult:", "PASS" if report["ok"] else "FAIL")
    print("Report: stores/last_ingestion_report.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Incrementally ingest and publish PennCNB knowledge sources."
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Project root (default: current directory).",
    )
    parser.add_argument(
        "--registry",
        default="source_registry.json",
        help="Registry path relative to project root.",
    )
    parser.add_argument(
        "--source",
        action="append",
        dest="source_ids",
        help="Process only this source_id. Repeat for multiple sources.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract and re-embed selected active sources even if unchanged.",
    )
    parser.add_argument(
        "--force-embed",
        action="store_true",
        help="Re-embed selected active RAG sources while reusing valid chunk caches.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate selected sources without changing stores.",
    )
    parser.add_argument(
        "--no-embed",
        action="store_true",
        help="Extract/validate changed sources but do not publish retrieval stores.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Embedding model (default: {DEFAULT_EMBEDDING_MODEL}).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_pipeline(
        project_root=Path(args.root),
        registry_path=Path(args.registry),
        source_ids=args.source_ids,
        force=args.force,
        force_embed=args.force_embed,
        no_embed=args.no_embed,
        validate_only=args.validate_only,
        embedding_model=args.embedding_model,
    )
    print_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
