from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


ALLOWED_SOURCE_TYPES = {"pdf", "json", "csv", "xlsx"}
ALLOWED_CONTENT_TYPES = {"prose", "structured", "mixed"}
ALLOWED_INDEX_MODES = {"rag", "structured", "both"}


@dataclass(frozen=True)
class SourceConfig:
    source_id: str
    path: str
    display_name: str
    citation_name: str
    source_type: str
    content_type: str
    authority: str
    version: str
    active: bool = True
    index_mode: str = "rag"
    topics: List[str] = field(default_factory=list)
    authoritative_for: List[str] = field(default_factory=list)
    skip_pages: List[int] = field(default_factory=list)
    schema: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SourceConfig":
        required = {
            "source_id",
            "path",
            "display_name",
            "citation_name",
            "source_type",
            "content_type",
            "authority",
            "version",
        }
        missing = sorted(required - set(data))
        if missing:
            raise ValueError(
                "Source registry entry is missing required field(s): "
                + ", ".join(missing)
            )

        source_type = str(data["source_type"]).strip().lower()
        content_type = str(data["content_type"]).strip().lower()
        index_mode = str(data.get("index_mode", "rag")).strip().lower()

        if source_type not in ALLOWED_SOURCE_TYPES:
            raise ValueError(
                f"Unsupported source_type '{source_type}'. "
                f"Allowed: {sorted(ALLOWED_SOURCE_TYPES)}"
            )
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise ValueError(
                f"Unsupported content_type '{content_type}'. "
                f"Allowed: {sorted(ALLOWED_CONTENT_TYPES)}"
            )
        if index_mode not in ALLOWED_INDEX_MODES:
            raise ValueError(
                f"Unsupported index_mode '{index_mode}'. "
                f"Allowed: {sorted(ALLOWED_INDEX_MODES)}"
            )

        skip_pages = data.get("skip_pages", []) or []
        if not isinstance(skip_pages, list) or any(
            not isinstance(page, int) or page <= 0
            for page in skip_pages
        ):
            raise ValueError("skip_pages must be a list of positive integers.")

        topics = data.get("topics", []) or []
        authoritative_for = data.get("authoritative_for", []) or []
        for name, value in {
            "topics": topics,
            "authoritative_for": authoritative_for,
        }.items():
            if not isinstance(value, list) or any(
                not isinstance(item, str) or not item.strip()
                for item in value
            ):
                raise ValueError(f"{name} must be a list of non-empty strings.")

        source_id = str(data["source_id"]).strip()
        if not source_id:
            raise ValueError("source_id cannot be empty.")
        if any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for ch in source_id):
            raise ValueError(
                "source_id may contain only lowercase letters, numbers, '_' and '-'."
            )

        return cls(
            source_id=source_id,
            path=str(data["path"]).strip(),
            display_name=str(data["display_name"]).strip(),
            citation_name=str(data["citation_name"]).strip(),
            source_type=source_type,
            content_type=content_type,
            authority=str(data["authority"]).strip(),
            version=str(data["version"]).strip(),
            active=bool(data.get("active", True)),
            index_mode=index_mode,
            topics=[item.strip() for item in topics],
            authoritative_for=[item.strip() for item in authoritative_for],
            skip_pages=sorted(set(skip_pages)),
            schema=(
                str(data["schema"]).strip()
                if data.get("schema") is not None
                else None
            ),
        )

    def resolved_path(self, project_root: Path) -> Path:
        return (project_root / self.path).resolve()

    def config_fingerprint_payload(self) -> Dict[str, Any]:
        data = asdict(self)
        # "active" changes publication, not extraction content.
        data.pop("active", None)
        return data


@dataclass
class ValidationReport:
    source_id: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "stats": self.stats,
        }
