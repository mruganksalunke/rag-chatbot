from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from .models import SourceConfig


DEFAULT_REGISTRY = Path("source_registry.json")


def load_registry(
    project_root: Path,
    registry_path: Optional[Path] = None,
) -> List[SourceConfig]:
    registry_path = registry_path or DEFAULT_REGISTRY
    if not registry_path.is_absolute():
        registry_path = project_root / registry_path

    if not registry_path.exists():
        raise FileNotFoundError(
            f"Source registry not found: {registry_path}"
        )

    with registry_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if isinstance(raw, dict):
        raw_sources = raw.get("sources")
    else:
        raw_sources = raw

    if not isinstance(raw_sources, list):
        raise ValueError(
            "source_registry.json must be a list or an object with a 'sources' list."
        )

    sources = [SourceConfig.from_dict(item) for item in raw_sources]

    source_ids = [source.source_id for source in sources]
    duplicates = sorted({item for item in source_ids if source_ids.count(item) > 1})
    if duplicates:
        raise ValueError(
            "Duplicate source_id values in registry: " + ", ".join(duplicates)
        )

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
            raise ValueError(
                "Unknown source_id value(s): " + ", ".join(unknown)
            )

    selected = []
    for source in sources:
        if requested and source.source_id not in requested:
            continue
        if not include_inactive and not source.active:
            continue
        selected.append(source)

    return selected
