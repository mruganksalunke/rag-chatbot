from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _load(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid PDF table manifest: {path}")
    return value


def _discover(project_root: Path) -> List[Path]:
    root = project_root / "stores" / "pdf_tables"
    if not root.exists():
        return []
    return sorted(root.glob("*/manifest.json"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect high-confidence structured tables extracted from mixed PDFs."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--source", help="Optional parent PDF source_id.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    paths = _discover(root)
    if args.source:
        paths = [path for path in paths if path.parent.name == args.source]

    if not paths:
        print("No mixed-PDF table manifests found. Run `python ingest.py` first.")
        return 0

    for path in paths:
        manifest = _load(path)
        stats = manifest.get("stats", {}) or {}
        print("=" * 72)
        print(f"Source: {manifest.get('source_id')} ({manifest.get('source')})")
        print(
            "Candidates: "
            f"{stats.get('candidate_segments', 0)} | "
            f"published datasets: {stats.get('published_datasets', 0)} | "
            f"records: {stats.get('published_records', 0)}"
        )
        if manifest.get("error"):
            print(f"Extraction warning: {manifest['error']}")

        for dataset in manifest.get("datasets", []):
            profile = dataset.get("profile", {}) or {}
            fields = ", ".join(
                field.get("name", "")
                for field in profile.get("fields", [])
                if field.get("name")
            )
            context_terms = dataset.get("routing_policy", {}).get("context_terms", []) or []
            pages = dataset.get("table_provenance", {}).get("pages", []) or []
            confidence = dataset.get("table_provenance", {}).get("confidence")
            print()
            print(dataset.get("dataset_id"))
            print(f"  display: {dataset.get('display_name')}")
            print(f"  pages: {pages}")
            print(f"  records: {profile.get('record_count', 0)}")
            print(f"  fields: {fields}")
            print(f"  confidence: {confidence}")
            print(f"  context terms: {context_terms}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
