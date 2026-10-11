"""
Phase 8.1 ingestion entrypoint.

Usage:
    python ingest.py
    python ingest.py --source admin_manual
    python ingest.py --validate-only
    python ingest.py --force

This replaces the old PDF-only ingest.py. Embedding is now part of the same
incremental pipeline, so a normal source update requires only `python ingest.py`.
"""

from ingestion.pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
