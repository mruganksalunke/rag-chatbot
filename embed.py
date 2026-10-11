"""
Compatibility entrypoint for the old two-step ingest/embed workflow.

Embedding is now handled by `python ingest.py`. Running this file explicitly
forces re-embedding of all active RAG sources while reusing their chunk caches.
"""

from ingestion.pipeline import main


if __name__ == "__main__":
    raise SystemExit(main(["--force-embed"]))
