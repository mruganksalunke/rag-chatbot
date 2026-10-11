from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader

from ..models import SourceConfig


PAGE_CONTEXT_OVERLAP = 300
DEFAULT_CHUNK_SIZE = 1500
DEFAULT_CHUNK_OVERLAP = 300
DEFAULT_MIN_CHUNK_SIZE = 250


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"-\n(?=\w)", "", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE,
) -> List[str]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap.")

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if len(chunk) >= min_chunk_size:
            chunks.append(chunk)
        elif start == 0 and chunk:
            chunks.append(chunk)
        elif chunk and chunks:
            chunks[-1] = chunks[-1] + " " + chunk

        start += chunk_size - overlap

    return chunks


def extract_pages(pdf_path: Path) -> List[Dict]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        pages.append(
            {
                "page": page_number,
                "text": normalize_text(page.extract_text() or ""),
            }
        )
    return pages


def build_pdf_chunks(source: SourceConfig, pdf_path: Path) -> Dict:
    pages = extract_pages(pdf_path)
    skip_pages = set(source.skip_pages)
    all_chunks: List[Dict] = []
    sequence = 0

    for page_index, page in enumerate(pages):
        if page["page"] in skip_pages:
            continue

        text = page["text"]
        page_start = page["page"]

        if page_index > 0:
            previous_page = pages[page_index - 1]
            if previous_page["page"] not in skip_pages:
                previous_context = previous_page["text"][-PAGE_CONTEXT_OVERLAP:]
                if previous_context:
                    text = (previous_context + " " + text).strip()
                    page_start = previous_page["page"]

        page_chunks = chunk_text(text)

        for chunk_number, chunk in enumerate(page_chunks, start=1):
            sequence += 1
            chunk_id = (
                f"{source.source_id}:v{source.version}:"
                f"p{page['page']:04d}:c{chunk_number:03d}"
            )
            all_chunks.append(
                {
                    # Legacy fields used by current search/chatbot code.
                    "source": source.citation_name,
                    "page_start": page_start,
                    "page_end": page["page"],
                    "chunk": chunk_number,
                    "text": chunk,
                    # Stable Phase 8 metadata.
                    "chunk_id": chunk_id,
                    "source_id": source.source_id,
                    "source_version": source.version,
                    "display_name": source.display_name,
                    "authority": source.authority,
                    "topics": list(source.topics),
                    "sequence": sequence,
                    "section": None,
                }
            )

    return {
        "pages": pages,
        "chunks": all_chunks,
    }
