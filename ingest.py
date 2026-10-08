from pathlib import Path
from pypdf import PdfReader

import re
import json


DOCUMENTS_DIR = Path("documents")

PAGE_CONTEXT_OVERLAP = 300


def normalize_text(text):
    """Clean text extracted from a PDF."""

    if not text:
        return ""

    # Replace non-breaking spaces with normal spaces
    text = text.replace("\u00a0", " ")

    # Join words that were split across lines with a hyphen
    text = re.sub(r"-\n(?=\w)", "", text)

    # Replace remaining line breaks with spaces
    text = re.sub(r"\s*\n\s*", " ", text)

    # Collapse repeated whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_pdf(pdf_path):
    """Extract text from a PDF one page at a time."""

    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = normalize_text(page.extract_text())

        pages.append({
            "source": pdf_path.name,
            "page": page_number,
            "text": text
        })

    return pages


def chunk_text(
    text,
    chunk_size=1500,
    overlap=300,
    min_chunk_size=250
):
    """Split text into overlapping chunks."""

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size
        chunk = text[start:end].strip()

        if len(chunk) >= min_chunk_size:
            chunks.append(chunk)

        # Keep short text if this is the only chunk
        elif start == 0 and chunk:
            chunks.append(chunk)

        # If a small trailing chunk remains,
        # merge it into the previous chunk rather than losing it
        elif chunk and chunks:
            chunks[-1] = chunks[-1] + " " + chunk

        start += chunk_size - overlap

    return chunks


def should_skip_page(page):
    """Return True for pages that should not be indexed."""

    if (
        page["source"] == "Administrator_Manual.pdf"
        and page["page"] == 1
    ):
        return True

    return False


pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

all_chunks = []


for pdf_file in pdf_files:

    print(f"\nReading: {pdf_file.name}")

    pages = extract_pdf(pdf_file)

    print(f"Pages extracted: {len(pages)}")

    for i, page in enumerate(pages):

        if should_skip_page(page):
            continue

        text = page["text"]

        # Default: chunk only belongs to current page
        page_start = page["page"]

        # Add context from previous page ONLY if that
        # previous page is also an indexable content page
        if i > 0:

            previous_page = pages[i - 1]

            if not should_skip_page(previous_page):

                previous_context = (
                    previous_page["text"][-PAGE_CONTEXT_OVERLAP:]
                )

                text = previous_context + " " + text

                page_start = previous_page["page"]

        page_chunks = chunk_text(text)

        for chunk_number, chunk in enumerate(
            page_chunks,
            start=1
        ):

            all_chunks.append({
                "source": page["source"],
                "page_start": page_start,
                "page_end": page["page"],
                "chunk": chunk_number,
                "text": chunk
            })


print(f"\nTotal chunks created: {len(all_chunks)}")


OUTPUT_FILE = Path("processed_chunks.json")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        all_chunks,
        f,
        indent=2,
        ensure_ascii=False
    )

print(f"Saved chunks to: {OUTPUT_FILE}")