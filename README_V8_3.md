# PennCNB v8.3 - Mixed PDF ingestion

v8.3 lets one PDF participate in **both** knowledge paths when the document
contains trustworthy tables:

```text
mixed PDF
  |- prose -> existing RAG chunks/embeddings
  `- high-confidence tables -> deterministic structured datasets
```

The original PDF remains the source of record. Extracted tables are never
published as a replacement PDF/CSV, and structured answers cite the original
PDF page(s).

## Safety model

PDF table extraction is heuristic, so v8.3 is deliberately conservative.

A table is published only when the extractor finds an explicit, label-like
header, a consistent multi-column shape, and at least two logical data rows.
Headerless fragments may be merged only as immediate continuations of a
high-confidence table on the same or next page.

If a table is ambiguous, malformed, scanned, or otherwise unreliable, it is
**not** promoted to structured data. The PDF still remains available through
RAG. Table extraction failure therefore degrades to prose RAG rather than
breaking ingestion.

Extracted PDF tables receive:

```text
authority = extracted_structured
```

They are also **context-bound**. A battery/section-specific table can only be
selected by the dynamic structured router when the user's question explicitly
names that section, battery, acronym, or another automatically derived context
term. This prevents a table from one battery from hijacking a global question.

Example:

```text
Which tests are in Executive Function?
-> existing global catalog route

Which Executive Function tests are in the PNC battery?
-> extracted PNC table from standard_batteries.pdf
```

## Files to replace/add

Do **not** replace the whole `ingestion/` folder.

### Replace

```text
ingestion/pipeline.py
ingestion/adapters/__init__.py
structured_router.py
structured_answer.py
```

### Add

```text
ingestion/adapters/pdf_table_adapter.py
inspect_pdf_tables.py
validate_v8_3_mixed_pdf.py
```

No changes are required to:

```text
chatbot.py
search.py
query_planner.py
evidence.py
evidence_assessor.py
context_resolver.py
catalog.py
catalog_router.py
structured_query.py
```

That separation is intentional: v8.3 expands source representation without
rewriting the reasoning architecture.

## Dependency

Add `pdfplumber` to `requirements.txt`:

```bash
grep -qxF "pdfplumber" requirements.txt || echo "pdfplumber" >> requirements.txt
pip install pdfplumber
```

`pypdf` remains the existing prose/chunk extractor. `pdfplumber` is used only
for table/layout detection.

## First run after installing v8.3

Run:

```bash
python ingest.py
```

For an unchanged mixed PDF that was already fully embedded under v8.2, v8.3
should **reuse its existing RAG chunks and embeddings** while running the new
table-extraction sub-pipeline once.

With the existing `standard_batteries.pdf`, a successful run should look
conceptually like:

```text
standard_batteries: updated
  embeddings: reused
  stats: ... pdf_table_datasets=5, pdf_table_records=59

Active structured manifest published:
  ...
  extracted PDF table datasets: 5
```

Exact candidate counts may vary slightly by `pdfplumber` version, but the
important behavior is that existing embeddings are reused and only
high-confidence tables are published.

A second immediate run should report the PDF as unchanged.

## Inspect what was extracted

```bash
python inspect_pdf_tables.py
```

or one source:

```bash
python inspect_pdf_tables.py --source standard_batteries
```

This displays the virtual dataset IDs, record counts, fields, pages,
confidence, and context terms used by the router.

For the current Standard Batteries PDF, the extractor is expected to identify
section-scoped tables corresponding to the PNC, AMP-SCZ, EPINET, Clinical, and
Executive sections while preserving page-level provenance.

## Validate v8.3

```bash
python validate_v8_3_mixed_pdf.py
```

Each published PDF-table dataset should PASS its deterministic count check and
must have a context guard.

Then run the existing suites:

```bash
python evaluate.py
python evaluate_conversation.py
python evaluate_hybrid.py
python evaluate_evidence.py
```

## Acceptance questions for `standard_batteries.pdf`

The new structured path should be useful for table operations that explicitly
name the battery/section, for example:

```text
How many tests are in the PNC battery?
Which Executive Function tests are in the PNC battery?
Which tests are in the AMP-SCZ battery?
How many tests are in EPINET?
Which tests are in the UberExec battery?
```

Questions asking for prose should continue through RAG:

```text
What is the AMP-SCZ battery?
How is AMP-SCZ administered?
Why was the PNC battery developed?
```

And a global catalog question must remain on the existing catalog path:

```text
Which tests are in the Executive Function domain?
```

## Current boundary

v8.3 handles **text PDFs with extractable tables**. Scanned/image-only tables
are not automatically OCR'd or promoted to structured authority in this
checkpoint. A scanned PDF remains usable only to the extent the existing PDF
text layer is usable; OCR/table-vision should be a separate, explicit hardening
step rather than silently guessing structure.
