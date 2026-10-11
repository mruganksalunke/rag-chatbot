from __future__ import annotations

from pathlib import Path

from structured_query import execute_structured_query, list_datasets


def _profile_field_names(dataset):
    return [
        field.get("name")
        for field in (dataset.get("profile", {}).get("fields", []) or [])
        if isinstance(field, dict) and field.get("name")
    ]


def main() -> int:
    root = Path(".").resolve()
    pdf_tables = [
        dataset
        for dataset in list_datasets(root)
        if dataset.get("origin") == "pdf_table"
    ]

    print("=" * 72)
    print("PENNCNB V8.3 MIXED-PDF STRUCTURED TABLE SMOKE TEST")
    print("=" * 72)

    if not pdf_tables:
        print("No published PDF-table datasets were found.")
        print("This is not an ingestion failure if the PDFs contain no high-confidence tables.")
        print("Result: PASS (0 extracted tables)")
        return 0

    failed = False
    for dataset in pdf_tables:
        dataset_id = dataset["dataset_id"]
        expected = int(dataset.get("profile", {}).get("record_count", 0))
        field_names = _profile_field_names(dataset)
        first_field = field_names[0] if field_names else None

        query = {
            "dataset_id": dataset_id,
            "filters": [],
            "return_fields": [first_field] if first_field else [],
            "include_count": True,
            "distinct": False,
            "sort": None,
            "limit": None,
            "comparison": None,
        }
        result = execute_structured_query(query, root)
        actual = result.get("count")

        policy = dataset.get("routing_policy", {}) or {}
        context_ok = bool(policy.get("requires_explicit_context")) and bool(
            policy.get("context_terms")
        )

        # The PDF-table extractor treats the first column as the logical row
        # key when stitching wrapped rows. A published row with that key blank
        # but later content present is therefore a likely unstitched visual
        # continuation and should fail the smoke test rather than silently
        # becoming a separate record.
        blank_key_rows = 0
        if first_field:
            blank_key_rows = sum(
                1
                for record in (result.get("projected_records", []) or [])
                if record.get(first_field) in {None, ""}
            )

        ok = actual == expected and context_ok and blank_key_rows == 0
        failed = failed or not ok
        extra = f" | blank_{first_field or 'key'}={blank_key_rows}"
        print(
            f"{dataset_id}: {'PASS' if ok else 'FAIL'} | "
            f"records={actual} | expected={expected} | "
            f"context_guard={'yes' if context_ok else 'no'}{extra}"
        )

    print()
    print("Result:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
