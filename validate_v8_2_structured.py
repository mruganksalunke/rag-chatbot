from pathlib import Path

from structured_query import execute_structured_query, list_datasets


def main():
    root = Path(".").resolve()
    datasets = list_datasets(root)

    print("=" * 72)
    print("PENNCNB V8.2 STRUCTURED-DATA SMOKE TEST")
    print("=" * 72)

    if not datasets:
        print("No active structured datasets found.")
        return 1

    failed = False

    for dataset in datasets:
        dataset_id = dataset["dataset_id"]
        expected = dataset.get("profile", {}).get("record_count")
        query = {
            "dataset_id": dataset_id,
            "filters": [],
            "return_fields": [],
            "include_count": True,
            "distinct": False,
            "sort": None,
            "limit": None,
            "comparison": None,
        }
        result = execute_structured_query(query, root)
        actual = result.get("count")
        status = "PASS" if actual == expected else "FAIL"
        print(f"{dataset_id}: {status} | records={actual} | expected={expected}")
        if status == "FAIL":
            failed = True

    print("\nResult:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
