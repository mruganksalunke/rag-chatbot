import json
from collections import Counter
from pathlib import Path


CATALOG_FILE = Path(
    "structured_data/explore_tests_catalog.json"
)


with open(
    CATALOG_FILE,
    "r",
    encoding="utf-8"
) as f:
    tests = json.load(f)


print(f"Total tests: {len(tests)}")


domain_counts = Counter(
    test["domain"]
    for test in tests
)


print("\nTests by domain:")

for domain, count in domain_counts.items():
    print(f"{domain}: {count}")


known_durations = [
    test
    for test in tests
    if test["duration_minutes"] is not None
]


missing_durations = [
    test
    for test in tests
    if test["duration_minutes"] is None
]


print(
    f"\nTests with duration listed: "
    f"{len(known_durations)}"
)

print(
    f"Tests with duration not listed in table: "
    f"{len(missing_durations)}"
)


print("\nMissing durations:")

for test in missing_durations:
    print(f"- {test['test_name']}")