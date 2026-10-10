import json
from pathlib import Path


CATALOG_FILE = Path(
    "structured_data/explore_tests_catalog.json"
)

QUERYABLE_FIELDS = {
    "test_name",
    "domain",
    "subdomain",
    "duration_minutes",
}

METADATA_FIELDS = {
    "source",
    "page",
}

ALL_FIELDS = (
    QUERYABLE_FIELDS
    | METADATA_FIELDS
)

NUMERIC_FIELDS = {
    "duration_minutes",
    "page",
}

ALLOWED_OPERATORS = {
    "equals",
    "not_equals",
    "greater_than",
    "greater_than_or_equal",
    "less_than",
    "less_than_or_equal",
    "contains",
    "is_null",
    "is_not_null",
}

ALLOWED_COMPARISON_OPERATORS = {
    "all_equal",
}


with CATALOG_FILE.open(
    "r",
    encoding="utf-8"
) as f:
    tests = json.load(f)


if not isinstance(tests, list):
    raise ValueError(
        "Explore Tests catalog must contain a JSON list."
    )


TEST_NAMES = [
    row["test_name"]
    for row in tests
]

TEST_NAME_LOOKUP = {
    name.lower(): name
    for name in TEST_NAMES
}


def normalize_string(value):
    if value is None:
        return None

    return " ".join(
        str(value)
        .strip()
        .lower()
        .split()
    )


def is_number(value):
    return (
        isinstance(
            value,
            (int, float)
        )
        and not isinstance(
            value,
            bool
        )
    )


def split_subdomains(value):
    if value is None:
        return []

    return [
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    ]


def canonicalize_test_name(value):
    if not isinstance(value, str):
        return None

    return TEST_NAME_LOOKUP.get(
        value.strip().lower()
    )


def validate_scope_test_names(
    scope_test_names
):
    if scope_test_names is None:
        return []

    if not isinstance(
        scope_test_names,
        list
    ):
        raise ValueError(
            "scope_test_names must be a list or null."
        )

    canonical = []

    for value in scope_test_names:
        name = canonicalize_test_name(
            value
        )

        if name is None:
            raise ValueError(
                f"Unknown test name in scope: {value}"
            )

        if name not in canonical:
            canonical.append(name)

    return canonical


def validate_filter(filter_rule):
    if not isinstance(
        filter_rule,
        dict
    ):
        raise ValueError(
            "Each filter must be a dictionary."
        )

    field = filter_rule.get(
        "field"
    )

    operator = filter_rule.get(
        "operator"
    )

    value = filter_rule.get(
        "value"
    )

    if field not in QUERYABLE_FIELDS:
        raise ValueError(
            f"Invalid filter field: {field}"
        )

    if operator not in ALLOWED_OPERATORS:
        raise ValueError(
            f"Invalid operator: {operator}"
        )

    if operator in {
        "is_null",
        "is_not_null",
    }:
        return

    if field == "duration_minutes":
        if operator == "contains":
            raise ValueError(
                "contains cannot be used with duration_minutes."
            )

        if not is_number(value):
            raise ValueError(
                "duration_minutes comparisons require a numeric value."
            )

        return

    if operator in {
        "greater_than",
        "greater_than_or_equal",
        "less_than",
        "less_than_or_equal",
    }:
        raise ValueError(
            f"Numeric comparison operator cannot be used with {field}."
        )

    if not isinstance(value, str):
        raise ValueError(
            f"{field} filters require a string value."
        )


def validate_return_fields(return_fields):
    if return_fields is None:
        return []

    if not isinstance(
        return_fields,
        list
    ):
        raise ValueError(
            "return_fields must be a list."
        )

    for field in return_fields:
        if field not in QUERYABLE_FIELDS:
            raise ValueError(
                f"Invalid return field: {field}"
            )

    return return_fields


def validate_sort(sort_config):
    if sort_config is None:
        return None

    if not isinstance(
        sort_config,
        dict
    ):
        raise ValueError(
            "sort must be null or a dictionary."
        )

    field = sort_config.get(
        "field"
    )

    direction = sort_config.get(
        "direction"
    )

    if field not in QUERYABLE_FIELDS:
        raise ValueError(
            f"Invalid sort field: {field}"
        )

    if direction not in {
        "asc",
        "desc",
    }:
        raise ValueError(
            "sort direction must be asc or desc."
        )

    return sort_config


def validate_limit(limit):
    if limit is None:
        return None

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit <= 0
    ):
        raise ValueError(
            "limit must be a positive integer or null."
        )

    return limit


def validate_comparison(
    comparison
):
    if comparison is None:
        return None

    if not isinstance(
        comparison,
        dict
    ):
        raise ValueError(
            "comparison must be null or a dictionary."
        )

    field = comparison.get(
        "field"
    )

    operator = comparison.get(
        "operator"
    )

    if field not in QUERYABLE_FIELDS:
        raise ValueError(
            f"Invalid comparison field: {field}"
        )

    if operator not in ALLOWED_COMPARISON_OPERATORS:
        raise ValueError(
            f"Invalid comparison operator: {operator}"
        )

    return comparison


def validate_query(query):
    if not isinstance(
        query,
        dict
    ):
        raise ValueError(
            "Catalog query must be a dictionary."
        )

    filters = query.get(
        "filters",
        [],
    )

    if not isinstance(filters, list):
        raise ValueError(
            "filters must be a list."
        )

    for filter_rule in filters:
        validate_filter(
            filter_rule
        )

    return_fields = (
        validate_return_fields(
            query.get(
                "return_fields",
                [],
            )
        )
    )

    include_count = query.get(
        "include_count",
        False,
    )

    distinct = query.get(
        "distinct",
        False,
    )

    if not isinstance(
        include_count,
        bool
    ):
        raise ValueError(
            "include_count must be boolean."
        )

    if not isinstance(
        distinct,
        bool
    ):
        raise ValueError(
            "distinct must be boolean."
        )

    if (
        distinct
        and not return_fields
    ):
        raise ValueError(
            "distinct=true requires at least one return field."
        )

    validate_sort(
        query.get("sort")
    )

    validate_limit(
        query.get("limit")
    )

    validate_comparison(
        query.get(
            "comparison"
        )
    )

    validate_scope_test_names(
        query.get(
            "scope_test_names"
        )
    )


def apply_scope(
    records,
    scope_test_names
):
    """
    Restrict the authoritative catalog to a prior conversational
    result set. Session context supplies only membership; all
    metadata still comes from the catalog.
    """

    canonical_scope = (
        validate_scope_test_names(
            scope_test_names
        )
    )

    if not canonical_scope:
        return list(records)

    allowed = set(
        canonical_scope
    )

    return [
        record
        for record in records
        if record.get(
            "test_name"
        )
        in allowed
    ]


def values_equal(
    field,
    record_value,
    query_value
):
    if field == "duration_minutes":
        return (
            record_value is not None
            and float(record_value)
            == float(query_value)
        )

    if field == "subdomain":
        target = normalize_string(
            query_value
        )

        return any(
            normalize_string(item)
            == target
            for item in split_subdomains(
                record_value
            )
        )

    return (
        normalize_string(record_value)
        == normalize_string(query_value)
    )


def matches_filter(
    record,
    filter_rule
):
    field = filter_rule[
        "field"
    ]

    operator = filter_rule[
        "operator"
    ]

    value = filter_rule.get(
        "value"
    )

    record_value = record.get(
        field
    )

    if operator == "is_null":
        return record_value is None

    if operator == "is_not_null":
        return record_value is not None

    if operator == "equals":
        return values_equal(
            field,
            record_value,
            value,
        )

    if operator == "not_equals":
        return not values_equal(
            field,
            record_value,
            value,
        )

    if operator == "contains":
        if record_value is None:
            return False

        return (
            normalize_string(value)
            in normalize_string(
                record_value
            )
        )

    if record_value is None:
        return False

    if operator == "greater_than":
        return (
            float(record_value)
            > float(value)
        )

    if operator == "greater_than_or_equal":
        return (
            float(record_value)
            >= float(value)
        )

    if operator == "less_than":
        return (
            float(record_value)
            < float(value)
        )

    if operator == "less_than_or_equal":
        return (
            float(record_value)
            <= float(value)
        )

    return False


def apply_filters(
    records,
    filters
):
    filtered = list(records)

    for filter_rule in filters:
        filtered = [
            record
            for record in filtered
            if matches_filter(
                record,
                filter_rule
            )
        ]

    return filtered


def normalize_comparison_value(
    field,
    value
):
    if value is None:
        return None

    if field in NUMERIC_FIELDS:
        return float(value)

    if field == "subdomain":
        parts = [
            normalize_string(item)
            for item in split_subdomains(
                value
            )
        ]

        return tuple(
            sorted(parts)
        )

    return normalize_string(
        value
    )


def compare_records(
    records,
    comparison
):
    """
    Evaluate a deterministic comparison over the authoritative
    structured records.

    all_equal returns:
    - value=True when every requested record has the field and all
      values are equal.
    - value=False when every requested record has the field but at
      least one value differs.
    - value=None when the comparison cannot be completed because
      there are no records or one or more values are missing.
    """

    if comparison is None:
        return None

    field = comparison[
        "field"
    ]

    operator = comparison[
        "operator"
    ]

    raw_values = [
        record.get(field)
        for record in records
    ]

    complete = bool(
        raw_values
    ) and all(
        value is not None
        for value in raw_values
    )

    if not complete:
        result_value = None
    else:
        normalized_values = [
            normalize_comparison_value(
                field,
                value,
            )
            for value in raw_values
        ]

        if operator == "all_equal":
            first = normalized_values[0]

            result_value = all(
                value == first
                for value in normalized_values[1:]
            )
        else:
            result_value = None

    return {
        "field": field,
        "operator": operator,
        "complete": complete,
        "value": result_value,
        "values": raw_values,
    }


def apply_distinct(
    records,
    return_fields,
    distinct
):
    if not distinct:
        return list(records)

    seen = set()
    output = []

    for record in records:
        key = tuple(
            record.get(field)
            for field in return_fields
        )

        if key in seen:
            continue

        seen.add(key)
        output.append(record)

    return output


def apply_sort(
    records,
    sort_config
):
    if sort_config is None:
        return list(records)

    field = sort_config[
        "field"
    ]

    direction = sort_config[
        "direction"
    ]

    non_missing = [
        record
        for record in records
        if record.get(field)
        is not None
    ]

    missing = [
        record
        for record in records
        if record.get(field)
        is None
    ]

    reverse = (
        direction == "desc"
    )

    if field in NUMERIC_FIELDS:
        key_function = (
            lambda record:
            float(record[field])
        )
    else:
        key_function = (
            lambda record:
            normalize_string(
                record[field]
            )
        )

    non_missing = sorted(
        non_missing,
        key=key_function,
        reverse=reverse,
    )

    return (
        non_missing
        + missing
    )


def values_tie(
    field,
    left_value,
    right_value
):
    """
    Return True when two sorted values should be treated as tied.
    """

    if (
        left_value is None
        or right_value is None
    ):
        return False

    if field in NUMERIC_FIELDS:
        return (
            float(left_value)
            == float(right_value)
        )

    return (
        normalize_string(left_value)
        == normalize_string(right_value)
    )


def apply_limit_with_ties(
    records,
    limit,
    sort_config
):
    """
    Apply a result limit while preserving duration ties at the cutoff.

    Example: two scoped tests both take 10 minutes. If the query
    asks for the single shortest test, both are returned because
    both occupy the shortest position.
    """

    records = list(records)

    if limit is None:
        return records, False, None

    if len(records) <= limit:
        return records, False, None

    limited = records[:limit]

    if (
        not sort_config
        or sort_config.get(
            "field"
        ) != "duration_minutes"
    ):
        return limited, False, None

    field = sort_config[
        "field"
    ]

    boundary_value = limited[-1].get(
        field
    )

    if boundary_value is None:
        return limited, False, None

    for record in records[limit:]:
        value = record.get(
            field
        )

        if values_tie(
            field,
            value,
            boundary_value,
        ):
            limited.append(record)
        else:
            # The records are already sorted, so once the value
            # changes there can be no later tie at the cutoff.
            break

    return (
        limited,
        len(limited) > limit,
        boundary_value,
    )


def project_records(
    records,
    return_fields
):
    if not return_fields:
        return []

    return [
        {
            field: record.get(field)
            for field in return_fields
        }
        for record in records
    ]


def execute_catalog_query(query):
    """
    Processing order:

    scope
      -> filters
      -> distinct
      -> count
      -> sort
      -> limit
      -> projection

    Count is calculated before sort/limit.
    """

    validate_query(query)

    filters = query.get(
        "filters",
        [],
    )

    return_fields = query.get(
        "return_fields",
        [],
    )

    include_count = query.get(
        "include_count",
        False,
    )

    distinct = query.get(
        "distinct",
        False,
    )

    sort_config = query.get(
        "sort"
    )

    limit = query.get(
        "limit"
    )

    comparison = validate_comparison(
        query.get(
            "comparison"
        )
    )

    scope_test_names = (
        validate_scope_test_names(
            query.get(
                "scope_test_names"
            )
        )
    )

    working_records = apply_scope(
        tests,
        scope_test_names,
    )

    working_records = apply_filters(
        working_records,
        filters,
    )

    comparison_result = compare_records(
        working_records,
        comparison,
    )

    working_records = apply_distinct(
        working_records,
        return_fields,
        distinct,
    )

    count = (
        len(working_records)
        if include_count
        else None
    )

    working_records = apply_sort(
        working_records,
        sort_config,
    )

    (
        working_records,
        tie_expanded,
        tie_value,
    ) = apply_limit_with_ties(
        working_records,
        limit,
        sort_config,
    )

    projected_records = (
        project_records(
            working_records,
            return_fields,
        )
    )

    return {
        "count": count,
        "records": working_records,
        "projected_records": (
            projected_records
        ),
        "return_fields": return_fields,
        "filters": filters,
        "distinct": distinct,
        "sort": sort_config,
        "limit": limit,
        "scope_test_names": (
            scope_test_names
        ),
        "comparison": comparison,
        "comparison_result": (
            comparison_result
        ),
        "tie_expanded": tie_expanded,
        "tie_value": tie_value,
    }


def get_source_metadata(records):
    grouped = {}

    for record in records:
        source = record.get(
            "source"
        )

        page = record.get(
            "page"
        )

        if source is None:
            continue

        if source not in grouped:
            grouped[source] = set()

        if page is not None:
            grouped[source].add(page)

    return [
        {
            "source": source,
            "pages": sorted(pages),
        }
        for source, pages
        in grouped.items()
    ]


if __name__ == "__main__":
    query = {
        "scope_test_names": [
            (
                "Abstraction Inhibition "
                "and Memory Test"
            ),
            "Penn N-Back Test",
            "Effort Discounting Test",
        ],
        "filters": [
            {
                "field": "domain",
                "operator": "equals",
                "value": "Executive Function",
            }
        ],
        "return_fields": [
            "test_name",
        ],
        "include_count": False,
        "distinct": False,
        "sort": None,
        "limit": None,
    }

    result = execute_catalog_query(
        query
    )

    print(
        json.dumps(
            result[
                "projected_records"
            ],
            indent=2,
        )
    )
