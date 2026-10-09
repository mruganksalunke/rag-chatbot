import json
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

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


# --------------------------------------------------
# Load catalog
# --------------------------------------------------

with open(
    CATALOG_FILE,
    "r",
    encoding="utf-8"
) as f:
    tests = json.load(f)


# --------------------------------------------------
# Basic helpers
# --------------------------------------------------

def normalize_string(value):
    """
    Normalize strings for case-insensitive comparison.
    """

    return (
        str(value)
        .strip()
        .lower()
    )


def is_number(value):
    """
    True for integers/floats, but not booleans.
    """

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    )


def split_subdomains(value):
    """
    Split semicolon-separated subdomains.

    Example:

    "Abstraction / Mental Flexibility; Working Memory"

    becomes:

    [
        "abstraction / mental flexibility",
        "working memory"
    ]
    """

    if value is None:
        return []

    return [
        item.strip().lower()
        for item in str(value).split(";")
        if item.strip()
    ]


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate_field(field):

    if field not in ALL_FIELDS:

        raise ValueError(
            f"Unsupported catalog field: {field}"
        )


def validate_queryable_field(field):

    if field not in QUERYABLE_FIELDS:

        raise ValueError(
            f"Field is not queryable: {field}"
        )


def validate_operator(
    field,
    operator,
    value=None
):
    """
    Validate an operator/value combination.
    """

    if operator not in ALLOWED_OPERATORS:

        raise ValueError(
            f"Unsupported operator: {operator}"
        )

    # Null operators do not need a comparison value.
    if operator in {
        "is_null",
        "is_not_null",
    }:
        return

    # Other operators require a value.
    if value is None:

        raise ValueError(
            f"Operator '{operator}' requires a value."
        )

    numeric_comparison_operators = {
        "greater_than",
        "greater_than_or_equal",
        "less_than",
        "less_than_or_equal",
    }

    # Greater-than / less-than only work on numeric fields.
    if (
        operator in numeric_comparison_operators
        and field not in NUMERIC_FIELDS
    ):

        raise ValueError(
            f"Operator '{operator}' cannot be used "
            f"with non-numeric field '{field}'."
        )

    # Numeric fields require numeric values for comparisons
    # and equality.
    if (
        field in NUMERIC_FIELDS
        and operator in {
            "equals",
            "not_equals",
            "greater_than",
            "greater_than_or_equal",
            "less_than",
            "less_than_or_equal",
        }
        and not is_number(value)
    ):

        raise ValueError(
            f"Field '{field}' requires a numeric value."
        )

    # Contains only makes sense for text.
    if (
        operator == "contains"
        and field in NUMERIC_FIELDS
    ):

        raise ValueError(
            f"Operator 'contains' cannot be used "
            f"with numeric field '{field}'."
        )


# --------------------------------------------------
# Comparison logic
# --------------------------------------------------

def compare_values(
    record_value,
    requested_value,
    operator,
    field
):

    # --------------------------------------------------
    # NULL
    # --------------------------------------------------

    if operator == "is_null":
        return record_value is None

    if operator == "is_not_null":
        return record_value is not None

    if record_value is None:
        return False

    # --------------------------------------------------
    # NUMERIC
    # --------------------------------------------------

    if operator == "greater_than":

        return (
            record_value
            > requested_value
        )

    if operator == "greater_than_or_equal":

        return (
            record_value
            >= requested_value
        )

    if operator == "less_than":

        return (
            record_value
            < requested_value
        )

    if operator == "less_than_or_equal":

        return (
            record_value
            <= requested_value
        )

    # --------------------------------------------------
    # SUBDOMAIN
    # --------------------------------------------------

    if field == "subdomain":

        record_subdomains = split_subdomains(
            record_value
        )

        requested = normalize_string(
            requested_value
        )

        if operator == "equals":

            return (
                requested
                in record_subdomains
            )

        if operator == "not_equals":

            return (
                requested
                not in record_subdomains
            )

        if operator == "contains":

            return any(
                requested in subdomain
                for subdomain
                in record_subdomains
            )

    # --------------------------------------------------
    # GENERAL STRING
    # --------------------------------------------------

    if isinstance(record_value, str):

        record_normalized = normalize_string(
            record_value
        )

        requested_normalized = normalize_string(
            requested_value
        )

        if operator == "equals":

            return (
                record_normalized
                == requested_normalized
            )

        if operator == "not_equals":

            return (
                record_normalized
                != requested_normalized
            )

        if operator == "contains":

            return (
                requested_normalized
                in record_normalized
            )

    # --------------------------------------------------
    # GENERAL EQUALITY
    # --------------------------------------------------

    if operator == "equals":

        return (
            record_value
            == requested_value
        )

    if operator == "not_equals":

        return (
            record_value
            != requested_value
        )

    return False


# --------------------------------------------------
# Filter logic
# --------------------------------------------------

def record_matches_filter(
    record,
    filter_rule
):

    if not isinstance(filter_rule, dict):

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

    validate_queryable_field(
        field
    )

    validate_operator(
        field,
        operator,
        value
    )

    return compare_values(
        record.get(field),
        value,
        operator,
        field
    )


def apply_filters(
    records,
    filters
):
    """
    Apply filters using AND logic.
    """

    if not filters:
        return records.copy()

    if not isinstance(filters, list):

        raise ValueError(
            "filters must be a list."
        )

    filtered_records = []

    for record in records:

        matches_all = all(
            record_matches_filter(
                record,
                filter_rule
            )
            for filter_rule
            in filters
        )

        if matches_all:

            filtered_records.append(
                record
            )

    return filtered_records


# --------------------------------------------------
# Return-field handling
# --------------------------------------------------

def validate_return_fields(
    return_fields
):

    if not isinstance(
        return_fields,
        list
    ):

        raise ValueError(
            "return_fields must be a list."
        )

    for field in return_fields:

        validate_queryable_field(
            field
        )


def project_records(
    records,
    return_fields
):

    projected = []

    for record in records:

        projected_record = {}

        for field in return_fields:

            projected_record[field] = (
                record.get(field)
            )

        projected.append(
            projected_record
        )

    return projected


# --------------------------------------------------
# Distinct handling
# --------------------------------------------------

def make_distinct_key(
    record,
    return_fields
):
    """
    Build a hashable key from requested output fields.
    """

    key = []

    for field in return_fields:

        value = record.get(field)

        if isinstance(value, str):

            value = normalize_string(
                value
            )

        key.append(value)

    return tuple(key)


def apply_distinct(
    records,
    return_fields
):
    """
    Remove duplicate result rows based on return_fields.

    Example:

    return_fields = ["domain"]

    reduces 28 test records to the six unique domains.
    """

    if not return_fields:

        raise ValueError(
            "distinct=true requires at least "
            "one return field."
        )

    unique_records = []

    seen = set()

    for record in records:

        key = make_distinct_key(
            record,
            return_fields
        )

        if key in seen:
            continue

        seen.add(key)

        unique_records.append(
            record
        )

    return unique_records


# --------------------------------------------------
# Sorting
# --------------------------------------------------

def sort_records(
    records,
    sort_config
):

    if not sort_config:
        return records.copy()

    if not isinstance(
        sort_config,
        dict
    ):

        raise ValueError(
            "sort must be a dictionary or null."
        )

    field = sort_config.get(
        "field"
    )

    direction = sort_config.get(
        "direction",
        "asc"
    )

    validate_queryable_field(
        field
    )

    if direction not in {
        "asc",
        "desc",
    }:

        raise ValueError(
            "sort direction must be "
            "'asc' or 'desc'."
        )

    records_with_values = [
        record
        for record in records
        if record.get(field) is not None
    ]

    records_without_values = [
        record
        for record in records
        if record.get(field) is None
    ]

    def sort_key(record):

        value = record[field]

        if isinstance(value, str):

            return normalize_string(
                value
            )

        return value

    sorted_records = sorted(
        records_with_values,
        key=sort_key,
        reverse=(
            direction == "desc"
        )
    )

    return (
        sorted_records
        + records_without_values
    )


# --------------------------------------------------
# Limit
# --------------------------------------------------

def apply_limit(
    records,
    limit
):

    if limit is None:
        return records

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit <= 0
    ):

        raise ValueError(
            "limit must be a positive integer "
            "or null."
        )

    return records[:limit]


# --------------------------------------------------
# Main query executor
# --------------------------------------------------

def execute_catalog_query(query):
    """
    Execute a structured query.

    Expected format:

    {
        "filters": [],
        "return_fields": ["test_name"],
        "include_count": False,
        "distinct": False,
        "sort": None,
        "limit": None
    }

    Processing order:

    filter
        ↓
    distinct
        ↓
    count
        ↓
    sort
        ↓
    limit
        ↓
    projection
    """

    if not isinstance(query, dict):

        raise ValueError(
            "Query must be a dictionary."
        )

    filters = query.get(
        "filters",
        []
    )

    return_fields = query.get(
        "return_fields",
        []
    )

    include_count = query.get(
        "include_count",
        False
    )

    distinct = query.get(
        "distinct",
        False
    )

    sort_config = query.get(
        "sort"
    )

    limit = query.get(
        "limit"
    )

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    if not isinstance(
        include_count,
        bool
    ):

        raise ValueError(
            "include_count must be true or false."
        )

    if not isinstance(
        distinct,
        bool
    ):

        raise ValueError(
            "distinct must be true or false."
        )

    validate_return_fields(
        return_fields
    )

    # --------------------------------------------------
    # Filter
    # --------------------------------------------------

    filtered_records = apply_filters(
        tests,
        filters
    )

    # --------------------------------------------------
    # Distinct
    # --------------------------------------------------

    if distinct:

        result_records = apply_distinct(
            filtered_records,
            return_fields
        )

    else:

        result_records = (
            filtered_records
        )

    # --------------------------------------------------
    # Count
    #
    # Count occurs after distinct but before limit.
    # --------------------------------------------------

    matching_count = len(
        result_records
    )

    # --------------------------------------------------
    # Sort
    # --------------------------------------------------

    sorted_records = sort_records(
        result_records,
        sort_config
    )

    # --------------------------------------------------
    # Limit
    # --------------------------------------------------

    final_records = apply_limit(
        sorted_records,
        limit
    )

    # --------------------------------------------------
    # Projection
    # --------------------------------------------------

    projected_records = (
        project_records(
            final_records,
            return_fields
        )
        if return_fields
        else []
    )

    return {
        "count": (
            matching_count
            if include_count
            else None
        ),
        "records": final_records,
        "projected_records": projected_records,
        "return_fields": return_fields,
        "filters": filters,
        "distinct": distinct,
        "sort": sort_config,
        "limit": limit,
    }


# --------------------------------------------------
# Source metadata
# --------------------------------------------------

def get_source_metadata(
    records
):

    if not records:
        return []

    sources = {}

    for record in records:

        source = record[
            "source"
        ]

        page = record[
            "page"
        ]

        if source not in sources:

            sources[source] = set()

        sources[source].add(
            page
        )

    formatted_sources = []

    for source, pages in sources.items():

        formatted_sources.append({
            "source": source,
            "pages": sorted(pages),
        })

    return formatted_sources


# --------------------------------------------------
# Tests
# --------------------------------------------------

if __name__ == "__main__":

    TEST_QUERIES = [

        {
            "name": "Count all tests",
            "query": {
                "filters": [],
                "return_fields": [],
                "include_count": True,
                "distinct": False,
                "sort": None,
                "limit": None,
            },
        },

        {
            "name": "List unique domains",
            "query": {
                "filters": [],
                "return_fields": [
                    "domain",
                ],
                "include_count": True,
                "distinct": True,
                "sort": None,
                "limit": None,
            },
        },

        {
            "name": "Social Cognition tests",
            "query": {
                "filters": [
                    {
                        "field": "domain",
                        "operator": "equals",
                        "value": "Social Cognition",
                    }
                ],
                "return_fields": [
                    "test_name",
                ],
                "include_count": True,
                "distinct": False,
                "sort": None,
                "limit": None,
            },
        },

        {
            "name": "Working Memory tests",
            "query": {
                "filters": [
                    {
                        "field": "subdomain",
                        "operator": "equals",
                        "value": "Working Memory",
                    }
                ],
                "return_fields": [
                    "test_name",
                    "duration_minutes",
                ],
                "include_count": True,
                "distinct": False,
                "sort": None,
                "limit": None,
            },
        },

        {
            "name": "Tests longer than 5 minutes",
            "query": {
                "filters": [
                    {
                        "field": "duration_minutes",
                        "operator": "greater_than",
                        "value": 5,
                    }
                ],
                "return_fields": [
                    "test_name",
                    "duration_minutes",
                ],
                "include_count": True,
                "distinct": False,
                "sort": {
                    "field": "duration_minutes",
                    "direction": "desc",
                },
                "limit": None,
            },
        },

        {
            "name": "Tests shorter than 3 minutes",
            "query": {
                "filters": [
                    {
                        "field": "duration_minutes",
                        "operator": "less_than",
                        "value": 3,
                    }
                ],
                "return_fields": [
                    "test_name",
                    "duration_minutes",
                ],
                "include_count": True,
                "distinct": False,
                "sort": {
                    "field": "duration_minutes",
                    "direction": "asc",
                },
                "limit": None,
            },
        },

        {
            "name": (
                "Executive Function tests "
                "at least 5 minutes"
            ),
            "query": {
                "filters": [
                    {
                        "field": "domain",
                        "operator": "equals",
                        "value": "Executive Function",
                    },
                    {
                        "field": "duration_minutes",
                        "operator": "greater_than_or_equal",
                        "value": 5,
                    },
                ],
                "return_fields": [
                    "test_name",
                    "duration_minutes",
                ],
                "include_count": True,
                "distinct": False,
                "sort": {
                    "field": "duration_minutes",
                    "direction": "desc",
                },
                "limit": None,
            },
        },

        {
            "name": "Tests without listed duration",
            "query": {
                "filters": [
                    {
                        "field": "duration_minutes",
                        "operator": "is_null",
                        "value": None,
                    }
                ],
                "return_fields": [
                    "test_name",
                ],
                "include_count": True,
                "distinct": False,
                "sort": None,
                "limit": None,
            },
        },

        {
            "name": "Three longest listed tests",
            "query": {
                "filters": [
                    {
                        "field": "duration_minutes",
                        "operator": "is_not_null",
                        "value": None,
                    }
                ],
                "return_fields": [
                    "test_name",
                    "duration_minutes",
                ],
                "include_count": False,
                "distinct": False,
                "sort": {
                    "field": "duration_minutes",
                    "direction": "desc",
                },
                "limit": 3,
            },
        },

        {
            "name": "Tests longer than 100 minutes",
            "query": {
                "filters": [
                    {
                        "field": "duration_minutes",
                        "operator": "greater_than",
                        "value": 100,
                    }
                ],
                "return_fields": [
                    "test_name",
                ],
                "include_count": True,
                "distinct": False,
                "sort": None,
                "limit": None,
            },
        },

        {
            "name": "Penn N-Back metadata",
            "query": {
                "filters": [
                    {
                        "field": "test_name",
                        "operator": "equals",
                        "value": "Penn N-Back Test",
                    }
                ],
                "return_fields": [
                    "test_name",
                    "domain",
                    "subdomain",
                    "duration_minutes",
                ],
                "include_count": False,
                "distinct": False,
                "sort": None,
                "limit": None,
            },
        },
    ]


    for test_case in TEST_QUERIES:

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"TEST: {test_case['name']}"
        )

        print(
            "=" * 80
        )

        result = execute_catalog_query(
            test_case["query"]
        )

        print(
            f"Count: {result['count']}"
        )

        print(
            "Projected records:"
        )

        if not result[
            "projected_records"
        ]:

            print(
                "(none)"
            )

        for record in result[
            "projected_records"
        ]:

            print(
                record
            )