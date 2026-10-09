import json
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CATALOG_FILE = Path(
    "structured_data/explore_tests_catalog.json"
)


# Fields that the structured query system is allowed to use
ALLOWED_FIELDS = {
    "test_name",
    "domain",
    "subdomain",
    "duration_minutes",
    "source",
    "page",
}


# Operations our query engine supports
ALLOWED_OPERATIONS = {
    "count",
    "list",
    "filter",
    "group",
    "sort",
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

def normalize_value(value):
    """
    Normalize strings for case-insensitive comparison.
    Non-string values are returned unchanged.
    """

    if isinstance(value, str):
        return value.lower().strip()

    return value


def values_match(
    record_value,
    requested_value,
    field=None
):
    """
    Compare a catalog value against a requested value.

    Most fields use exact case-insensitive matching.

    Subdomain can contain multiple values separated by
    semicolons, so each subdomain is checked separately.
    """

    if record_value is None:
        return False

    if field == "subdomain":

        record_subdomains = [
            item.strip().lower()
            for item in str(record_value).split(";")
        ]

        requested_value = (
            str(requested_value)
            .strip()
            .lower()
        )

        return (
            requested_value
            in record_subdomains
        )

    return (
        normalize_value(record_value)
        == normalize_value(requested_value)
    )


def validate_field(field):
    """
    Prevent queries from accessing fields that are not
    part of the approved catalog schema.
    """

    if field not in ALLOWED_FIELDS:
        raise ValueError(
            f"Unsupported catalog field: {field}"
        )


# --------------------------------------------------
# Filtering
# --------------------------------------------------

def apply_filters(records, filters):
    """
    Apply one or more exact filters to catalog records.

    Example:

    {
        "domain": "Executive Function",
        "duration_minutes": 5
    }
    """

    if not filters:
        return records

    filtered_records = records

    for field, requested_value in filters.items():

        validate_field(field)

        filtered_records = [
            record
            for record in filtered_records
            if values_match(
                record.get(field),
                requested_value,
                field=field
            )
        ]

    return filtered_records


# --------------------------------------------------
# Query operations
# --------------------------------------------------

def count_records(records):
    """
    Count records.
    """

    return len(records)


def list_values(records, field):
    """
    Return unique values for a field while preserving
    their original source order.
    """

    validate_field(field)

    values = []

    for record in records:

        value = record.get(field)

        if value is None:
            continue

        if value not in values:
            values.append(value)

    return values


def group_records(records, field):
    """
    Group records by a particular field.

    Example:

    group by domain
    """

    validate_field(field)

    groups = {}

    for record in records:

        value = record.get(field)

        if value not in groups:
            groups[value] = []

        groups[value].append(record)

    return groups


def lookup_record(records, field, value):
    """
    Find records matching one particular field/value pair.
    """

    validate_field(field)

    return [
        record
        for record in records
        if values_match(
            record.get(field),
            value
        )
    ]


def sort_records(records, field, descending=False):
    """
    Sort records by a field.

    Records with missing values are placed at the end.
    """

    validate_field(field)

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

    sorted_records = sorted(
        records_with_values,
        key=lambda record: record[field],
        reverse=descending
    )

    return (
        sorted_records
        + records_without_values
    )


# --------------------------------------------------
# Generic query engine
# --------------------------------------------------

def execute_catalog_query(query):
    """
    Execute a structured query against the Explore Tests catalog.

    Supported operations:

    count
    list
    filter
    group
    lookup
    sort
    """

    operation = query.get("operation")

    if operation not in ALLOWED_OPERATIONS:
        raise ValueError(
            f"Unsupported catalog operation: {operation}"
        )

    # Start with the entire catalog
    records = tests.copy()

    # Optional filters may be used with several operations
    filters = query.get("filters", {})

    records = apply_filters(
        records,
        filters
    )

    # --------------------------------------------------
    # COUNT
    #
    # Example:
    # {"operation": "count"}
    #
    # Example with filter:
    # {
    #     "operation": "count",
    #     "filters": {
    #         "domain": "Executive Function"
    #     }
    # }
    # --------------------------------------------------

    if operation == "count":

        return {
            "operation": "count",
            "count": count_records(records),
            "records": records,
        }

    # --------------------------------------------------
    # LIST
    #
    # Example:
    # {
    #     "operation": "list",
    #     "field": "domain"
    # }
    # --------------------------------------------------

    if operation == "list":

        field = query.get("field")

        validate_field(field)

        values = list_values(
            records,
            field
        )

        return {
            "operation": "list",
            "field": field,
            "values": values,
            "records": records,
        }

    # --------------------------------------------------
    # FILTER
    #
    # Example:
    # {
    #     "operation": "filter",
    #     "filters": {
    #         "domain": "Executive Function",
    #         "duration_minutes": 5
    #     }
    # }
    # --------------------------------------------------

    if operation == "filter":

        return {
            "operation": "filter",
            "records": records,
        }

    # --------------------------------------------------
    # GROUP
    #
    # Example:
    # {
    #     "operation": "group",
    #     "field": "domain"
    # }
    # --------------------------------------------------

    if operation == "group":

        field = query.get("field")

        validate_field(field)

        groups = group_records(
            records,
            field
        )

        return {
            "operation": "group",
            "field": field,
            "groups": groups,
            "records": records,
        }

    # --------------------------------------------------
    # LOOKUP
    #
    # Example:
    # {
    #     "operation": "lookup",
    #     "field": "test_name",
    #     "value": "Penn N-Back Test"
    # }
    # --------------------------------------------------

    if operation == "lookup":

        field = query.get("field")
        value = query.get("value")

        validate_field(field)

        matches = lookup_record(
            records,
            field,
            value
        )

        return {
            "operation": "lookup",
            "field": field,
            "value": value,
            "records": matches,
        }

    # --------------------------------------------------
    # SORT
    #
    # Example:
    # {
    #     "operation": "sort",
    #     "field": "duration_minutes",
    #     "descending": True
    # }
    # --------------------------------------------------

    if operation == "sort":

        field = query.get("field")

        validate_field(field)

        descending = query.get(
            "descending",
            False
        )

        sorted_results = sort_records(
            records,
            field,
            descending=descending
        )

        return {
            "operation": "sort",
            "field": field,
            "descending": descending,
            "records": sorted_results,
        }


# --------------------------------------------------
# Source formatting
# --------------------------------------------------

def get_source_metadata(records):
    """
    Return source document and page information
    for records used in an answer.
    """

    if not records:
        return None

    sources = {}

    for record in records:

        source = record["source"]
        page = record["page"]

        if source not in sources:
            sources[source] = set()

        sources[source].add(page)

    formatted_sources = []

    for source, pages in sources.items():

        pages = sorted(pages)

        formatted_sources.append({
            "source": source,
            "pages": pages,
        })

    return formatted_sources


# --------------------------------------------------
# Test the query engine
# --------------------------------------------------

if __name__ == "__main__":

    print("\nTEST 1 - Count all tests")

    query = {
        "operation": "count"
    }

    result = execute_catalog_query(query)

    print(result["count"])


    print("\nTEST 2 - List domains")

    query = {
        "operation": "list",
        "field": "domain"
    }

    result = execute_catalog_query(query)

    for domain in result["values"]:
        print(f"- {domain}")


    print("\nTEST 3 - Executive Function tests")

    query = {
        "operation": "filter",
        "filters": {
            "domain": "Executive Function"
        }
    }

    result = execute_catalog_query(query)

    for test in result["records"]:
        print(
            f"- {test['test_name']}"
        )


    print(
        "\nTEST 4 - Executive Function "
        "tests lasting 5 minutes"
    )

    query = {
        "operation": "filter",
        "filters": {
            "domain": "Executive Function",
            "duration_minutes": 5
        }
    }

    result = execute_catalog_query(query)

    for test in result["records"]:
        print(
            f"- {test['test_name']}"
        )


    print("\nTEST 5 - Count Social Cognition tests")

    query = {
        "operation": "count",
        "filters": {
            "domain": "Social Cognition"
        }
    }

    result = execute_catalog_query(query)

    print(result["count"])


    print("\nTEST 6 - Lookup Penn N-Back Test")

    query = {
        "operation": "lookup",
        "field": "test_name",
        "value": "Penn N-Back Test"
    }

    result = execute_catalog_query(query)

    for test in result["records"]:
        print(test)


    print("\nTEST 7 - Sort tests by duration")

    query = {
        "operation": "sort",
        "field": "duration_minutes",
        "descending": True
    }

    result = execute_catalog_query(query)

    for test in result["records"]:
        print(
            f"{test['test_name']}: "
            f"{test['duration_minutes']}"
        )