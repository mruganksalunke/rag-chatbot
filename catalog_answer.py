from catalog import (
    execute_catalog_query,
    get_source_metadata,
    tests,
)

from catalog_router import (
    route_catalog_question,
)


# --------------------------------------------------
# Page / citation formatting
# --------------------------------------------------

def compress_pages(pages):
    """
    Convert page lists into readable page ranges.

    Examples:

    [1]       -> "p. 1"
    [1, 2, 3] -> "pp. 1-3"
    [1, 3]    -> "pp. 1, 3"
    """

    if not pages:
        return ""

    pages = sorted(set(pages))

    ranges = []

    start = pages[0]
    previous = pages[0]

    for page in pages[1:]:

        if page == previous + 1:
            previous = page
            continue

        if start == previous:
            ranges.append(
                str(start)
            )

        else:
            ranges.append(
                f"{start}-{previous}"
            )

        start = page
        previous = page

    if start == previous:

        ranges.append(
            str(start)
        )

    else:

        ranges.append(
            f"{start}-{previous}"
        )

    prefix = (
        "p."
        if len(pages) == 1
        else "pp."
    )

    return (
        f"{prefix} "
        + ", ".join(ranges)
    )


def format_sources(records):
    """
    Create citation text from catalog records.
    """

    metadata = get_source_metadata(
        records
    )

    if not metadata:
        return ""

    citations = []

    for source_info in metadata:

        source = source_info[
            "source"
        ]

        pages = compress_pages(
            source_info[
                "pages"
            ]
        )

        citations.append(
            f"{source}, {pages}"
        )

    return (
        "("
        + "; ".join(citations)
        + ")"
    )


def format_catalog_wide_source():
    """
    Citation used for valid zero-result queries.

    A zero-result answer is based on checking the
    entire approved catalog rather than on matching rows.
    """

    citation = format_sources(
        tests
    )

    return citation


# --------------------------------------------------
# Basic value formatting
# --------------------------------------------------

def format_duration(value):
    """
    Format duration values.
    """

    if value is None:
        return None

    if value == 1:
        return "1 minute"

    return f"{value:g} minutes"


def format_value(
    field,
    value
):
    """
    Format one catalog value based on its field.
    """

    if value is None:
        return "not listed"

    if field == "duration_minutes":

        return format_duration(
            value
        )

    return str(value)


def format_english_list(values):
    """
    Convert a Python list into natural English.

    ["A"]       -> A
    ["A", "B"]  -> A and B
    ["A","B","C"] -> A, B, and C
    """

    values = [
        str(value)
        for value in values
    ]

    if not values:
        return ""

    if len(values) == 1:
        return values[0]

    if len(values) == 2:

        return (
            f"{values[0]} and "
            f"{values[1]}"
        )

    return (
        ", ".join(
            values[:-1]
        )
        + f", and {values[-1]}"
    )


# --------------------------------------------------
# Filter descriptions
# --------------------------------------------------

def describe_filter(
    filter_rule
):
    """
    Convert one structured filter into readable English.
    """

    field = filter_rule.get(
        "field"
    )

    operator = filter_rule.get(
        "operator"
    )

    value = filter_rule.get(
        "value"
    )

    # --------------------------------------------------
    # Domain
    # --------------------------------------------------

    if field == "domain":

        if operator == "equals":

            return (
                f"in the {value} domain"
            )

        if operator == "not_equals":

            return (
                f"outside the {value} domain"
            )

    # --------------------------------------------------
    # Subdomain
    # --------------------------------------------------

    if field == "subdomain":

        if operator == "equals":

            return (
                f"associated with {value}"
            )

        if operator == "contains":

            return (
                f"with a subdomain containing "
                f"{value}"
            )

        if operator == "not_equals":

            return (
                f"not associated with {value}"
            )

    # --------------------------------------------------
    # Test name
    # --------------------------------------------------

    if field == "test_name":

        if operator == "equals":

            return (
                f"named {value}"
            )

        if operator == "contains":

            return (
                f"with a name containing "
                f"{value}"
            )

    # --------------------------------------------------
    # Duration
    # --------------------------------------------------

    if field == "duration_minutes":

        duration = (
            format_duration(value)
            if value is not None
            else None
        )

        if operator == "equals":

            return (
                f"with a listed duration of "
                f"{duration}"
            )

        if operator == "not_equals":

            return (
                f"with a listed duration other "
                f"than {duration}"
            )

        if operator == "greater_than":

            return (
                f"with listed durations greater "
                f"than {duration}"
            )

        if operator == "greater_than_or_equal":

            return (
                f"with listed durations of at "
                f"least {duration}"
            )

        if operator == "less_than":

            return (
                f"with listed durations less "
                f"than {duration}"
            )

        if operator == "less_than_or_equal":

            return (
                f"with listed durations of at "
                f"most {duration}"
            )

        if operator == "is_null":

            return (
                "without a listed duration"
            )

        if operator == "is_not_null":

            return (
                "with a listed duration"
            )

    # --------------------------------------------------
    # Generic fallback
    # --------------------------------------------------

    return (
        f"where {field} {operator} {value}"
    )


def describe_filters(filters):
    """
    Convert all AND-connected filters into readable text.
    """

    if not filters:
        return ""

    descriptions = [
        describe_filter(
            filter_rule
        )
        for filter_rule in filters
    ]

    if len(descriptions) == 1:

        return descriptions[0]

    return (
        " and ".join(
            descriptions
        )
    )


# --------------------------------------------------
# Row formatting
# --------------------------------------------------

def format_projected_record(
    record,
    return_fields
):
    """
    Format one projected result row.

    Examples:

    {"test_name": "N-Back"}
        -> N-Back

    {
        "test_name": "N-Back",
        "duration_minutes": 10
    }
        -> Penn N-Back Test (10 minutes)
    """

    # --------------------------------------------------
    # Test name + additional fields
    # --------------------------------------------------

    if "test_name" in return_fields:

        test_name = record.get(
            "test_name"
        )

        extra_fields = [
            field
            for field in return_fields
            if field != "test_name"
        ]

        if not extra_fields:

            return str(
                test_name
            )

        extra_values = []

        for field in extra_fields:

            value = format_value(
                field,
                record.get(field)
            )

            if field == "domain":

                extra_values.append(
                    f"domain: {value}"
                )

            elif field == "subdomain":

                extra_values.append(
                    f"subdomain: {value}"
                )

            else:

                extra_values.append(
                    value
                )

        return (
            f"{test_name} "
            f"({'; '.join(extra_values)})"
        )

    # --------------------------------------------------
    # Single field without test name
    # --------------------------------------------------

    if len(return_fields) == 1:

        field = return_fields[0]

        return format_value(
            field,
            record.get(field)
        )

    # --------------------------------------------------
    # Multiple fields without test name
    # --------------------------------------------------

    parts = []

    for field in return_fields:

        value = format_value(
            field,
            record.get(field)
        )

        parts.append(
            f"{field}: {value}"
        )

    return "; ".join(
        parts
    )


def format_projected_records(
    projected_records,
    return_fields
):
    """
    Format all returned result rows.
    """

    values = [
        format_projected_record(
            record,
            return_fields
        )
        for record in projected_records
    ]

    return format_english_list(
        values
    )


# --------------------------------------------------
# Detect missing requested values
# --------------------------------------------------

def requested_value_is_missing(
    result
):
    """
    Detect a specific lookup where the requested
    field exists in the schema but the catalog value
    is missing.

    Example:

    User:
        How long is the Stroop Test?

    Catalog:
        duration_minutes = None

    In that situation we return None so prose RAG
    gets a chance to find an answer elsewhere.
    """

    projected_records = result.get(
        "projected_records",
        []
    )

    return_fields = result.get(
        "return_fields",
        []
    )

    filters = result.get(
        "filters",
        []
    )

    if len(projected_records) != 1:
        return False

    # This behavior is mainly for specific test lookups.
    specific_test_lookup = any(
        filter_rule.get("field")
        == "test_name"

        and filter_rule.get("operator")
        == "equals"

        for filter_rule in filters
    )

    if not specific_test_lookup:
        return False

    record = projected_records[0]

    for field in return_fields:

        if (
            field != "test_name"
            and record.get(field) is None
        ):
            return True

    return False


# --------------------------------------------------
# Special formatting for single-test metadata
# --------------------------------------------------

def format_single_test_result(
    projected_record,
    return_fields
):
    """
    Produce concise answers for single-test metadata
    lookups.
    """

    if "test_name" not in return_fields:
        return None

    test_name = projected_record.get(
        "test_name"
    )

    # --------------------------------------------------
    # Duration
    # --------------------------------------------------

    if return_fields == [
        "test_name",
        "duration_minutes",
    ]:

        duration = format_duration(
            projected_record.get(
                "duration_minutes"
            )
        )

        if duration is None:
            return None

        return (
            f"{test_name} is listed as "
            f"{duration}."
        )

    # --------------------------------------------------
    # Domain
    # --------------------------------------------------

    if return_fields == [
        "test_name",
        "domain",
    ]:

        domain = projected_record.get(
            "domain"
        )

        if domain is None:
            return None

        return (
            f"{test_name} is in the "
            f"{domain} domain."
        )

    # --------------------------------------------------
    # Subdomain
    # --------------------------------------------------

    if return_fields == [
        "test_name",
        "subdomain",
    ]:

        subdomain = projected_record.get(
            "subdomain"
        )

        if subdomain is None:
            return None

        return (
            f"{test_name} is associated with "
            f"the {subdomain} subdomain."
        )

    return None


# --------------------------------------------------
# Main formatter
# --------------------------------------------------

def format_catalog_result(
    query,
    result
):
    """
    Convert a validated structured query result into
    a deterministic user-facing answer.

    No LLM is used here.
    """

    filters = result.get(
        "filters",
        []
    )

    return_fields = result.get(
        "return_fields",
        []
    )

    projected_records = result.get(
        "projected_records",
        []
    )

    records = result.get(
        "records",
        []
    )

    count = result.get(
        "count"
    )

    distinct = result.get(
        "distinct",
        False
    )

    sort_config = result.get(
        "sort"
    )

    limit = result.get(
        "limit"
    )

    filter_description = (
        describe_filters(
            filters
        )
    )

    citation = format_sources(
        records
    )

    # --------------------------------------------------
    # Missing value fallback
    # --------------------------------------------------

    if requested_value_is_missing(
        result
    ):

        return None

    # --------------------------------------------------
    # ZERO RESULTS
    # --------------------------------------------------

    if not records:

        catalog_citation = (
            format_catalog_wide_source()
        )

        if filter_description:

            answer = (
                "The PennCNB Explore Tests "
                "catalog contains no tests "
                f"{filter_description}."
            )

        else:

            answer = (
                "The PennCNB Explore Tests "
                "catalog contains no matching "
                "records."
            )

        if catalog_citation:

            answer += (
                f" {catalog_citation}"
            )

        return answer

    # --------------------------------------------------
    # COUNT ONLY
    # --------------------------------------------------

    if (
        count is not None
        and not return_fields
    ):

        if not filters:

            answer = (
                "The PennCNB Explore Tests "
                f"catalog lists {count} tests."
            )

        elif filter_description:

            noun = (
                "test"
                if count == 1
                else "tests"
            )

            answer = (
                "The PennCNB Explore Tests "
                f"catalog lists {count} "
                f"{noun} "
                f"{filter_description}."
            )

        else:

            answer = (
                "The PennCNB Explore Tests "
                f"catalog lists {count} "
                "matching tests."
            )

        if citation:

            answer += (
                f" {citation}"
            )

        return answer

    # --------------------------------------------------
    # SINGLE TEST LOOKUP
    # --------------------------------------------------

    if len(
        projected_records
    ) == 1:

        single_answer = (
            format_single_test_result(
                projected_records[0],
                return_fields
            )
        )

        if single_answer is not None:

            if citation:

                single_answer += (
                    f" {citation}"
                )

            return single_answer

    # --------------------------------------------------
    # DISTINCT VALUES
    # --------------------------------------------------

    if distinct:

        values = format_projected_records(
            projected_records,
            return_fields
        )

        if len(return_fields) == 1:

            field = return_fields[0]

            if field == "domain":

                label = "domains"

            elif field == "subdomain":

                label = "subdomains"

            elif field == "test_name":

                label = "tests"

            else:

                label = field

        else:

            label = "unique values"

        if count is not None:

            answer = (
                "The PennCNB Explore Tests "
                f"catalog contains {count} unique "
                f"{label}: {values}."
            )

        else:

            answer = (
                "The PennCNB Explore Tests "
                f"catalog lists the following "
                f"{label}: {values}."
            )

        if citation:

            answer += (
                f" {citation}"
            )

        return answer

    # --------------------------------------------------
    # SORTED TOP-N RESULTS
    # --------------------------------------------------

    if (
        sort_config
        and limit is not None
        and sort_config.get("field")
        == "duration_minutes"
    ):

        direction = sort_config.get(
            "direction"
        )

        values = format_projected_records(
            projected_records,
            return_fields
        )

        if direction == "desc":

            description = (
                f"{limit} longest"
            )

        else:

            description = (
                f"{limit} shortest"
            )

        answer = (
            f"The {description} tests with "
            f"listed durations are: "
            f"{values}."
        )

        if citation:

            answer += (
                f" {citation}"
            )

        return answer

    # --------------------------------------------------
    # COUNT + RECORDS
    # --------------------------------------------------

    if (
        count is not None
        and return_fields
    ):

        values = format_projected_records(
            projected_records,
            return_fields
        )

        noun = (
            "test"
            if count == 1
            else "tests"
        )

        if filter_description:

            answer = (
                f"{count} {noun} "
                f"{filter_description}: "
                f"{values}."
            )

        else:

            answer = (
                "The PennCNB Explore Tests "
                f"catalog contains {count} "
                f"{noun}: {values}."
            )

        if citation:

            answer += (
                f" {citation}"
            )

        return answer

    # --------------------------------------------------
    # RECORD LIST
    # --------------------------------------------------

    if return_fields:

        values = format_projected_records(
            projected_records,
            return_fields
        )

        if filter_description:

            answer = (
                "The matching tests "
                f"{filter_description} are: "
                f"{values}."
            )

        else:

            answer = (
                "The PennCNB Explore Tests "
                f"catalog lists: {values}."
            )

        if citation:

            answer += (
                f" {citation}"
            )

        return answer

    # --------------------------------------------------
    # Fallback
    # --------------------------------------------------

    return None


# --------------------------------------------------
# Complete structured-answer pipeline
# --------------------------------------------------

def answer_catalog_question(
    question
):
    """
    Attempt to answer a question using the structured
    Explore Tests catalog.

    Returns:

    str
        if the structured catalog can answer.

    None
        if the question should fall through to prose RAG.
    """

    route = route_catalog_question(
        question
    )

    if not route[
        "use_catalog"
    ]:

        return None

    query = route[
        "query"
    ]

    result = execute_catalog_query(
        query
    )

    return format_catalog_result(
        query,
        result
    )


# --------------------------------------------------
# Test complete structured-answer pipeline
# --------------------------------------------------

if __name__ == "__main__":

    TEST_QUESTIONS = [

        "How many tests does CNB have?",

        "What are the test domains?",

        "How many unique domains are there?",

        (
            "Which tests are in the "
            "Executive Function domain?"
        ),

        (
            "How many Social Cognition "
            "tests are there?"
        ),

        (
            "Which tests are associated "
            "with Working Memory?"
        ),

        "How long is the Penn N-Back Test?",

        (
            "What domain is the "
            "Penn N-Back Test in?"
        ),

        (
            "What subdomain is the "
            "Penn N-Back Test in?"
        ),

        (
            "How many tests are more than "
            "5 minutes? Name all those tests."
        ),

        (
            "Which tests take less than "
            "3 minutes?"
        ),

        (
            "Which Executive Function tests "
            "are 5 minutes or longer?"
        ),

        (
            "Which tests take between "
            "3 and 6 minutes?"
        ),

        (
            "Which tests have no "
            "duration listed?"
        ),

        (
            "Which tests have a "
            "duration listed?"
        ),

        "What are the three longest tests?",

        "What are the two shortest tests?",

        (
            "Which tests take more than "
            "100 minutes?"
        ),

        (
            "How long is the Stroop Test?"
        ),

        "How do I skip a CNB test?",

        (
            "What does the Penn N-Back "
            "Test measure?"
        ),
    ]


    for question in TEST_QUESTIONS:

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"QUESTION: {question}"
        )

        print(
            "=" * 80
        )

        answer = answer_catalog_question(
            question
        )

        if answer is None:

            print(
                "ROUTE TO PROSE RAG"
            )

        else:

            print(
                answer
            )