from catalog import (
    execute_catalog_query,
    get_source_metadata,
)

from catalog_router import (
    route_catalog_question,
)


# --------------------------------------------------
# Page / citation formatting
# --------------------------------------------------

def compress_pages(pages):
    """
    Convert page lists into readable ranges.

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
            ranges.append(str(start))
        else:
            ranges.append(
                f"{start}-{previous}"
            )

        start = page
        previous = page

    if start == previous:
        ranges.append(str(start))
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
    Create source citations from catalog records.
    """

    metadata = get_source_metadata(
        records
    )

    if not metadata:
        return ""

    citations = []

    for source in metadata:

        filename = source["source"]
        pages = compress_pages(
            source["pages"]
        )

        citations.append(
            f"{filename}, {pages}"
        )

    return (
        "("
        + "; ".join(citations)
        + ")"
    )


# --------------------------------------------------
# Generic value formatting
# --------------------------------------------------

def format_duration(value):
    """
    Format catalog duration values.
    """

    if value is None:
        return None

    if value == 1:
        return "1 minute"

    return f"{value:g} minutes"


def format_list(values):
    """
    Convert values into readable English.

    Example:
    ["A", "B", "C"]
    -> "A, B, and C"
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
        ", ".join(values[:-1])
        + f", and {values[-1]}"
    )


# --------------------------------------------------
# Format catalog result
# --------------------------------------------------

def format_catalog_result(
    route,
    result
):
    """
    Convert an executed structured catalog result
    into a user-facing answer.

    This function does not call an LLM.

    It uses only:
    - the validated structured query
    - the catalog result
    - the requested answer_field
    """

    operation = result["operation"]

    answer_field = route.get(
        "answer_field"
    )

    query = route.get(
        "query",
        {}
    )

    filters = query.get(
        "filters",
        {}
    )

    records = result.get(
        "records",
        []
    )

    citation = format_sources(
        records
    )

    # --------------------------------------------------
    # COUNT
    # --------------------------------------------------

    if operation == "count":

        count = result["count"]

        # If a filtered query unexpectedly returns zero,
        # allow the prose RAG system to try instead.
        if filters and count == 0:
            return None

        # Count all tests
        if not filters:

            answer = (
                "The PennCNB Explore Tests catalog "
                f"lists {count} tests."
            )

        # Count by domain
        elif (
            len(filters) == 1
            and "domain" in filters
        ):

            domain = filters["domain"]

            answer = (
                "The PennCNB Explore Tests catalog "
                f"lists {count} tests in the "
                f"{domain} domain."
            )

        # Generic filtered count
        else:

            answer = (
                "The PennCNB Explore Tests catalog "
                f"contains {count} tests matching "
                "the requested criteria."
            )

        if citation:
            answer += f" {citation}"

        return answer

    # --------------------------------------------------
    # LIST
    # --------------------------------------------------

    if operation == "list":

        values = result.get(
            "values",
            []
        )

        if not values:
            return None

        formatted_values = format_list(
            values
        )

        field = result.get(
            "field"
        )

        if field == "domain":

            answer = (
                "The PennCNB Explore Tests catalog "
                "lists the following domains: "
                f"{formatted_values}."
            )

        elif field == "subdomain":

            answer = (
                "The PennCNB Explore Tests catalog "
                "lists the following subdomains: "
                f"{formatted_values}."
            )

        elif field == "test_name":

            answer = (
                "The PennCNB Explore Tests catalog "
                "lists the following tests: "
                f"{formatted_values}."
            )

        else:

            answer = (
                f"The catalog lists: "
                f"{formatted_values}."
            )

        if citation:
            answer += f" {citation}"

        return answer

    # --------------------------------------------------
    # FILTER / SORT
    # --------------------------------------------------

    if operation in {
        "filter",
        "sort",
    }:

        if not records:
            return None

        # --------------------------------------------------
        # TEST NAME
        # --------------------------------------------------

        if answer_field == "test_name":

            names = [
                record["test_name"]
                for record in records
            ]

            formatted_names = format_list(
                names
            )

            if (
                len(filters) == 1
                and "domain" in filters
            ):

                domain = filters["domain"]

                answer = (
                    f"The {domain} tests are: "
                    f"{formatted_names}."
                )

            elif (
                len(filters) == 1
                and "subdomain" in filters
            ):

                subdomain = filters[
                    "subdomain"
                ]

                answer = (
                    "The tests associated with "
                    f"{subdomain} are: "
                    f"{formatted_names}."
                )

            else:

                answer = (
                    "The matching tests are: "
                    f"{formatted_names}."
                )

            if citation:
                answer += f" {citation}"

            return answer

        # --------------------------------------------------
        # DURATION
        # --------------------------------------------------

        if answer_field == "duration_minutes":

            if len(records) == 1:

                record = records[0]

                test_name = record[
                    "test_name"
                ]

                duration = format_duration(
                    record[
                        "duration_minutes"
                    ]
                )

                if duration is None:

                    answer = (
                        "The PennCNB Explore Tests "
                        "catalog does not list a "
                        f"duration for {test_name}."
                    )

                else:

                    answer = (
                        f"{test_name} is listed as "
                        f"{duration}."
                    )

                if citation:
                    answer += f" {citation}"

                return answer

            lines = []

            for record in records:

                duration = format_duration(
                    record[
                        "duration_minutes"
                    ]
                )

                if duration is None:
                    duration = (
                        "duration not listed"
                    )

                lines.append(
                    f"{record['test_name']}: "
                    f"{duration}"
                )

            answer = (
                "; ".join(lines)
                + "."
            )

            if citation:
                answer += f" {citation}"

            return answer

        # --------------------------------------------------
        # DOMAIN
        # --------------------------------------------------

        if answer_field == "domain":

            if len(records) == 1:

                record = records[0]

                answer = (
                    f"{record['test_name']} is in "
                    f"the {record['domain']} domain."
                )

            else:

                lines = [
                    (
                        f"{record['test_name']}: "
                        f"{record['domain']}"
                    )
                    for record in records
                ]

                answer = (
                    "; ".join(lines)
                    + "."
                )

            if citation:
                answer += f" {citation}"

            return answer

        # --------------------------------------------------
        # SUBDOMAIN
        # --------------------------------------------------

        if answer_field == "subdomain":

            if len(records) == 1:

                record = records[0]

                answer = (
                    f"{record['test_name']} is "
                    "associated with the "
                    f"{record['subdomain']} "
                    "subdomain."
                )

            else:

                lines = [
                    (
                        f"{record['test_name']}: "
                        f"{record['subdomain']}"
                    )
                    for record in records
                ]

                answer = (
                    "; ".join(lines)
                    + "."
                )

            if citation:
                answer += f" {citation}"

            return answer

    # --------------------------------------------------
    # GROUP
    # --------------------------------------------------

    if operation == "group":

        groups = result.get(
            "groups",
            {}
        )

        if not groups:
            return None

        parts = []

        for group_name, group_records in (
            groups.items()
        ):

            parts.append(
                f"{group_name}: "
                f"{len(group_records)}"
            )

        answer = (
            "; ".join(parts)
            + "."
        )

        if citation:
            answer += f" {citation}"

        return answer

    return None


# --------------------------------------------------
# Complete structured-answer pipeline
# --------------------------------------------------

def answer_catalog_question(question):
    """
    Attempt to answer a question using the structured
    Explore Tests catalog.

    Returns:
        str  -> if catalog can answer
        None -> if question should go to prose RAG
    """

    route = route_catalog_question(
        question
    )

    if not route["use_catalog"]:
        return None

    result = execute_catalog_query(
        route["query"]
    )

    return format_catalog_result(
        route,
        result
    )


# --------------------------------------------------
# Test complete structured pipeline
# --------------------------------------------------

if __name__ == "__main__":

    TEST_QUESTIONS = [
        "How many tests does CNB have?",

        "What are the categories of the tests?",

        (
            "Which tests are in the "
            "Executive Function domain?"
        ),

        (
            "Which Executive Function tests "
            "take 5 minutes?"
        ),

        (
            "How many Social Cognition tests "
            "are there?"
        ),

        (
            "Which tests are associated with "
            "Working Memory?"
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