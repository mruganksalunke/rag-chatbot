from catalog import (
    execute_catalog_query,
    get_source_metadata,
    tests,
)

from catalog_router import (
    route_catalog_question,
)


def compress_pages(pages):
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


def records_for_test_names(
    test_names
):
    if not test_names:
        return []

    wanted = set(
        test_names
    )

    return [
        record
        for record in tests
        if record.get(
            "test_name"
        )
        in wanted
    ]


def format_catalog_wide_source():
    return format_sources(
        tests
    )


def format_scope_source(
    scope_test_names
):
    return format_sources(
        records_for_test_names(
            scope_test_names
        )
    )


def format_duration(value):
    if value is None:
        return None

    if value == 1:
        return "1 minute"

    return f"{value:g} minutes"


def format_value(
    field,
    value
):
    if value is None:
        return "not listed"

    if field == "duration_minutes":
        return format_duration(value)

    return str(value)


def format_english_list(values):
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


def describe_filter(filter_rule):
    field = filter_rule.get(
        "field"
    )

    operator = filter_rule.get(
        "operator"
    )

    value = filter_rule.get(
        "value"
    )

    if field == "domain":
        if operator == "equals":
            return (
                f"in the {value} domain"
            )

        if operator == "not_equals":
            return (
                f"outside the {value} domain"
            )

    if field == "subdomain":
        if operator == "equals":
            return (
                f"associated with {value}"
            )

        if operator == "contains":
            return (
                "with a subdomain containing "
                f"{value}"
            )

        if operator == "not_equals":
            return (
                f"not associated with {value}"
            )

    if field == "test_name":
        if operator == "equals":
            return (
                f"named {value}"
            )

        if operator == "contains":
            return (
                "with a name containing "
                f"{value}"
            )

    if field == "duration_minutes":
        duration = (
            format_duration(value)
            if value is not None
            else None
        )

        if operator == "equals":
            return (
                "with a listed duration of "
                f"{duration}"
            )

        if operator == "not_equals":
            return (
                "with a listed duration other "
                f"than {duration}"
            )

        if operator == "greater_than":
            return (
                "with listed durations greater "
                f"than {duration}"
            )

        if operator == "greater_than_or_equal":
            return (
                "with listed durations of at "
                f"least {duration}"
            )

        if operator == "less_than":
            return (
                "with listed durations less "
                f"than {duration}"
            )

        if operator == "less_than_or_equal":
            return (
                "with listed durations of at "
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

    return (
        f"where {field} "
        f"{operator} {value}"
    )


def describe_filters(filters):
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

    return " and ".join(
        descriptions
    )


def format_projected_record(
    record,
    return_fields
):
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
            return str(test_name)

        extra_values = []

        for field in extra_fields:
            value = format_value(
                field,
                record.get(field),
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
                extra_values.append(value)

        return (
            f"{test_name} "
            f"({'; '.join(extra_values)})"
        )

    if len(return_fields) == 1:
        field = return_fields[0]

        return format_value(
            field,
            record.get(field),
        )

    parts = []

    for field in return_fields:
        value = format_value(
            field,
            record.get(field),
        )

        parts.append(
            f"{field}: {value}"
        )

    return "; ".join(parts)


def format_projected_records(
    projected_records,
    return_fields
):
    values = [
        format_projected_record(
            record,
            return_fields,
        )
        for record in projected_records
    ]

    return format_english_list(
        values
    )


def requested_value_is_missing(result):
    projected_records = result.get(
        "projected_records",
        [],
    )

    return_fields = result.get(
        "return_fields",
        [],
    )

    filters = result.get(
        "filters",
        [],
    )

    if len(projected_records) != 1:
        return False

    specific_test_lookup = any(
        (
            filter_rule.get("field")
            == "test_name"
        )
        and (
            filter_rule.get("operator")
            == "equals"
        )
        for filter_rule in filters
    )

    scope_test_names = result.get(
        "scope_test_names",
        [],
    )

    if (
        not specific_test_lookup
        and len(scope_test_names) != 1
    ):
        return False

    record = projected_records[0]

    for field in return_fields:
        if (
            field != "test_name"
            and record.get(field)
            is None
        ):
            return True

    return False


def format_known_missing_result(result):
    """
    Format an authoritative structured NULL as an answerable fact.

    A missing catalog value is not the same as a failed retrieval.
    For authoritative fields such as duration_minutes, domain, and
    subdomain, NULL means the catalog does not list that value.
    """

    projected_records = result.get(
        "projected_records",
        [],
    )

    return_fields = result.get(
        "return_fields",
        [],
    )

    if len(projected_records) != 1:
        return None

    projected = projected_records[0]
    records = result.get(
        "records",
        [],
    )

    test_name = projected.get(
        "test_name"
    )

    if (
        not test_name
        and records
    ):
        test_name = records[0].get(
            "test_name"
        )

    missing_fields = [
        field
        for field in return_fields
        if (
            field != "test_name"
            and projected.get(field)
            is None
        )
    ]

    if not missing_fields:
        return None

    if (
        test_name
        and missing_fields
        == ["duration_minutes"]
    ):
        answer = (
            "The PennCNB Explore Tests catalog "
            "does not list a duration for "
            f"the {test_name}."
        )

    elif (
        test_name
        and missing_fields
        == ["domain"]
    ):
        answer = (
            "The PennCNB Explore Tests catalog "
            "does not list a domain for "
            f"the {test_name}."
        )

    elif (
        test_name
        and missing_fields
        == ["subdomain"]
    ):
        answer = (
            "The PennCNB Explore Tests catalog "
            "does not list a subdomain for "
            f"the {test_name}."
        )

    else:
        labels = [
            (
                "duration"
                if field
                == "duration_minutes"
                else field.replace("_", " ")
            )
            for field in missing_fields
        ]

        missing_text = format_english_list(
            labels
        )

        if test_name:
            answer = (
                "The PennCNB Explore Tests catalog "
                f"does not list {missing_text} for "
                f"the {test_name}."
            )
        else:
            answer = (
                "The PennCNB Explore Tests catalog "
                f"does not list {missing_text} for "
                "the requested test."
            )

    citation = format_sources(
        records
    )

    if citation:
        answer += f" {citation}"

    return answer


def format_single_test_result(
    projected_record,
    return_fields
):
    if "test_name" not in return_fields:
        return None

    test_name = projected_record.get(
        "test_name"
    )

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


def comparison_field_label(
    field
):
    if field == "duration_minutes":
        return "listed duration"

    if field == "domain":
        return "domain"

    if field == "subdomain":
        return "subdomain"

    if field == "test_name":
        return "test name"

    return field


def format_comparison_answer(
    result
):
    comparison_result = result.get(
        "comparison_result"
    )

    if not comparison_result:
        return None

    field = comparison_result.get(
        "field"
    )

    operator = comparison_result.get(
        "operator"
    )

    complete = comparison_result.get(
        "complete",
        False,
    )

    value = comparison_result.get(
        "value"
    )

    records = result.get(
        "records",
        [],
    )

    scope_test_names = result.get(
        "scope_test_names",
        [],
    )

    citation = format_sources(
        records
    )

    if (
        not records
        and scope_test_names
    ):
        citation = format_scope_source(
            scope_test_names
        )

    if operator != "all_equal":
        return None

    names = [
        record.get(
            "test_name"
        )
        for record in records
        if record.get(
            "test_name"
        )
    ]

    name_text = format_english_list(
        names
    )

    if not complete:
        label = comparison_field_label(
            field
        )

        answer = (
            "The PennCNB Explore Tests catalog does not list "
            f"a {label} for every referenced test, so it "
            "cannot determine whether they are the same."
        )

        if citation:
            answer += (
                f" {citation}"
            )

        return answer

    if value is True:
        shared_value = None

        if records:
            shared_value = records[0].get(
                field
            )

        if field == "duration_minutes":
            formatted_value = format_duration(
                shared_value
            )

            if len(names) == 2:
                answer = (
                    f"Yes. {name_text} are both listed as "
                    f"{formatted_value}."
                )
            else:
                answer = (
                    f"Yes. {name_text} are all listed as "
                    f"{formatted_value}."
                )

        elif field == "domain":
            answer = (
                f"Yes. {name_text} are all in the "
                f"{shared_value} domain."
            )

        elif field == "subdomain":
            answer = (
                f"Yes. {name_text} have the same listed "
                f"subdomain: {shared_value}."
            )

        else:
            answer = (
                f"Yes. The referenced tests have the same "
                f"{comparison_field_label(field)}."
            )

    else:
        values = format_projected_records(
            result.get(
                "projected_records",
                [],
            ),
            result.get(
                "return_fields",
                [],
            ),
        )

        if field == "duration_minutes":
            answer = (
                "No. The referenced tests do not all have the "
                f"same listed duration: {values}."
            )

        elif field == "domain":
            answer = (
                "No. The referenced tests are not all in the "
                f"same domain: {values}."
            )

        elif field == "subdomain":
            answer = (
                "No. The referenced tests do not all have the "
                f"same listed subdomain: {values}."
            )

        else:
            answer = (
                "No. The referenced tests do not all have the "
                f"same {comparison_field_label(field)}: {values}."
            )

    if citation:
        answer += (
            f" {citation}"
        )

    return answer


def format_catalog_result(
    query,
    result
):
    filters = result.get(
        "filters",
        [],
    )

    return_fields = result.get(
        "return_fields",
        [],
    )

    projected_records = result.get(
        "projected_records",
        [],
    )

    records = result.get(
        "records",
        [],
    )

    count = result.get(
        "count"
    )

    distinct = result.get(
        "distinct",
        False,
    )

    sort_config = result.get(
        "sort"
    )

    limit = result.get(
        "limit"
    )

    scope_test_names = result.get(
        "scope_test_names",
        [],
    )

    tie_expanded = result.get(
        "tie_expanded",
        False,
    )

    tie_value = result.get(
        "tie_value"
    )

    scoped = bool(
        scope_test_names
    )

    filter_description = describe_filters(
        filters
    )

    citation = format_sources(
        records
    )

    comparison_answer = format_comparison_answer(
        result
    )

    if comparison_answer is not None:
        return comparison_answer

    if requested_value_is_missing(
        result
    ):
        return format_known_missing_result(
            result
        )

    if not records:
        if scoped:
            source_citation = (
                format_scope_source(
                    scope_test_names
                )
            )

            if filter_description:
                answer = (
                    "Among the referenced tests, "
                    f"none are {filter_description}."
                )
            else:
                answer = (
                    "None of the referenced tests "
                    "match the request."
                )

        else:
            source_citation = (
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

        if source_citation:
            answer += (
                f" {source_citation}"
            )

        return answer

    if (
        count is not None
        and not return_fields
    ):
        noun = (
            "test"
            if count == 1
            else "tests"
        )

        if scoped:
            if filter_description:
                answer = (
                    "Among the referenced tests, "
                    f"{count} {noun} are "
                    f"{filter_description}."
                )
            else:
                answer = (
                    "The referenced set contains "
                    f"{count} {noun}."
                )

        elif not filters:
            answer = (
                "The PennCNB Explore Tests "
                f"catalog lists {count} tests."
            )

        elif filter_description:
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

    if len(projected_records) == 1:
        single_answer = (
            format_single_test_result(
                projected_records[0],
                return_fields,
            )
        )

        if single_answer is not None:
            if citation:
                single_answer += (
                    f" {citation}"
                )

            return single_answer

    if distinct:
        values = format_projected_records(
            projected_records,
            return_fields,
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

        if scoped:
            if count is not None:
                answer = (
                    "Among the referenced tests, "
                    f"there are {count} unique "
                    f"{label}: {values}."
                )
            else:
                answer = (
                    "Among the referenced tests, "
                    f"the {label} are: {values}."
                )

        elif count is not None:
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
            return_fields,
        )

        position_word = (
            "longest"
            if direction == "desc"
            else "shortest"
        )

        if (
            tie_expanded
            and limit == 1
        ):
            duration_text = (
                format_duration(
                    tie_value
                )
                if tie_value is not None
                else None
            )

            names = [
                record.get(
                    "test_name"
                )
                for record in records
                if record.get(
                    "test_name"
                )
            ]

            name_text = (
                format_english_list(
                    names
                )
            )

            if duration_text:
                answer = (
                    f"{name_text} are tied for "
                    f"{position_word} at "
                    f"{duration_text}."
                )
            else:
                answer = (
                    f"{name_text} are tied for "
                    f"{position_word}."
                )

            if scoped:
                answer = (
                    "Among the referenced tests, "
                    + answer
                )

            if citation:
                answer += (
                    f" {citation}"
                )

            return answer

        description = (
            f"{limit} longest"
            if direction == "desc"
            else f"{limit} shortest"
        )

        if tie_expanded:
            boundary_text = (
                format_duration(
                    tie_value
                )
                if tie_value is not None
                else "the cutoff"
            )

            if scoped:
                answer = (
                    "Among the referenced tests, "
                    f"the {description} positions "
                    f"include a tie at {boundary_text}: "
                    f"{values}."
                )
            else:
                answer = (
                    f"The {description} positions "
                    f"include a tie at {boundary_text}: "
                    f"{values}."
                )

        elif scoped:
            answer = (
                "Among the referenced tests, "
                f"the {description} "
                f"{'test is' if limit == 1 else 'tests are'}: "
                f"{values}."
            )

        else:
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

    if (
        count is not None
        and return_fields
    ):
        values = format_projected_records(
            projected_records,
            return_fields,
        )

        noun = (
            "test"
            if count == 1
            else "tests"
        )

        if scoped:
            if filter_description:
                answer = (
                    "Among the referenced tests, "
                    f"{count} {noun} are "
                    f"{filter_description}: "
                    f"{values}."
                )
            else:
                answer = (
                    "Among the referenced tests, "
                    f"there are {count} {noun}: "
                    f"{values}."
                )

        elif filter_description:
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

    if return_fields:
        values = format_projected_records(
            projected_records,
            return_fields,
        )

        if scoped:
            if filter_description:
                answer = (
                    "Among the referenced tests, "
                    f"the tests {filter_description} "
                    f"are: {values}."
                )
            else:
                answer = (
                    "For the referenced tests: "
                    f"{values}."
                )

        elif filter_description:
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

    return None


def get_catalog_attempt(
    question,
    scope_test_names=None,
):
    route = route_catalog_question(
        question,
        scope_test_names=(
            scope_test_names
        ),
    )

    if not route[
        "use_catalog"
    ]:
        return {
            "use_catalog": False,
            "answer": None,
            "query": None,
            "result": None,
            "missing_requested_value": False,
        }

    query = dict(
        route["query"]
    )

    if scope_test_names:
        query[
            "scope_test_names"
        ] = list(
            scope_test_names
        )

    result = execute_catalog_query(
        query
    )

    missing_requested_value = (
        requested_value_is_missing(
            result
        )
    )

    answer = format_catalog_result(
        query,
        result,
    )

    return {
        "use_catalog": True,
        "answer": answer,
        "query": query,
        "result": result,
        "missing_requested_value": (
            missing_requested_value
        ),
    }


def answer_catalog_question(
    question,
    scope_test_names=None,
):
    attempt = get_catalog_attempt(
        question,
        scope_test_names=(
            scope_test_names
        ),
    )

    return attempt[
        "answer"
    ]
