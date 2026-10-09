import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from catalog import (
    ALLOWED_OPERATORS,
    QUERYABLE_FIELDS,
    execute_catalog_query,
    tests,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROUTER_MODEL = "gpt-6-luna"


# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY was not found in .env"
    )

client = OpenAI(
    api_key=api_key
)


# --------------------------------------------------
# Catalog vocabulary
# --------------------------------------------------

DOMAINS = sorted({
    test["domain"]
    for test in tests
})


SUBDOMAINS = sorted({
    test["subdomain"]
    for test in tests
})


TEST_NAMES = sorted({
    test["test_name"]
    for test in tests
})


# --------------------------------------------------
# Safe fallback
# --------------------------------------------------

def rag_fallback():
    """
    Standard response used when the catalog should
    not handle the question.
    """

    return {
        "use_catalog": False,
        "query": None,
    }


# --------------------------------------------------
# Parse router response
# --------------------------------------------------

def parse_router_response(text):
    """
    Parse JSON returned by the LLM.

    Invalid responses safely fall back to prose RAG.
    """

    text = text.strip()

    # Remove Markdown code fences if the model
    # unexpectedly returns them.
    if text.startswith("```"):

        lines = text.splitlines()

        if lines:
            lines = lines[1:]

        if (
            lines
            and lines[-1].strip() == "```"
        ):
            lines = lines[:-1]

        text = "\n".join(
            lines
        ).strip()

    try:

        result = json.loads(
            text
        )

    except json.JSONDecodeError:

        return rag_fallback()

    if not isinstance(
        result,
        dict
    ):

        return rag_fallback()

    return result


# --------------------------------------------------
# Validation helpers
# --------------------------------------------------

def is_number(value):
    """
    True for integers/floats, excluding booleans.
    """

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    )


def validate_filter_rule(
    filter_rule
):
    """
    Validate one router-generated filter.

    Example:

    {
        "field": "duration_minutes",
        "operator": "greater_than",
        "value": 5
    }
    """

    if not isinstance(
        filter_rule,
        dict
    ):
        return False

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
        return False

    if operator not in ALLOWED_OPERATORS:
        return False

    # ----------------------------------------------
    # Null operators
    # ----------------------------------------------

    if operator in {
        "is_null",
        "is_not_null",
    }:
        return True

    # All other operators require a value.
    if value is None:
        return False

    # ----------------------------------------------
    # Numeric comparisons
    # ----------------------------------------------

    if operator in {
        "greater_than",
        "greater_than_or_equal",
        "less_than",
        "less_than_or_equal",
    }:

        if field != "duration_minutes":
            return False

        if not is_number(value):
            return False

    # Duration equality must also be numeric.
    if (
        field == "duration_minutes"
        and operator in {
            "equals",
            "not_equals",
        }
        and not is_number(value)
    ):
        return False

    # Contains should only be used on text fields.
    if (
        operator == "contains"
        and field == "duration_minutes"
    ):
        return False

    return True


def validate_return_fields(
    return_fields
):
    """
    Validate requested output fields.
    """

    if not isinstance(
        return_fields,
        list
    ):
        return False

    for field in return_fields:

        if field not in QUERYABLE_FIELDS:
            return False

    return True


def validate_sort(
    sort_config
):
    """
    Validate optional sort configuration.
    """

    if sort_config is None:
        return True

    if not isinstance(
        sort_config,
        dict
    ):
        return False

    field = sort_config.get(
        "field"
    )

    direction = sort_config.get(
        "direction"
    )

    if field not in QUERYABLE_FIELDS:
        return False

    if direction not in {
        "asc",
        "desc",
    }:
        return False

    return True


def validate_catalog_query(
    query
):
    """
    Validate a complete router-generated query.

    This is intentionally strict.

    The LLM may interpret language,
    but Python controls what can execute.
    """

    if not isinstance(
        query,
        dict
    ):
        return False

    # --------------------------------------------------
    # Required schema members
    # --------------------------------------------------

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
    # Filters
    # --------------------------------------------------

    if not isinstance(
        filters,
        list
    ):
        return False

    for filter_rule in filters:

        if not validate_filter_rule(
            filter_rule
        ):
            return False

    # --------------------------------------------------
    # Return fields
    # --------------------------------------------------

    if not validate_return_fields(
        return_fields
    ):
        return False

    # --------------------------------------------------
    # Booleans
    # --------------------------------------------------

    if not isinstance(
        include_count,
        bool
    ):
        return False

    if not isinstance(
        distinct,
        bool
    ):
        return False

    # Distinct without anything to return
    # does not make sense.
    if (
        distinct
        and not return_fields
    ):
        return False

    # --------------------------------------------------
    # Sort
    # --------------------------------------------------

    if not validate_sort(
        sort_config
    ):
        return False

    # --------------------------------------------------
    # Limit
    # --------------------------------------------------

    if limit is not None:

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            return False

    return True


# --------------------------------------------------
# Natural-language router
# --------------------------------------------------

def route_catalog_question(
    question
):
    """
    Decide whether the question can be answered using
    the structured Explore Tests catalog.

    If yes:
        translate the question into the controlled
        structured query format.

    If no:
        return use_catalog=False and allow prose RAG
        to handle the question.
    """

    domain_text = "\n".join(
        f"- {domain}"
        for domain in DOMAINS
    )

    subdomain_text = "\n".join(
        f"- {subdomain}"
        for subdomain in SUBDOMAINS
    )

    test_name_text = "\n".join(
        f"- {test_name}"
        for test_name in TEST_NAMES
    )

    prompt = f"""
You are the structured-data router for the PennCNB
Knowledge Assistant.

You do NOT answer the user's question.

Your only task is to decide whether the user's question
can be answered directly from the structured PennCNB
Explore Tests catalog.

If it can, translate the question into the controlled
query schema described below.

If it cannot, route it to prose RAG.


============================================================
CATALOG CONTENT
============================================================

The catalog contains these semantic fields:

- test_name
- domain
- subdomain
- duration_minutes


VALID DOMAINS:

{domain_text}


VALID SUBDOMAINS:

{subdomain_text}


VALID TEST NAMES:

{test_name_text}


============================================================
SUPPORTED FILTER OPERATORS
============================================================

equals
not_equals
greater_than
greater_than_or_equal
less_than
less_than_or_equal
contains
is_null
is_not_null


Operator meanings:

equals
    field == value

not_equals
    field != value

greater_than
    field > value

greater_than_or_equal
    field >= value

less_than
    field < value

less_than_or_equal
    field <= value

contains
    textual field contains the requested text

is_null
    the catalog does not list a value

is_not_null
    the catalog lists a value


Numeric comparison operators must only be used with:

duration_minutes


============================================================
STRUCTURED QUERY FORMAT
============================================================

When the catalog can answer the question, return:

{{
    "use_catalog": true,
    "query": {{
        "filters": [],
        "return_fields": [],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Each filter must look like:

{{
    "field": "...",
    "operator": "...",
    "value": ...
}}


Sort format:

{{
    "field": "...",
    "direction": "asc"
}}

or:

{{
    "field": "...",
    "direction": "desc"
}}


When the catalog cannot answer the question:

{{
    "use_catalog": false,
    "query": null
}}


============================================================
ROUTING RULES
============================================================

1. Use the catalog only for facts directly represented by:

   - test name
   - domain
   - subdomain
   - duration

2. Use the catalog for questions involving:

   - counting tests
   - listing tests
   - domains
   - subdomains
   - durations
   - comparisons of durations
   - filtering
   - missing duration values
   - sorting
   - longest or shortest tests
   - top N results
   - unique/distinct values
   - combinations of these operations

3. Do NOT use the catalog for questions requiring
   descriptive prose.

Examples that MUST go to prose RAG:

- How do I skip a CNB test?
- What happens if the browser closes?
- How should the CNB be administered?
- What does the Penn N-Back Test measure?
- How does the N-Back Test work?
- What stimuli are used?
- How is the test scored?
- What instructions does the participant receive?

4. The catalog's subdomain field may be used when the user
   explicitly asks about domain/subdomain/category membership.

However, do NOT treat subdomain metadata as a detailed
description of what a test measures.

5. When the user asks for test names, include:

"test_name"

in return_fields.

6. When the user asks for durations, include:

"duration_minutes"

in return_fields.

7. If the user asks for both test names and durations,
include both fields:

[
    "test_name",
    "duration_minutes"
]

8. If the user asks "how many", set:

"include_count": true

9. A question may request BOTH a count and records.

Example:

"How many tests are longer than 5 minutes? Name them."

must use:

include_count = true

AND return_fields containing the requested record fields.

10. If the user asks for unique values such as:

"What are the unique domains?"

or:

"How many domains are there?"

set:

"distinct": true

and return the relevant field.

11. For longest / shortest questions, exclude missing
durations using:

{{
    "field": "duration_minutes",
    "operator": "is_not_null",
    "value": null
}}

Then sort appropriately.

12. "Longest" means duration descending.

13. "Shortest" means duration ascending.

14. "Top 3 longest" means:

sort duration_minutes descending
limit = 3

15. "More than 5" means:

greater_than 5

16. "At least 5" means:

greater_than_or_equal 5

17. "5 or more" means:

greater_than_or_equal 5

18. "Less than 5" means:

less_than 5

19. "At most 5" means:

less_than_or_equal 5

20. "5 or less" means:

less_than_or_equal 5

21. "Exactly 5" means:

equals 5

22. For a range such as:

"between 3 and 6 minutes"

use TWO filters:

duration_minutes >= 3

AND

duration_minutes <= 6

23. Multiple filters currently use AND logic.

Do NOT attempt OR logic.

If a question requires OR logic, route it to prose RAG
for now.

24. When filtering by a specific test, use:

field = "test_name"

Do not place the test name into another field.

25. If the user asks which tests have no listed duration,
use:

operator = "is_null"

26. If the user asks which tests have a listed duration,
use:

operator = "is_not_null"

27. A valid query may have zero results.

Do NOT route a question away from the catalog merely
because it may produce zero matches.

28. Never invent:

- a test name
- a domain
- a subdomain
- a duration
- an operator
- a field

29. Return ONLY valid JSON.

Do not include:

- Markdown
- explanation
- comments
- prose outside the JSON


============================================================
EXAMPLES
============================================================


Question:
How many tests does CNB have?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [],
        "return_fields": [],
        "include_count": true,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
What are the test domains?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [],
        "return_fields": [
            "domain"
        ],
        "include_count": false,
        "distinct": true,
        "sort": null,
        "limit": null
    }}
}}


Question:
How many unique domains are there?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [],
        "return_fields": [
            "domain"
        ],
        "include_count": true,
        "distinct": true,
        "sort": null,
        "limit": null
    }}
}}


Question:
Which tests are in the Executive Function domain?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "domain",
                "operator": "equals",
                "value": "Executive Function"
            }}
        ],
        "return_fields": [
            "test_name"
        ],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
How many Social Cognition tests are there?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "domain",
                "operator": "equals",
                "value": "Social Cognition"
            }}
        ],
        "return_fields": [],
        "include_count": true,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
Which tests are associated with Working Memory?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "subdomain",
                "operator": "equals",
                "value": "Working Memory"
            }}
        ],
        "return_fields": [
            "test_name"
        ],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
How long is the Penn N-Back Test?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "test_name",
                "operator": "equals",
                "value": "Penn N-Back Test"
            }}
        ],
        "return_fields": [
            "test_name",
            "duration_minutes"
        ],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
What domain is the Penn N-Back Test in?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "test_name",
                "operator": "equals",
                "value": "Penn N-Back Test"
            }}
        ],
        "return_fields": [
            "test_name",
            "domain"
        ],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
How many tests are more than 5 minutes?
Name all those tests.

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "duration_minutes",
                "operator": "greater_than",
                "value": 5
            }}
        ],
        "return_fields": [
            "test_name",
            "duration_minutes"
        ],
        "include_count": true,
        "distinct": false,
        "sort": {{
            "field": "duration_minutes",
            "direction": "desc"
        }},
        "limit": null
    }}
}}


Question:
Which tests take less than 3 minutes?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "duration_minutes",
                "operator": "less_than",
                "value": 3
            }}
        ],
        "return_fields": [
            "test_name",
            "duration_minutes"
        ],
        "include_count": false,
        "distinct": false,
        "sort": {{
            "field": "duration_minutes",
            "direction": "asc"
        }},
        "limit": null
    }}
}}


Question:
Which Executive Function tests take at least 5 minutes?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "domain",
                "operator": "equals",
                "value": "Executive Function"
            }},
            {{
                "field": "duration_minutes",
                "operator": "greater_than_or_equal",
                "value": 5
            }}
        ],
        "return_fields": [
            "test_name",
            "duration_minutes"
        ],
        "include_count": false,
        "distinct": false,
        "sort": {{
            "field": "duration_minutes",
            "direction": "desc"
        }},
        "limit": null
    }}
}}


Question:
Which tests have no duration listed?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "duration_minutes",
                "operator": "is_null",
                "value": null
            }}
        ],
        "return_fields": [
            "test_name"
        ],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
What are the three longest tests?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "duration_minutes",
                "operator": "is_not_null",
                "value": null
            }}
        ],
        "return_fields": [
            "test_name",
            "duration_minutes"
        ],
        "include_count": false,
        "distinct": false,
        "sort": {{
            "field": "duration_minutes",
            "direction": "desc"
        }},
        "limit": 3
    }}
}}


Question:
Which tests take between 3 and 6 minutes?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "duration_minutes",
                "operator": "greater_than_or_equal",
                "value": 3
            }},
            {{
                "field": "duration_minutes",
                "operator": "less_than_or_equal",
                "value": 6
            }}
        ],
        "return_fields": [
            "test_name",
            "duration_minutes"
        ],
        "include_count": false,
        "distinct": false,
        "sort": {{
            "field": "duration_minutes",
            "direction": "asc"
        }},
        "limit": null
    }}
}}


Question:
Which tests take more than 100 minutes?

Output:
{{
    "use_catalog": true,
    "query": {{
        "filters": [
            {{
                "field": "duration_minutes",
                "operator": "greater_than",
                "value": 100
            }}
        ],
        "return_fields": [
            "test_name",
            "duration_minutes"
        ],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null
    }}
}}


Question:
How do I skip a CNB test?

Output:
{{
    "use_catalog": false,
    "query": null
}}


Question:
What does the Penn N-Back Test measure?

Output:
{{
    "use_catalog": false,
    "query": null
}}


Question:
How does the Penn N-Back Test work?

Output:
{{
    "use_catalog": false,
    "query": null
}}


============================================================
USER QUESTION
============================================================

{question}
"""

    response = client.responses.create(
        model=ROUTER_MODEL,
        input=prompt
    )

    route = parse_router_response(
        response.output_text
    )

    # --------------------------------------------------
    # Validate route decision
    # --------------------------------------------------

    if route.get(
        "use_catalog"
    ) is not True:

        return rag_fallback()

    query = route.get(
        "query"
    )

    if not validate_catalog_query(
        query
    ):

        return rag_fallback()

    # --------------------------------------------------
    # Final safety check
    #
    # Execute once here so malformed-but-technically-valid
    # queries cannot reach later layers.
    # --------------------------------------------------

    try:

        execute_catalog_query(
            query
        )

    except (
        ValueError,
        TypeError,
        KeyError,
    ):

        return rag_fallback()

    return {
        "use_catalog": True,
        "query": query,
    }


# --------------------------------------------------
# Router tests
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
            "How many tests are more than "
            "5 minutes? Name all those tests."
        ),

        (
            "Which tests take less than "
            "3 minutes?"
        ),

        (
            "Which tests take at least "
            "5 minutes?"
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

        "How do I skip a CNB test?",

        (
            "What does the Penn N-Back "
            "Test measure?"
        ),

        (
            "How does the Penn N-Back "
            "Test work?"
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

        route = route_catalog_question(
            question
        )

        print(
            json.dumps(
                route,
                indent=2
            )
        )

        # --------------------------------------------------
        # Execute query for inspection
        # --------------------------------------------------

        if route["use_catalog"]:

            result = execute_catalog_query(
                route["query"]
            )

            print(
                "\nEXECUTION RESULT"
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