import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from catalog import (
    ALLOWED_OPERATORS,
    QUERYABLE_FIELDS,
    canonicalize_test_name,
    execute_catalog_query,
    tests,
    validate_query,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROUTER_MODEL = "gpt-6-luna"


# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

api_key = os.getenv(
    "OPENAI_API_KEY"
)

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
    row["domain"]
    for row in tests
})


def split_subdomains(value):
    if value is None:
        return []

    return [
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    ]


SUBDOMAINS = sorted({
    subdomain
    for row in tests
    for subdomain in split_subdomains(
        row.get("subdomain")
    )
})

TEST_NAMES = [
    row["test_name"]
    for row in tests
]


# --------------------------------------------------
# Safe fallback / parsing
# --------------------------------------------------

def rag_fallback():
    return {
        "use_catalog": False,
        "query": None,
    }


def strip_code_fences(text):
    text = text.strip()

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

    return text


def parse_router_response(text):
    cleaned = strip_code_fences(
        text
    )

    try:
        result = json.loads(
            cleaned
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
# Validation
# --------------------------------------------------

def validate_catalog_query(query):
    """
    Python remains the final authority over what the model may
    execute. catalog.validate_query validates fields, operators,
    sorting, comparison, and value types.
    """

    if not isinstance(
        query,
        dict
    ):
        return False

    try:
        validate_query(
            query
        )
    except (
        TypeError,
        ValueError,
    ):
        return False

    return True


# --------------------------------------------------
# Natural-language router
# --------------------------------------------------

def route_catalog_question(
    question,
    scope_test_names=None,
):
    """
    Decide whether a question can be answered from the structured
    Explore Tests catalog and translate it into the catalog query
    schema.

    scope_test_names is conversational entity context only. It is
    not factual evidence. When present, it means Python will later
    restrict the authoritative catalog to exactly those tests.
    """

    scope_test_names = list(
        scope_test_names or []
    )

    domain_text = "\n".join(
        f"- {value}"
        for value in DOMAINS
    )

    subdomain_text = "\n".join(
        f"- {value}"
        for value in SUBDOMAINS
    )

    test_name_text = "\n".join(
        f"- {value}"
        for value in TEST_NAMES
    )

    if scope_test_names:
        scope_text = "\n".join(
            f"- {value}"
            for value in scope_test_names
        )
    else:
        scope_text = "(none)"

    prompt = f"""
You are the structured-data router for the PennCNB Knowledge
Assistant.

Your job is NOT to answer the user's question.

Your job is to decide whether the question can be answered from
ONLY the structured PennCNB Explore Tests catalog and, if so,
translate it into the exact query schema below.

The catalog contains these factual fields:

- test_name
- domain
- subdomain
- duration_minutes

Metadata fields source and page are handled by Python for
provenance and are not user-query fields.


CURRENT CONVERSATIONAL TEST SCOPE:

{scope_text}

If this scope is not "(none)", these are the exact tests that the
current follow-up refers to. The scope is supplied by conversation
resolution and will be enforced by Python after routing.

Do NOT add scope_test_names to your JSON output.

A scoped question may use words such as:
- they
- them
- those tests
- the tests
- those two
- which one

You may route such a question to the catalog even when the test
names are not repeated in the current wording.


VALID DOMAINS:

{domain_text}


VALID SUBDOMAINS:

{subdomain_text}


VALID TEST NAMES:

{test_name_text}


QUERY SCHEMA:

{{
  "filters": [
    {{
      "field": "test_name | domain | subdomain | duration_minutes",
      "operator": "equals | not_equals | greater_than | greater_than_or_equal | less_than | less_than_or_equal | contains | is_null | is_not_null",
      "value": "string, number, or null"
    }}
  ],
  "return_fields": [
    "test_name | domain | subdomain | duration_minutes"
  ],
  "include_count": false,
  "distinct": false,
  "sort": null,
  "limit": null,
  "comparison": null
}}

sort, when used, must be:

{{
  "field": "test_name | domain | subdomain | duration_minutes",
  "direction": "asc | desc"
}}

comparison, when used, must currently be:

{{
  "field": "test_name | domain | subdomain | duration_minutes",
  "operator": "all_equal"
}}


ROUTING RULES:

1. Use the catalog only if the requested answer can be determined
   completely from test name, domain, subdomain, duration, and a
   supported comparison over those fields.

2. Catalog questions include:
   - counts
   - test lists
   - domain/subdomain membership
   - durations
   - missing durations
   - exact numeric matches
   - numeric ranges
   - sorting / longest / shortest
   - distinct domains or subdomains
   - metadata for multiple tests
   - comparison of whether scoped tests have the same structured
     value

3. Questions asking HOW a task works, WHAT it measures in prose,
   WHAT participants do, stimuli, scoring, administration,
   interpretation, support procedures, training, data workflows,
   or browser behavior MUST use prose RAG.

4. Do not substitute subdomain metadata for a prose explanation of
   what a test measures.

5. Filters are AND-connected. The catalog query language does not
   support OR. If the question requires a true OR expression that
   cannot be represented by scope, route to RAG.

6. If CURRENT CONVERSATIONAL TEST SCOPE is present, that scope is
   already the entity restriction. Do not create test_name filters
   just to repeat the scoped names.

7. A scoped question such as "How long are they?" or "How long
   does each of these tests take?" SHOULD use the catalog with:
   - no filters
   - return_fields = ["test_name", "duration_minutes"]

8. A scoped question such as "What domains are they in?" SHOULD
   use the catalog with:
   - no filters
   - return_fields = ["test_name", "domain"]

9. A scoped question such as "Do those two take the same amount
   of time?" SHOULD use:
   - return_fields = ["test_name", "duration_minutes"]
   - comparison = {{"field": "duration_minutes", "operator": "all_equal"}}

10. A scoped question such as "Are those tests in the same
    domain?" SHOULD use:
    - return_fields = ["test_name", "domain"]
    - comparison = {{"field": "domain", "operator": "all_equal"}}

11. For "how many", set include_count=true.

12. For a request to list matching tests, include test_name in
    return_fields.

13. For a count-only question, return_fields may be empty.

14. For distinct values, set distinct=true and return only the
    relevant field unless test names are explicitly requested.

15. For longest/shortest questions:
    - add an is_not_null duration filter
    - sort duration_minutes desc for longest, asc for shortest
    - set limit to the requested N
    Python will preserve ties at the cutoff.

16. For a numeric range, use two duration filters.

17. Never invent a test name, domain, subdomain, duration, field,
    operator, comparison, or value.

18. If the catalog cannot answer the question completely, set
    use_catalog=false.

19. Return ONLY valid JSON. No Markdown and no explanation.


EXAMPLES:

Question:
How many tests are more than 5 minutes? Name all those tests.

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
    "return_fields": ["test_name", "duration_minutes"],
    "include_count": true,
    "distinct": false,
    "sort": {{
      "field": "duration_minutes",
      "direction": "desc"
    }},
    "limit": null,
    "comparison": null
  }}
}}

Question:
What does the Penn N-Back Test measure?

Output:
{{
  "use_catalog": false,
  "query": null
}}

Question, with a conversational scope already supplied:
How long does each of the tests take?

Output:
{{
  "use_catalog": true,
  "query": {{
    "filters": [],
    "return_fields": ["test_name", "duration_minutes"],
    "include_count": false,
    "distinct": false,
    "sort": null,
    "limit": null,
    "comparison": null
  }}
}}

Question, with a conversational scope already supplied:
Do the tests take the same amount of time?

Output:
{{
  "use_catalog": true,
  "query": {{
    "filters": [],
    "return_fields": ["test_name", "duration_minutes"],
    "include_count": false,
    "distinct": false,
    "sort": null,
    "limit": null,
    "comparison": {{
      "field": "duration_minutes",
      "operator": "all_equal"
    }}
  }}
}}


USER QUESTION:

{question}
"""

    response = client.responses.create(
        model=ROUTER_MODEL,
        input=prompt,
    )

    route = parse_router_response(
        response.output_text
    )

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

    # Final execution safety check. This does not mutate the
    # result; it merely proves Python can execute the proposed
    # query. Scope is attached here only for validation.
    execution_query = dict(
        query
    )

    if scope_test_names:
        execution_query[
            "scope_test_names"
        ] = list(
            scope_test_names
        )

    try:
        execute_catalog_query(
            execution_query
        )
    except (
        TypeError,
        ValueError,
    ):
        return rag_fallback()

    return {
        "use_catalog": True,
        "query": query,
    }


# --------------------------------------------------
# Hybrid structured + prose routing
# --------------------------------------------------

HYBRID_TARGET_MODES = {
    "catalog_results",
    "named_tests",
    "global",
}


def hybrid_fallback():
    return {
        "use_hybrid": False,
        "query": None,
        "rag_request": None,
    }


def validate_hybrid_rag_request(rag_request):
    """Validate the prose-enrichment plan produced by the router."""

    if not isinstance(rag_request, dict):
        return False

    target_mode = rag_request.get("target_mode")
    question_template = rag_request.get("question_template")
    test_names = rag_request.get("test_names", [])

    if target_mode not in HYBRID_TARGET_MODES:
        return False

    if not isinstance(question_template, str):
        return False

    question_template = question_template.strip()

    if not question_template:
        return False

    if not isinstance(test_names, list):
        return False

    if target_mode in {"catalog_results", "named_tests"}:
        if "{test_name}" not in question_template:
            return False

    if target_mode == "catalog_results" and test_names:
        return False

    if target_mode == "named_tests":
        if not test_names:
            return False

        canonical_names = []

        for value in test_names:
            canonical = canonicalize_test_name(value)

            if canonical is None:
                return False

            if canonical not in canonical_names:
                canonical_names.append(canonical)

        rag_request["test_names"] = canonical_names

    if target_mode == "global":
        if "{test_name}" in question_template:
            return False

        if test_names:
            return False

    return True


def route_hybrid_question(
    question,
    scope_test_names=None,
):
    """
    Detect questions that require BOTH authoritative catalog logic
    and prose retrieval.

    This function is intentionally separate from route_catalog_question
    so the existing structured-only behavior remains backward-compatible.
    """

    scope_test_names = list(scope_test_names or [])

    domain_text = "\n".join(
        f"- {value}"
        for value in DOMAINS
    )

    subdomain_text = "\n".join(
        f"- {value}"
        for value in SUBDOMAINS
    )

    test_name_text = "\n".join(
        f"- {value}"
        for value in TEST_NAMES
    )

    if scope_test_names:
        scope_text = "\n".join(
            f"- {value}"
            for value in scope_test_names
        )
    else:
        scope_text = "(none)"

    prompt = f"""
You are the hybrid routing component for the PennCNB Knowledge
Assistant.

Your job is NOT to answer the user's question.

Decide whether the question requires BOTH:

1. a structured query against the PennCNB Explore Tests catalog, AND
2. prose retrieval from approved PennCNB documents.

Use hybrid routing only when BOTH parts are genuinely necessary in
the same user question.

The structured catalog contains these factual fields:

- test_name
- domain
- subdomain
- duration_minutes

CURRENT CONVERSATIONAL TEST SCOPE:

{scope_text}

VALID DOMAINS:

{domain_text}

VALID SUBDOMAINS:

{subdomain_text}

VALID TEST NAMES:

{test_name_text}

CATALOG QUERY SCHEMA:

{{
  "filters": [
    {{
      "field": "test_name | domain | subdomain | duration_minutes",
      "operator": "equals | not_equals | greater_than | greater_than_or_equal | less_than | less_than_or_equal | contains | is_null | is_not_null",
      "value": "string, number, or null"
    }}
  ],
  "return_fields": [
    "test_name | domain | subdomain | duration_minutes"
  ],
  "include_count": false,
  "distinct": false,
  "sort": null,
  "limit": null,
  "comparison": null
}}

RAG REQUEST SCHEMA:

{{
  "target_mode": "catalog_results | named_tests | global",
  "test_names": [],
  "question_template": "..."
}}

RAG TARGET RULES:

- catalog_results:
  Use when the prose request applies to EACH test selected by the
  structured query. question_template MUST contain {{test_name}}.
  test_names must be empty.

- named_tests:
  Use when the prose request applies only to one or more explicitly
  named tests. question_template MUST contain {{test_name}} and
  test_names must contain only valid catalog test names.

- global:
  Use when the prose request is not tied to a specific test, such as
  a general administration procedure. question_template must be the
  standalone prose question and test_names must be empty.

ROUTING RULES:

1. Return use_hybrid=true only when one part of the user's question
   requires catalog computation and another part requires prose RAG.

2. The catalog must determine authoritative set membership for
   filters, duration thresholds, domain/subdomain membership, missing
   values, counts, sorting, or other supported structured operations.

3. Prose RAG is for descriptions such as what a test measures, what
   participants do, how a task works, stimuli, scoring, procedures,
   administration, support, training, or workflow details.

4. When prose applies to every test returned by the structured query,
   use target_mode=catalog_results.

5. When prose applies only to an explicitly named test, use
   target_mode=named_tests.

6. When prose is a general non-test-specific request, use
   target_mode=global.

7. The structured query should include test_name in return_fields
   whenever the hybrid answer needs a selected test set.

8. If duration or another structured field is relevant to the answer,
   include that field in return_fields.

9. Filters are AND-connected. Do not invent unsupported OR logic.

10. Never let prose retrieval decide which tests satisfy a structured
    filter. The catalog query is authoritative for the selected set.

11. If the question is fully answerable from the catalog alone, return
    use_hybrid=false.

12. If the question is fully prose/RAG, return use_hybrid=false.

13. Return ONLY valid JSON.

EXAMPLE 1

Question:
Which working-memory tests take more than 5 minutes, and what does
each one measure?

Output:
{{
  "use_hybrid": true,
  "query": {{
    "filters": [
      {{
        "field": "subdomain",
        "operator": "equals",
        "value": "Working Memory"
      }},
      {{
        "field": "duration_minutes",
        "operator": "greater_than",
        "value": 5
      }}
    ],
    "return_fields": ["test_name", "duration_minutes", "subdomain"],
    "include_count": false,
    "distinct": false,
    "sort": null,
    "limit": null,
    "comparison": null
  }},
  "rag_request": {{
    "target_mode": "catalog_results",
    "test_names": [],
    "question_template": "What does the {{test_name}} measure?"
  }}
}}

EXAMPLE 2

Question:
Which Executive Function tests are 5 minutes or longer, and what
does the Penn N-Back Test measure?

Output:
{{
  "use_hybrid": true,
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
    "return_fields": ["test_name", "duration_minutes"],
    "include_count": false,
    "distinct": false,
    "sort": null,
    "limit": null,
    "comparison": null
  }},
  "rag_request": {{
    "target_mode": "named_tests",
    "test_names": ["Penn N-Back Test"],
    "question_template": "What does the {{test_name}} measure?"
  }}
}}

EXAMPLE 3

Question:
Which tests have no duration listed, and how long does the Stroop
Test take?

Output:
{{
  "use_hybrid": true,
  "query": {{
    "filters": [
      {{
        "field": "duration_minutes",
        "operator": "is_null",
        "value": null
      }}
    ],
    "return_fields": ["test_name", "duration_minutes"],
    "include_count": false,
    "distinct": false,
    "sort": null,
    "limit": null,
    "comparison": null
  }},
  "rag_request": {{
    "target_mode": "named_tests",
    "test_names": ["Stroop Test"],
    "question_template": "How long does the {{test_name}} take?"
  }}
}}

EXAMPLE 4

Question:
Which tests take more than 5 minutes, and how do I skip a test?

Output:
{{
  "use_hybrid": true,
  "query": {{
    "filters": [
      {{
        "field": "duration_minutes",
        "operator": "greater_than",
        "value": 5
      }}
    ],
    "return_fields": ["test_name", "duration_minutes"],
    "include_count": false,
    "distinct": false,
    "sort": null,
    "limit": null,
    "comparison": null
  }},
  "rag_request": {{
    "target_mode": "global",
    "test_names": [],
    "question_template": "How do I skip a test?"
  }}
}}

USER QUESTION:

{question}
"""

    response = client.responses.create(
        model=ROUTER_MODEL,
        input=prompt,
    )

    route = parse_router_response(
        response.output_text
    )

    if route.get("use_hybrid") is not True:
        return hybrid_fallback()

    query = route.get("query")
    rag_request = route.get("rag_request")

    if not validate_catalog_query(query):
        return hybrid_fallback()

    if not validate_hybrid_rag_request(rag_request):
        return hybrid_fallback()

    execution_query = dict(query)

    if scope_test_names:
        execution_query["scope_test_names"] = list(scope_test_names)

    try:
        execute_catalog_query(execution_query)
    except (TypeError, ValueError):
        return hybrid_fallback()

    return {
        "use_hybrid": True,
        "query": query,
        "rag_request": rag_request,
    }


if __name__ == "__main__":
    questions = [
        "How many tests does CNB have?",
        "Which tests are more than 5 minutes?",
        "How long is the Penn N-Back Test?",
        "What does the Penn N-Back Test measure?",
    ]

    for question in questions:
        print("\n" + "=" * 80)
        print(question)
        print("=" * 80)

        print(
            json.dumps(
                route_catalog_question(
                    question
                ),
                indent=2,
            )
        )
