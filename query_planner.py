import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from catalog import (
    canonicalize_test_name,
    execute_catalog_query,
    tests,
    validate_query,
)


PLANNER_MODEL = "gpt-6-luna"


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY was not found in .env"
    )

client = OpenAI(api_key=api_key)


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


STEP_ID_PATTERN = re.compile(
    r"^[A-Za-z][A-Za-z0-9_]{0,31}$"
)

RAG_TARGET_MODES = {
    "structured_results",
    "named_tests",
    "global",
}


def planner_fallback():
    return {
        "use_plan": False,
        "primary_result_step_id": None,
        "steps": [],
    }


def strip_code_fences(text):
    text = (text or "").strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines:
            lines = lines[1:]

        if (
            lines
            and lines[-1].strip() == "```"
        ):
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    return text


def parse_json_response(text):
    cleaned = strip_code_fences(text)

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        return planner_fallback()

    if not isinstance(result, dict):
        return planner_fallback()

    return result


def validate_structured_step(step):
    query = step.get("query")

    if not isinstance(query, dict):
        return False

    try:
        validate_query(query)
    except (TypeError, ValueError):
        return False

    return True


def validate_rag_request(
    rag_request,
    prior_structured_ids,
):
    if not isinstance(rag_request, dict):
        return False

    target_mode = rag_request.get(
        "target_mode"
    )
    source_step_id = rag_request.get(
        "source_step_id"
    )
    test_names = rag_request.get(
        "test_names",
        [],
    )
    question_template = rag_request.get(
        "question_template"
    )

    if target_mode not in RAG_TARGET_MODES:
        return False

    if not isinstance(question_template, str):
        return False

    question_template = question_template.strip()

    if not question_template:
        return False

    if not isinstance(test_names, list):
        return False

    if target_mode == "structured_results":
        if source_step_id not in prior_structured_ids:
            return False

        if test_names:
            return False

        if "{test_name}" not in question_template:
            return False

    elif target_mode == "named_tests":
        if source_step_id is not None:
            return False

        if not test_names:
            return False

        if "{test_name}" not in question_template:
            return False

        canonical_names = []

        for value in test_names:
            canonical = canonicalize_test_name(value)

            if canonical is None:
                return False

            if canonical not in canonical_names:
                canonical_names.append(canonical)

        rag_request["test_names"] = canonical_names

    elif target_mode == "global":
        if source_step_id is not None:
            return False

        if test_names:
            return False

        if "{test_name}" in question_template:
            return False

    return True


def validate_plan(
    plan,
    scope_test_names=None,
):
    if not isinstance(plan, dict):
        return False

    if plan.get("use_plan") is not True:
        return False

    steps = plan.get("steps")

    if not isinstance(steps, list):
        return False

    # A plan is reserved for genuinely decomposed questions. A single
    # operation should remain on the existing simple route.
    if len(steps) < 2:
        return False

    seen_ids = set()
    prior_structured_ids = set()

    for step in steps:
        if not isinstance(step, dict):
            return False

        step_id = step.get("id")
        step_type = step.get("type")
        purpose = step.get("purpose")

        if (
            not isinstance(step_id, str)
            or not STEP_ID_PATTERN.fullmatch(step_id)
            or step_id in seen_ids
        ):
            return False

        if not isinstance(purpose, str) or not purpose.strip():
            return False

        seen_ids.add(step_id)

        if step_type == "structured":
            if not validate_structured_step(step):
                return False

            use_conversation_scope = step.get(
                "use_conversation_scope"
            )

            if not isinstance(
                use_conversation_scope,
                bool,
            ):
                return False

            execution_query = dict(step["query"])

            if (
                use_conversation_scope
                and scope_test_names
            ):
                execution_query["scope_test_names"] = list(
                    scope_test_names
                )

            try:
                execute_catalog_query(
                    execution_query
                )
            except (TypeError, ValueError):
                return False

            prior_structured_ids.add(step_id)

        elif step_type == "rag":
            if not validate_rag_request(
                step.get("rag_request"),
                prior_structured_ids,
            ):
                return False

        else:
            return False

    primary_result_step_id = plan.get(
        "primary_result_step_id"
    )

    if primary_result_step_id is not None:
        if primary_result_step_id not in prior_structured_ids:
            return False

    return True


def route_multi_need_question(
    question,
    scope_test_names=None,
):
    """
    Detect a compound question that should be decomposed into multiple
    authoritative information needs.

    The planner does not answer the question. It returns an executable
    sequence of structured catalog and/or RAG steps. Simple one-step
    questions deliberately fall through to the existing routing system.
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
You are the query-planning component for the PennCNB Knowledge
Assistant.

Your job is NOT to answer the user's question.

Your job is to decide whether the user's question contains TWO OR MORE
INDEPENDENT INFORMATION NEEDS that require separate execution steps.

If it does, decompose the question into a small ordered plan. Each step
must use either:

1. authoritative structured catalog data, or
2. prose retrieval from approved PennCNB documents.

If the entire question can be faithfully handled by ONE existing
catalog query OR ONE ordinary prose-RAG request, return use_plan=false.

IMPORTANT: a request for multiple fields from the SAME catalog entity
or SAME filtered set is still one structured query when those fields
can be returned together. A count plus names from the same filtered set
is also one structured query.

Use a plan when separate operations are actually required, including:
- a structured selection plus prose enrichment,
- two structured operations with different entity restrictions,
- a structured operation plus an independent general procedure,
- three or more mixed needs.

The purpose is semantic decomposition, NOT splitting on punctuation or
the word "and".

STRUCTURED CATALOG FIELDS:
- test_name
- domain
- subdomain
- duration_minutes

CURRENT CONVERSATIONAL TEST SCOPE:
{scope_text}

When scope is present, it is an entity restriction supplied by
conversation resolution. Do not repeat the test names in filters just
to enforce that scope. Instead, every structured plan step MUST include
a boolean field named use_conversation_scope.

Set use_conversation_scope=true ONLY when that information need refers
to the conversational set (for example: those tests, them, which one,
of those). Set it false for an independent explicit lookup or a fresh
global catalog request in the same compound question. This allows one
compound question to use the prior set for one step while explicitly
asking about a different named test in another step.

VALID DOMAINS:
{domain_text}

VALID SUBDOMAINS:
{subdomain_text}

VALID TEST NAMES:
{test_name_text}

STRUCTURED QUERY SCHEMA:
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
  "target_mode": "structured_results | named_tests | global",
  "source_step_id": "S1 or null",
  "test_names": [],
  "question_template": "..."
}}

RAG TARGET MODES:

structured_results
- Use when prose is requested for EACH test produced by an earlier
  structured step.
- source_step_id must name that earlier structured step.
- question_template must contain {{test_name}}.
- test_names must be empty.

named_tests
- Use when prose is requested for explicitly named test(s).
- source_step_id must be null.
- question_template must contain {{test_name}}.
- test_names contains canonical PennCNB test names.

global
- Use for prose questions not tied to a particular test.
- source_step_id must be null.
- test_names must be empty.
- question_template is the standalone prose question.

PLANNING RULES:

1. Structured data is authoritative for test membership, domain,
   subdomain, duration, missing duration, counts, sorting, and
   comparisons over catalog fields.

2. Prose RAG is for what a test measures, what participants do, how a
   task works, stimuli, scoring, procedures, administration, support,
   training, browser behavior, or data workflows.

3. Never use RAG to decide which tests satisfy a structured filter.

4. If a structured value is missing, preserve that missing value. Do
   not create a prose step merely to guess or infer it.

5. A question may need MULTIPLE STRUCTURED STEPS. Example:
   "Which tests have no duration listed, and how long does the Stroop
   Test take?" requires:
   - one structured filter for all tests with duration IS NULL, and
   - a separate structured lookup of Stroop Test duration.
   These cannot be collapsed into one query without changing the
   meaning.

6. A request such as "How many tests are over 5 minutes? Name them"
   is ONE structured query because include_count and return_fields can
   answer both parts together. Return use_plan=false so the existing
   structured router handles it.

7. A request such as "What domain and duration does N-Back have?" is
   ONE structured query. Return use_plan=false.

8. A request such as "What happens after I skip a test and can I go
   back later?" can normally be answered from one directly relevant
   prose passage. Return use_plan=false.

9. If one structured step creates the main set that future follow-ups
   should refer to, put that step ID in primary_result_step_id.
   Lookup-only helper steps should generally not become the primary
   result set.

10. Scope is STEP-SPECIFIC. A structured need referring to the
    conversational set uses use_conversation_scope=true. A separate
    explicit lookup such as "how long is Stroop?" uses false unless
    the wording explicitly asks for Stroop within that prior set.

11. Plan steps must be in dependency order. A RAG step using
    structured_results can reference only an EARLIER structured step.

12. Keep the plan minimal. Do not duplicate the same information need
    in multiple steps.

13. Return ONLY valid JSON.

OUTPUT WHEN NO PLAN IS NEEDED:
{{
  "use_plan": false,
  "primary_result_step_id": null,
  "steps": []
}}

OUTPUT WHEN A PLAN IS NEEDED:
{{
  "use_plan": true,
  "primary_result_step_id": "S1",
  "steps": [
    {{
      "id": "S1",
      "type": "structured",
      "purpose": "...",
      "use_conversation_scope": false,
      "query": {{ ... exact catalog query ... }}
    }},
    {{
      "id": "R1",
      "type": "rag",
      "purpose": "...",
      "rag_request": {{ ... exact RAG request ... }}
    }}
  ]
}}

EXAMPLE A - STRUCTURED SET + PROSE

Question:
Which working-memory tests take more than 5 minutes, and what does each
one measure?

Output:
{{
  "use_plan": true,
  "primary_result_step_id": "S1",
  "steps": [
    {{
      "id": "S1",
      "type": "structured",
      "purpose": "Select Working Memory tests longer than 5 minutes",
      "use_conversation_scope": false,
      "query": {{
        "filters": [
          {{"field": "subdomain", "operator": "equals", "value": "Working Memory"}},
          {{"field": "duration_minutes", "operator": "greater_than", "value": 5}}
        ],
        "return_fields": ["test_name", "duration_minutes", "subdomain"],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null,
        "comparison": null
      }}
    }},
    {{
      "id": "R1",
      "type": "rag",
      "purpose": "Explain what each selected test measures",
      "rag_request": {{
        "target_mode": "structured_results",
        "source_step_id": "S1",
        "test_names": [],
        "question_template": "What does the {{test_name}} measure?"
      }}
    }}
  ]
}}

EXAMPLE B - TWO STRUCTURED OPERATIONS

Question:
Which tests have no duration listed, and how long does the Stroop Test
take?

Output:
{{
  "use_plan": true,
  "primary_result_step_id": "S1",
  "steps": [
    {{
      "id": "S1",
      "type": "structured",
      "purpose": "List tests with no duration listed",
      "use_conversation_scope": false,
      "query": {{
        "filters": [
          {{"field": "duration_minutes", "operator": "is_null", "value": null}}
        ],
        "return_fields": ["test_name", "duration_minutes"],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null,
        "comparison": null
      }}
    }},
    {{
      "id": "S2",
      "type": "structured",
      "purpose": "Look up the Stroop Test duration",
      "use_conversation_scope": false,
      "query": {{
        "filters": [
          {{"field": "test_name", "operator": "equals", "value": "Stroop Test"}}
        ],
        "return_fields": ["test_name", "duration_minutes"],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null,
        "comparison": null
      }}
    }}
  ]
}}

EXAMPLE C - MULTI-STRUCTURED + PROSE

Question:
Which tests have no duration listed, what does the Stroop Test measure,
and is a duration listed for Stroop?

Output:
{{
  "use_plan": true,
  "primary_result_step_id": "S1",
  "steps": [
    {{
      "id": "S1",
      "type": "structured",
      "purpose": "List tests with no duration listed",
      "use_conversation_scope": false,
      "query": {{
        "filters": [
          {{"field": "duration_minutes", "operator": "is_null", "value": null}}
        ],
        "return_fields": ["test_name", "duration_minutes"],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null,
        "comparison": null
      }}
    }},
    {{
      "id": "S2",
      "type": "structured",
      "purpose": "Check whether Stroop has a listed duration",
      "use_conversation_scope": false,
      "query": {{
        "filters": [
          {{"field": "test_name", "operator": "equals", "value": "Stroop Test"}}
        ],
        "return_fields": ["test_name", "duration_minutes"],
        "include_count": false,
        "distinct": false,
        "sort": null,
        "limit": null,
        "comparison": null
      }}
    }},
    {{
      "id": "R1",
      "type": "rag",
      "purpose": "Explain what the Stroop Test measures",
      "rag_request": {{
        "target_mode": "named_tests",
        "source_step_id": null,
        "test_names": ["Stroop Test"],
        "question_template": "What does the {{test_name}} measure?"
      }}
    }}
  ]
}}

USER QUESTION:
{question}
"""

    response = client.responses.create(
        model=PLANNER_MODEL,
        input=prompt,
    )

    plan = parse_json_response(
        response.output_text
    )

    if plan.get("use_plan") is not True:
        return planner_fallback()

    if not validate_plan(
        plan,
        scope_test_names=scope_test_names,
    ):
        return planner_fallback()

    return plan


if __name__ == "__main__":
    examples = [
        (
            "Which working-memory tests take more than 5 minutes, "
            "and what does each one measure?"
        ),
        (
            "Which tests have no duration listed, and how long does "
            "the Stroop Test take?"
        ),
        "How many tests are more than 5 minutes? Name them.",
        "What does the Penn N-Back Test measure?",
    ]

    for example in examples:
        print("\n" + "=" * 80)
        print(example)
        print("=" * 80)
        print(
            json.dumps(
                route_multi_need_question(example),
                indent=2,
            )
        )
