import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from catalog import (
    ALLOWED_FIELDS,
    ALLOWED_OPERATIONS,
    execute_catalog_query,
    tests,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROUTER_MODEL = "gpt-6-luna"


# Fields the router is allowed to request
# as the final answer from catalog records.
ALLOWED_ANSWER_FIELDS = {
    "test_name",
    "domain",
    "subdomain",
    "duration_minutes",
}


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
# Parse router JSON
# --------------------------------------------------

def parse_router_response(text):
    """
    Parse JSON returned by the routing model.

    If parsing fails, safely fall back to prose RAG.
    """

    text = text.strip()

    # Remove Markdown code fences if present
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

    try:

        result = json.loads(text)

    except json.JSONDecodeError:

        return {
            "use_catalog": False,
            "answer_field": None,
            "query": None,
        }

    if not isinstance(result, dict):

        return {
            "use_catalog": False,
            "answer_field": None,
            "query": None,
        }

    return result


# --------------------------------------------------
# Validate catalog query
# --------------------------------------------------

def validate_catalog_query(query):
    """
    Validate the structured query produced by the LLM.

    The model interprets natural language,
    but Python controls what operations may execute.
    """

    if not isinstance(query, dict):
        return False

    operation = query.get("operation")

    if operation not in ALLOWED_OPERATIONS:
        return False

    # Validate optional field
    field = query.get("field")

    if (
        field is not None
        and field not in ALLOWED_FIELDS
    ):
        return False

    # Validate filters
    filters = query.get(
        "filters",
        {}
    )

    if not isinstance(filters, dict):
        return False

    for filter_field in filters:

        if filter_field not in ALLOWED_FIELDS:
            return False

    # Validate sort direction
    descending = query.get(
        "descending",
        False
    )

    if not isinstance(descending, bool):
        return False

    return True


# --------------------------------------------------
# Validate answer field
# --------------------------------------------------

def validate_answer_field(answer_field):
    """
    Validate the field the router wants returned
    in the final structured answer.
    """

    if answer_field is None:
        return True

    return (
        answer_field
        in ALLOWED_ANSWER_FIELDS
    )


# --------------------------------------------------
# Natural-language router
# --------------------------------------------------

def route_catalog_question(question):
    """
    Decide whether the user's question should use
    the structured Explore Tests catalog.

    If yes:
        translate the question into a structured query
        and specify which field should be returned.

    If no:
        route the question to prose RAG.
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
You are a routing component for the PennCNB Knowledge Assistant.

Your job is NOT to answer the user's question.

Your job is to determine whether the question can be answered
directly from the structured PennCNB Explore Tests catalog.

If the catalog can answer the question, translate the user's
question into a structured catalog query.

If the catalog cannot answer the question, route it to the
normal prose RAG system.


CATALOG FIELDS:

- test_name
- domain
- subdomain
- duration_minutes
- source
- page


SUPPORTED OPERATIONS:

- count
- list
- filter
- group
- sort


VALID ANSWER FIELDS:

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


ROUTING RULES:

1. Use the structured catalog only when the answer can be
   determined directly from the catalog fields.

2. Suitable catalog questions include questions about:

   - how many tests exist
   - test names
   - domains
   - subdomains
   - test durations
   - filtering tests
   - grouping tests
   - sorting tests
   - catalog metadata for a specific test

3. Do NOT use the catalog for descriptive questions requiring
   information not represented in the catalog.

   Examples:

   - How do I skip a test?
   - What happens if the browser closes?
   - How should a CNB assessment be administered?
   - What does the Penn N-Back Test measure?
   - What does the Penn N-Back Test involve?
   - How does the Penn N-Back Test work?
   - What stimuli are used in the N-Back Test?
   - How is the N-Back Test scored?

4. Questions asking which domain or subdomain a test belongs
   to CAN use the catalog.

5. Questions asking for a test duration CAN use the catalog
   when duration_minutes is available.

6. When a question refers to a specific test, filter using
   test_name.

   Correct:

   {{
       "operation": "filter",
       "filters": {{
           "test_name": "Penn N-Back Test"
       }}
   }}

   Incorrect:

   {{
       "operation": "filter",
       "filters": {{
           "duration_minutes": "Penn N-Back Test"
       }}
   }}

7. Never invent a test name, domain, subdomain, duration,
   field, or operation.

8. If the catalog cannot directly answer the question,
   set use_catalog to false.

9. Return ONLY valid JSON.

10. Do not include Markdown, explanations, or comments.


IMPORTANT DISTINCTION:

The structured catalog contains metadata ABOUT tests:

- test name
- domain
- subdomain
- duration

The catalog does NOT contain detailed descriptions of:

- what a test measures
- how a test works
- what participants do
- what stimuli are used
- how a test is administered
- how a test is scored
- how results are interpreted

Those questions MUST use prose RAG.

Do not substitute a catalog subdomain for a descriptive answer
about what a test measures.


ANSWER FIELD RULES:

1. If the user asks how long a test takes:
   answer_field = "duration_minutes"

2. If the user asks which domain a test belongs to:
   answer_field = "domain"

3. If the user asks which subdomain or cognitive category
   a test belongs to:
   answer_field = "subdomain"

4. If the user asks which tests match some condition:
   answer_field = "test_name"

5. If the user asks for a count:
   answer_field = null

6. If the user asks for a list of a particular field,
   answer_field should match that field.

   Example:
   listing domains -> answer_field = "domain"


OUTPUT FORMAT WHEN USING THE CATALOG:

{{
    "use_catalog": true,
    "answer_field": "...",
    "query": {{
        "operation": "...",
        "field": null,
        "value": null,
        "filters": {{}},
        "descending": false
    }}
}}


OUTPUT FORMAT WHEN NOT USING THE CATALOG:

{{
    "use_catalog": false,
    "answer_field": null,
    "query": null
}}


EXAMPLES:


Question:
How many tests does CNB have?

Output:
{{
    "use_catalog": true,
    "answer_field": null,
    "query": {{
        "operation": "count",
        "field": null,
        "value": null,
        "filters": {{}},
        "descending": false
    }}
}}


Question:
What are the categories of the tests?

Output:
{{
    "use_catalog": true,
    "answer_field": "domain",
    "query": {{
        "operation": "list",
        "field": "domain",
        "value": null,
        "filters": {{}},
        "descending": false
    }}
}}


Question:
What are the CNB test domains?

Output:
{{
    "use_catalog": true,
    "answer_field": "domain",
    "query": {{
        "operation": "list",
        "field": "domain",
        "value": null,
        "filters": {{}},
        "descending": false
    }}
}}


Question:
Which tests are in Executive Function?

Output:
{{
    "use_catalog": true,
    "answer_field": "test_name",
    "query": {{
        "operation": "filter",
        "field": null,
        "value": null,
        "filters": {{
            "domain": "Executive Function"
        }},
        "descending": false
    }}
}}


Question:
Which Executive Function tests take 5 minutes?

Output:
{{
    "use_catalog": true,
    "answer_field": "test_name",
    "query": {{
        "operation": "filter",
        "field": null,
        "value": null,
        "filters": {{
            "domain": "Executive Function",
            "duration_minutes": 5
        }},
        "descending": false
    }}
}}


Question:
How many Social Cognition tests are there?

Output:
{{
    "use_catalog": true,
    "answer_field": null,
    "query": {{
        "operation": "count",
        "field": null,
        "value": null,
        "filters": {{
            "domain": "Social Cognition"
        }},
        "descending": false
    }}
}}


Question:
Which tests are associated with Working Memory?

Output:
{{
    "use_catalog": true,
    "answer_field": "test_name",
    "query": {{
        "operation": "filter",
        "field": null,
        "value": null,
        "filters": {{
            "subdomain": "Working Memory"
        }},
        "descending": false
    }}
}}


Question:
How long is the Penn N-Back Test?

Output:
{{
    "use_catalog": true,
    "answer_field": "duration_minutes",
    "query": {{
        "operation": "filter",
        "field": null,
        "value": null,
        "filters": {{
            "test_name": "Penn N-Back Test"
        }},
        "descending": false
    }}
}}


Question:
What domain is the Penn N-Back Test in?

Output:
{{
    "use_catalog": true,
    "answer_field": "domain",
    "query": {{
        "operation": "filter",
        "field": null,
        "value": null,
        "filters": {{
            "test_name": "Penn N-Back Test"
        }},
        "descending": false
    }}
}}


Question:
What subdomain is the Penn N-Back Test in?

Output:
{{
    "use_catalog": true,
    "answer_field": "subdomain",
    "query": {{
        "operation": "filter",
        "field": null,
        "value": null,
        "filters": {{
            "test_name": "Penn N-Back Test"
        }},
        "descending": false
    }}
}}


Question:
How do I skip a CNB test?

Output:
{{
    "use_catalog": false,
    "answer_field": null,
    "query": null
}}


Question:
What does the Penn N-Back Test measure?

Output:
{{
    "use_catalog": false,
    "answer_field": null,
    "query": null
}}


Question:
How does the Penn N-Back Test work?

Output:
{{
    "use_catalog": false,
    "answer_field": null,
    "query": null
}}


Question:
What kind of environment should someone use when
taking the CNB remotely?

Output:
{{
    "use_catalog": false,
    "answer_field": null,
    "query": null
}}


USER QUESTION:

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
    # Validate route
    # --------------------------------------------------

    if route.get("use_catalog") is not True:

        return {
            "use_catalog": False,
            "answer_field": None,
            "query": None,
        }

    answer_field = route.get(
        "answer_field"
    )

    if not validate_answer_field(
        answer_field
    ):

        return {
            "use_catalog": False,
            "answer_field": None,
            "query": None,
        }

    query = route.get(
        "query"
    )

    if not validate_catalog_query(
        query
    ):

        return {
            "use_catalog": False,
            "answer_field": None,
            "query": None,
        }

    return {
        "use_catalog": True,
        "answer_field": answer_field,
        "query": query,
    }


# --------------------------------------------------
# Test router independently
# --------------------------------------------------

if __name__ == "__main__":

    TEST_QUESTIONS = [

        "How many tests does CNB have?",

        "What are the categories of the tests?",

        "Which tests are in the Executive Function domain?",

        "Which Executive Function tests take 5 minutes?",

        "How many Social Cognition tests are there?",

        "Which tests are associated with Working Memory?",

        "How long is the Penn N-Back Test?",

        "What domain is the Penn N-Back Test in?",

        "What subdomain is the Penn N-Back Test in?",

        "How do I skip a CNB test?",

        "What does the Penn N-Back Test measure?",

        "How does the Penn N-Back Test work?",

        (
            "What kind of environment should someone use "
            "when taking the CNB remotely?"
        ),
    ]


    for question in TEST_QUESTIONS:

        print("\n" + "=" * 80)
        print(
            f"QUESTION: {question}"
        )
        print("=" * 80)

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
        # Execute catalog query when appropriate
        # --------------------------------------------------

        if route["use_catalog"]:

            result = execute_catalog_query(
                route["query"]
            )

            print(
                "\nANSWER FIELD:"
            )

            print(
                route["answer_field"]
            )

            print(
                "\nEXECUTION RESULT:"
            )

            # ----------------------------------------------
            # COUNT
            # ----------------------------------------------

            if result["operation"] == "count":

                print(
                    f"Count: "
                    f"{result['count']}"
                )

            # ----------------------------------------------
            # LIST
            # ----------------------------------------------

            elif result["operation"] == "list":

                for value in result["values"]:

                    print(
                        f"- {value}"
                    )

            # ----------------------------------------------
            # GROUP
            # ----------------------------------------------

            elif result["operation"] == "group":

                for (
                    group_name,
                    records
                ) in result["groups"].items():

                    print(
                        f"\n{group_name}: "
                        f"{len(records)}"
                    )

                    for record in records:

                        print(
                            f"  - "
                            f"{record['test_name']}"
                        )

            # ----------------------------------------------
            # FILTER / SORT
            # ----------------------------------------------

            else:

                if not result["records"]:

                    print(
                        "No matching catalog records."
                    )

                for record in result["records"]:

                    print(
                        f"- "
                        f"{record['test_name']} | "
                        f"{record['domain']} | "
                        f"{record['subdomain']} | "
                        f"{record['duration_minutes']}"
                    )