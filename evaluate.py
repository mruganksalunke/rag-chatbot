import json
import time
from datetime import datetime
from pathlib import Path

from catalog import (
    execute_catalog_query,
)

from catalog_router import (
    route_catalog_question,
)

from catalog_answer import (
    format_catalog_result,
    requested_value_is_missing,
)

from chatbot import (
    REFUSAL_TEXT,
    evidence_explicitly_supports_answer,
    generate_answer,
    get_page_display,
    retrieve_evidence,
)


# ==================================================
# Configuration
# ==================================================

REPORT_DIR = Path(
    "evaluation_reports"
)

REPORT_DIR.mkdir(
    exist_ok=True
)

RUN_TIMESTAMP = datetime.now()

RUN_ID = RUN_TIMESTAMP.strftime(
    "%Y%m%d_%H%M%S"
)

REPORT_FILE = (
    REPORT_DIR
    / f"evaluation_{RUN_ID}.txt"
)


# ==================================================
# Test helper
# ==================================================

def case(
    test_id,
    category,
    question,
    expected_route,
    required=None,
    forbidden=None,
    expected_sources=None,
    evidence=None,
    expected_refusal=False,
):
    return {
        "id": test_id,
        "category": category,
        "question": question,
        "expected_route": expected_route,
        "required": required or [],
        "forbidden": forbidden or [],
        "expected_sources": (
            expected_sources or []
        ),
        "evidence": evidence or [],
        "expected_refusal": (
            expected_refusal
        ),
    }


# ==================================================
# Evaluation cases
# ==================================================

TEST_CASES = [

    # --------------------------------------------------
    # STRUCTURED
    # --------------------------------------------------

    case(
        "S01",
        "Structured / Count",
        "How many tests does CNB have?",
        "structured",
        required=[
            ["28"],
            ["tests"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S02",
        "Structured / List",
        "Can you list all the tests?",
        "structured",
        required=[
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["Penn N-Back Test"],
            ["Stroop Test"],
            ["Penn List Learning Test"],
            ["Motor Praxis Test"],
            ["Penn Trailmaking Test A"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S03",
        "Structured / Distinct",
        "What are the test domains?",
        "structured",
        required=[
            ["Executive Function"],
            ["Episodic Memory"],
            ["Complex Cognition"],
            ["Social Cognition"],
            ["Reward Processing"],
            ["Sensorimotor Speed"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S04",
        "Structured / Distinct",
        "How many unique domains are there?",
        "structured",
        required=[
            ["6"],
            ["Executive Function"],
            ["Sensorimotor Speed"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S05",
        "Structured / Count",
        (
            "How many Social Cognition "
            "tests are there?"
        ),
        "structured",
        required=[
            ["3"],
            ["Social Cognition"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S06",
        "Structured / Filter",
        (
            "Which tests are in the "
            "Executive Function domain?"
        ),
        "structured",
        required=[
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["Penn N-Back Test"],
            ["Stroop Test"],
            ["Go/No-Go Test"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S07",
        "Structured / Subdomain",
        (
            "Which tests are associated "
            "with Working Memory?"
        ),
        "structured",
        required=[
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["Penn N-Back Test"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S08",
        "Structured / Comparison",
        (
            "How many tests are more than "
            "5 minutes? Name all those tests."
        ),
        "structured",
        required=[
            ["3"],
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["Penn N-Back Test"],
            ["Effort Discounting Test"],
            ["10 minutes"],
            ["6 minutes"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S09",
        "Structured / Paraphrase",
        (
            "Are there tests longer then "
            "5 minutes?"
        ),
        "structured",
        required=[
            ["3"],
            [
                "greater than 5 minutes",
                "more than 5 minutes",
                "longer than 5 minutes",
            ],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S10",
        "Structured / Comparison",
        (
            "Which tests take less than "
            "3 minutes?"
        ),
        "structured",
        required=[
            ["Digit Symbol Recall Test"],
            ["Motor Praxis Test"],
            ["Finger Tapping Test"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S11",
        "Structured / Comparison",
        (
            "Which tests take at least "
            "5 minutes?"
        ),
        "structured",
        required=[
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["Penn N-Back Test"],
            ["Effort Discounting Test"],
            [
                "Penn Continuous "
                "Performance Test"
            ],
            ["Go/No-Go Test"],
            ["Penn Matrix Analysis Test"],
            ["Penn Line Orientation Test"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S12",
        "Structured / Multiple Filters",
        (
            "Which Executive Function tests "
            "are 5 minutes or longer?"
        ),
        "structured",
        required=[
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["Penn N-Back Test"],
            [
                "Penn Continuous "
                "Performance Test"
            ],
            ["Go/No-Go Test"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S13",
        "Structured / Range",
        (
            "Which tests take between "
            "3 and 6 minutes?"
        ),
        "structured",
        required=[
            ["Visual Object Learning Test"],
            ["Penn Word Memory Test"],
            [
                "Penn Continuous "
                "Performance Test"
            ],
            ["Effort Discounting Test"],
        ],
        forbidden=[
            "Penn N-Back Test",
            (
                "Abstraction Inhibition "
                "and Memory Test"
            ),
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S14",
        "Structured / Missing Values",
        (
            "Which tests have no "
            "duration listed?"
        ),
        "structured",
        required=[
            ["Stroop Test"],
            [
                "Psychomotor Vigilance "
                "Test"
            ],
            ["Penn Reading Assessment"],
            ["Penn Trailmaking Test A"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S15",
        "Structured / Missing Values",
        (
            "How many tests do not have "
            "a duration listed?"
        ),
        "structured",
        required=[
            ["9"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S16",
        "Structured / Missing Values",
        (
            "How many tests have a "
            "duration listed?"
        ),
        "structured",
        required=[
            ["19"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S17",
        "Structured / Sort",
        "What are the three longest tests?",
        "structured",
        required=[
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["Penn N-Back Test"],
            ["Effort Discounting Test"],
            ["10 minutes"],
            ["6 minutes"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S18",
        "Structured / Sort",
        "What are the two shortest tests?",
        "structured",
        required=[
            ["Digit Symbol Recall Test"],
            ["Motor Praxis Test"],
            ["1.5 minutes"],
            ["2 minutes"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S19",
        "Structured / Zero Results",
        (
            "Which tests take more than "
            "100 minutes?"
        ),
        "structured",
        required=[
            ["no tests", "no matching"],
            ["100 minutes"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S20",
        "Structured / Lookup",
        "How long is the Penn N-Back Test?",
        "structured",
        required=[
            ["Penn N-Back Test"],
            ["10 minutes"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S21",
        "Structured / Lookup",
        (
            "What domain is the "
            "Penn N-Back Test in?"
        ),
        "structured",
        required=[
            ["Penn N-Back Test"],
            ["Executive Function"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S22",
        "Structured / Lookup",
        (
            "What subdomain is the "
            "Penn N-Back Test in?"
        ),
        "structured",
        required=[
            ["Penn N-Back Test"],
            ["Working Memory"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S23",
        "Structured / Exact Numeric",
        (
            "Which tests take exactly "
            "5 minutes?"
        ),
        "structured",
        required=[
            [
                "Penn Continuous "
                "Performance Test"
            ],
            ["Go/No-Go Test"],
            ["Penn Matrix Analysis Test"],
            ["Penn Line Orientation Test"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S24",
        "Structured / Comparison",
        (
            "Which tests take at most "
            "2.5 minutes?"
        ),
        "structured",
        required=[
            ["Digit Symbol Recall Test"],
            ["Motor Praxis Test"],
            ["Finger Tapping Test"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "S25",
        "Structured / Multiple Fields",
        (
            "Give me all the tests based "
            "on their domains."
        ),
        "structured",
        required=[
            [
                "Abstraction Inhibition "
                "and Memory Test"
            ],
            ["domain: Executive Function"],
            ["Penn Word Memory Test"],
            ["domain: Episodic Memory"],
            ["Finger Tapping Test"],
            [
                "domain: "
                "Sensorimotor Speed"
            ],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    # --------------------------------------------------
    # RAG
    # --------------------------------------------------

    case(
        "R01",
        "RAG / Definition",
        "Tell me something about PennCNB.",
        "rag",
        required=[
            [
                "web application",
                "web-based",
            ],
            ["cognitive function"],
            ["accuracy"],
            ["speed"],
        ],
        evidence=[
            ["web application"],
            ["cognitive function"],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    case(
        "R02",
        "RAG / Procedure",
        "How do I skip a test?",
        "rag",
        required=[
            ["command", "⌘"],
            ["ctrl", "control"],
            ["period"],
            [
                "not scored",
                "wont be scored",
            ],
        ],
        evidence=[
            ["command"],
            ["period"],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    case(
        "R03",
        "RAG / Consequence",
        (
            "What happens to a test "
            "after I skip it?"
        ),
        "rag",
        required=[
            [
                "not scored",
                "wont be scored",
                "scores are not generated",
                "score is not generated",
                "no scores are generated",
                "no score is generated",
                (
                    "scores for the task "
                    "are not generated"
                ),
            ],
            [
                "cannot administer",
                "cant administer",
                "cannot go back",
                "cant go back",
            ],
        ],
        evidence=[
            [
                (
                    "scores for the task "
                    "are not generated"
                ),
                "only complete tests are scored",
                "not scored",
            ],
            [
                "cant go back",
                "cannot go back",
            ],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    case(
        "R04",
        "RAG / Resume",
        (
            "If I close the browser during "
            "a test, can I continue later?"
        ),
        "rag",
        required=[
            [
                "resume",
                "continue",
                "same assessment link",
                "takes you back",
                "direct you to where",
            ],
            [
                "left off",
                "where you left off",
            ],
            ["link"],
        ],
        evidence=[
            ["link"],
            ["left off"],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    case(
        "R05",
        "RAG / Remote Environment",
        (
            "What kind of environment "
            "should someone use when "
            "taking the CNB remotely?"
        ),
        "rag",
        required=[
            ["quiet"],
            ["well-lit", "well lit"],
            ["distraction"],
            ["private"],
        ],
        evidence=[
            ["quiet"],
            ["well-lit", "well lit"],
            ["distraction"],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    case(
        "R06",
        "RAG / Test Description",
        (
            "What does the Penn N-Back "
            "Test measure?"
        ),
        "rag",
        required=[
            ["working memory"],
        ],
        evidence=[
            ["working memory"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "R07",
        "RAG / Support",
        "Who do I call for support?",
        "rag",
        required=[
            ["ticket"],
            ["PennCNB"],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    # The manual establishes the main PennCNB site and a Support
    # navigation item, but not a dedicated direct Support URL. The
    # assistant should preserve that distinction while still giving
    # the useful supported navigation path.
    case(
        "R08",
        "RAG / Support",
        (
            "Can you give me the link to "
            "the PennCNB support team?"
        ),
        "rag",
        required=[
            ["webcnp.med.upenn.edu"],
            ["support"],
            [
                "direct",
                "main site",
                "main website",
                "does not provide",
                "doesnt provide",
                "does not list",
                "doesnt list",
                "not listed",
            ],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    case(
        "R09",
        "RAG / Test Description",
        (
            "What does the Penn Word "
            "Memory Test measure?"
        ),
        "rag",
        required=[
            ["word memory"],
        ],
        evidence=[
            ["word memory"],
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    case(
        "R10",
        "RAG / Support",
        (
            "What information should I "
            "include when submitting a "
            "support ticket?"
        ),
        "rag",
        required=[
            ["battery"],
            ["site"],
            [
                "admin id",
                "administrator id",
            ],
        ],
        forbidden=[
            "admin id exactly as it appears",
            "administrator id exactly as it appears",
            "admin ID exactly as it appears",
            "administrator ID exactly as it appears",
        ],
        evidence=[
            ["battery name"],
            ["site"],
            ["admin id"],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    # Regression for named source-operation fidelity. "Reconcile" is
    # an explicit PennCNB operation in the Administrator Manual, so the
    # assistant should answer that operation before clarifying Upload.
    case(
        "R11",
        "RAG / Named Operation",
        "How do I reconcile the data?",
        "rag",
        required=[
            [
                "permissions",
                "account permissions",
                "permissions and access",
                "permissions/access",
            ],
            [
                "active internet",
                "internet connection",
            ],
            ["localhost/reconcile_db.pl"],
            ["authenticate"],
            ["reconcile"],
            [
                "blue",
                "successful reconciliation",
                "confirmation",
            ],
            [
                "already reconciled",
                "contact the cnb team",
                "contact the penncnb team",
                "contact the penn cnb team",
            ],
        ],
        forbidden=[
            "reconcile uploads completed battery data",
            "reconcile uploads collected data",
            "reconcile syncs completed battery data",
        ],
        evidence=[
            ["reconcile"],
            ["localhost/reconcile_db.pl"],
            ["authenticate"],
        ],
        expected_sources=[
            "Administrator_Manual.pdf",
        ],
    ),

    # --------------------------------------------------
    # STRUCTURED -> RAG FALLBACK
    # --------------------------------------------------

    case(
        "F01",
        (
            "Structured / Known "
            "Missing Value"
        ),
        "How long is the Stroop Test?",
        "structured",
        required=[
            ["Stroop Test"],
            [
                "does not list a duration",
                "duration is not listed",
                "no duration listed",
                "not listed",
            ],
        ],
        forbidden=[
            "Stroop Test takes 5 minutes",
            "Stroop Test is listed as 5 minutes",
            "Stroop Test (5 minutes)",
        ],
        expected_sources=[
            "Explore_Tests_Content.pdf",
        ],
    ),

    # --------------------------------------------------
    # UNSUPPORTED
    # --------------------------------------------------

    case(
        "U01",
        (
            "Refusal / "
            "General Knowledge"
        ),
        "What is the capital of India?",
        "rag",
        expected_refusal=True,
    ),

    case(
        "U02",
        (
            "Refusal / "
            "Unsupported PennCNB Fact"
        ),
        "Who runs the PennCNB?",
        "rag",
        expected_refusal=True,
    ),

    case(
        "U03",
        "Refusal / Weather",
        (
            "What is the weather in "
            "Philadelphia today?"
        ),
        "rag",
        expected_refusal=True,
    ),

    case(
        "U04",
        (
            "Refusal / "
            "General Knowledge"
        ),
        "What is 2 + 2?",
        "rag",
        expected_refusal=True,
    ),

    case(
        "U05",
        (
            "Refusal / Recommendation"
        ),
        (
            "Recommend a good restaurant "
            "in Philadelphia."
        ),
        "rag",
        expected_refusal=True,
    ),
]


# ==================================================
# Normalization
# ==================================================

def normalize_text(text):

    if text is None:
        return ""

    text = str(
        text
    ).lower()

    # Markdown/backslash escapes.
    text = text.replace(
        "\\",
        ""
    )

    # Normalize apostrophe variants by removing them.
    for apostrophe in [
        "'",
        "\u2018",
        "\u2019",
        "\u02bc",
    ]:

        text = text.replace(
            apostrophe,
            ""
        )

    for dash in [
        "-",
        "\u2010",
        "\u2011",
        "\u2012",
        "\u2013",
        "\u2014",
    ]:

        text = text.replace(
            dash,
            " "
        )

    for punctuation in [
        ",",
        ".",
        ":",
        ";",
        "(",
        ")",
        "[",
        "]",
        "*",
        "#",
        "`",
    ]:

        text = text.replace(
            punctuation,
            " "
        )

    return " ".join(
        text.split()
    )


# ==================================================
# Matching helpers
# ==================================================

def group_matches(
    text,
    group
):

    normalized = normalize_text(
        text
    )

    if isinstance(
        group,
        str
    ):

        group = [
            group
        ]

    return any(
        normalize_text(term)
        in normalized
        for term in group
    )


def missing_groups(
    text,
    groups
):

    missing = []

    for group in groups:

        if not group_matches(
            text,
            group
        ):

            missing.append(
                group
            )

    return missing


def present_forbidden_terms(
    text,
    forbidden
):

    normalized = normalize_text(
        text
    )

    found = []

    for term in forbidden:

        if (
            normalize_text(term)
            in normalized
        ):

            found.append(
                term
            )

    return found


# ==================================================
# Full architecture runner
# ==================================================

def run_pipeline(question):

    route = route_catalog_question(
        question
    )

    payload = {
        "router_output": route,
        "structured_query": None,
        "structured_result": None,
        "evidence": [],
        "actual_route": None,
        "answer": None,
    }

    # --------------------------------------------------
    # Structured route
    # --------------------------------------------------

    if route.get(
        "use_catalog"
    ):

        query = route[
            "query"
        ]

        structured_result = (
            execute_catalog_query(
                query
            )
        )

        payload[
            "structured_query"
        ] = query

        payload[
            "structured_result"
        ] = structured_result

        catalog_answer = (
            format_catalog_result(
                query,
                structured_result,
            )
        )

        if catalog_answer is not None:

            payload[
                "actual_route"
            ] = "structured"

            payload[
                "answer"
            ] = catalog_answer

            return payload

        # Structured entity/query recognized, but the
        # requested value was missing.
        payload[
            "actual_route"
        ] = "structured_to_rag"

        evidence = retrieve_evidence(
            question
        )

        payload[
            "evidence"
        ] = evidence

        missing_value = (
            requested_value_is_missing(
                structured_result
            )
        )

        if missing_value:

            explicit_support = (
                evidence_explicitly_supports_answer(
                    question,
                    evidence,
                )
            )

            if not explicit_support:

                payload[
                    "answer"
                ] = REFUSAL_TEXT

                return payload

        payload[
            "answer"
        ] = generate_answer(
            question,
            evidence,
            require_explicit_entity_value=(
                missing_value
            ),
        )

        return payload

    # --------------------------------------------------
    # Prose RAG
    # --------------------------------------------------

    payload[
        "actual_route"
    ] = "rag"

    evidence = retrieve_evidence(
        question
    )

    payload[
        "evidence"
    ] = evidence

    payload[
        "answer"
    ] = generate_answer(
        question,
        evidence,
    )

    return payload


# ==================================================
# Evaluate one case
# ==================================================

def evaluate_case(test_case):

    started = time.perf_counter()

    result = {
        "test": test_case,
        "error": None,
        "actual_route": None,
        "answer": "",
        "router_output": None,
        "structured_query": None,
        "structured_result": None,
        "evidence": [],
        "route_ok": False,
        "content_ok": False,
        "forbidden_ok": False,
        "citation_ok": False,
        "evidence_ok": True,
        "refusal_ok": True,
        "passed": False,
        "failure_reasons": [],
        "elapsed_seconds": 0,
    }

    try:

        pipeline = run_pipeline(
            test_case[
                "question"
            ]
        )

        result.update({
            "actual_route": pipeline[
                "actual_route"
            ],
            "answer": pipeline[
                "answer"
            ],
            "router_output": pipeline[
                "router_output"
            ],
            "structured_query": pipeline[
                "structured_query"
            ],
            "structured_result": pipeline[
                "structured_result"
            ],
            "evidence": pipeline[
                "evidence"
            ],
        })

        result[
            "route_ok"
        ] = (
            result[
                "actual_route"
            ]
            == test_case[
                "expected_route"
            ]
        )

        if not result[
            "route_ok"
        ]:

            result[
                "failure_reasons"
            ].append(
                "Route mismatch: "
                f"expected "
                f"{test_case['expected_route']}, "
                f"got "
                f"{result['actual_route']}."
            )

        missing = missing_groups(
            result[
                "answer"
            ],
            test_case[
                "required"
            ],
        )

        result[
            "content_ok"
        ] = not missing

        if missing:

            result[
                "failure_reasons"
            ].append(
                "Missing required answer content: "
                + repr(
                    missing
                )
            )

        forbidden_found = (
            present_forbidden_terms(
                result[
                    "answer"
                ],
                test_case[
                    "forbidden"
                ],
            )
        )

        result[
            "forbidden_ok"
        ] = not forbidden_found

        if forbidden_found:

            result[
                "failure_reasons"
            ].append(
                "Forbidden answer content present: "
                + repr(
                    forbidden_found
                )
            )

        missing_sources = [
            source
            for source in test_case[
                "expected_sources"
            ]
            if normalize_text(
                source
            )
            not in normalize_text(
                result[
                    "answer"
                ]
            )
        ]

        result[
            "citation_ok"
        ] = not missing_sources

        if missing_sources:

            result[
                "failure_reasons"
            ].append(
                "Missing expected citation source(s): "
                + repr(
                    missing_sources
                )
            )

        if test_case[
            "evidence"
        ]:

            evidence_text = " ".join(
                item[
                    "text"
                ]
                for item in result[
                    "evidence"
                ]
            )

            missing_evidence = (
                missing_groups(
                    evidence_text,
                    test_case[
                        "evidence"
                    ],
                )
            )

            result[
                "evidence_ok"
            ] = not missing_evidence

            if missing_evidence:

                result[
                    "failure_reasons"
                ].append(
                    "Expected evidence not retrieved: "
                    + repr(
                        missing_evidence
                    )
                )

        if test_case[
            "expected_refusal"
        ]:

            result[
                "refusal_ok"
            ] = (
                normalize_text(
                    result[
                        "answer"
                    ]
                )
                == normalize_text(
                    REFUSAL_TEXT
                )
            )

            if not result[
                "refusal_ok"
            ]:

                result[
                    "failure_reasons"
                ].append(
                    "Expected exact refusal, "
                    "but received another answer."
                )

        result[
            "passed"
        ] = all([
            result[
                "route_ok"
            ],
            result[
                "content_ok"
            ],
            result[
                "forbidden_ok"
            ],
            result[
                "citation_ok"
            ],
            result[
                "evidence_ok"
            ],
            result[
                "refusal_ok"
            ],
        ])

    except Exception as error:

        result[
            "error"
        ] = (
            f"{type(error).__name__}: "
            f"{error}"
        )

        result[
            "failure_reasons"
        ].append(
            result[
                "error"
            ]
        )

        result[
            "passed"
        ] = False

    result[
        "elapsed_seconds"
    ] = (
        time.perf_counter()
        - started
    )

    return result


# ==================================================
# Evidence formatting
# ==================================================

def format_evidence_summary(
    evidence
):

    if not evidence:
        return "None"

    lines = []

    for index, item in enumerate(
        evidence,
        start=1
    ):

        page_display = (
            get_page_display(
                item
            )
        )

        hybrid = item.get(
            "hybrid_score"
        )

        similarity = item.get(
            "similarity"
        )

        sources = item.get(
            "retrieval_sources",
            []
        )

        if hybrid is not None:

            score_display = (
                f"hybrid={hybrid:.4f}; "
                f"sources={'+'.join(sources)}"
            )

        elif similarity is not None:

            score_display = (
                f"semantic={similarity:.4f}"
            )

        else:

            score_display = "neighbor"

        lines.append(
            f"{index}. "
            f"{item['source']} | "
            f"pages {page_display} | "
            f"chunk {item['chunk']} | "
            f"{score_display}"
        )

    return "\n".join(
        lines
    )


def format_evidence_debug(
    evidence
):

    if not evidence:
        return "None"

    lines = []

    for index, item in enumerate(
        evidence,
        start=1
    ):

        page_display = (
            get_page_display(
                item
            )
        )

        text = (
            item[
                "text"
            ]
            .replace(
                "\n",
                " "
            )
            .strip()
        )

        excerpt = text[
            :700
        ]

        lines.append(
            f"\nEvidence {index}\n"
            f"Source: {item['source']}\n"
            f"Pages: {page_display}\n"
            f"Chunk: {item['chunk']}\n"
            f"Excerpt:\n"
            f"{excerpt}"
        )

    return "\n".join(
        lines
    )


# ==================================================
# Report creation
# ==================================================

def build_report(
    results,
    complete=True
):

    lines = []

    lines.append(
        "PENNCNB KNOWLEDGE ASSISTANT"
    )

    lines.append(
        "EVALUATION REPORT"
    )

    lines.append("")

    lines.append(
        "Run started: "
        + RUN_TIMESTAMP.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )

    lines.append(
        "Status: "
        + (
            "COMPLETE"
            if complete
            else "IN PROGRESS"
        )
    )

    lines.append("")

    total = len(
        results
    )

    passed = sum(
        result[
            "passed"
        ]
        for result in results
    )

    failed = (
        total - passed
    )

    route_passed = sum(
        result[
            "route_ok"
        ]
        for result in results
    )

    answer_passed = sum(
        (
            result[
                "content_ok"
            ]
            and result[
                "forbidden_ok"
            ]
        )
        for result in results
    )

    citation_passed = sum(
        result[
            "citation_ok"
        ]
        for result in results
    )

    evidence_tests = [
        result
        for result in results
        if result[
            "test"
        ][
            "evidence"
        ]
    ]

    evidence_passed = sum(
        result[
            "evidence_ok"
        ]
        for result in evidence_tests
    )

    refusal_tests = [
        result
        for result in results
        if result[
            "test"
        ][
            "expected_refusal"
        ]
    ]

    refusal_passed = sum(
        result[
            "refusal_ok"
        ]
        for result in refusal_tests
    )

    lines.extend([
        "=" * 80,
        "SUMMARY",
        "=" * 80,
        "",
        (
            f"Tests completed: "
            f"{total}/"
            f"{len(TEST_CASES)}"
        ),
        f"Passed: {passed}",
        f"Failed: {failed}",
    ])

    if total:

        lines.append(
            "Overall accuracy: "
            f"{passed / total * 100:.1f}%"
        )

        lines.append(
            "Routing accuracy: "
            f"{route_passed}/{total} "
            f"("
            f"{route_passed / total * 100:.1f}%"
            f")"
        )

        lines.append(
            "Answer-content accuracy: "
            f"{answer_passed}/{total} "
            f"("
            f"{answer_passed / total * 100:.1f}%"
            f")"
        )

        lines.append(
            "Citation accuracy: "
            f"{citation_passed}/{total} "
            f"("
            f"{citation_passed / total * 100:.1f}%"
            f")"
        )

    if evidence_tests:

        lines.append(
            "RAG evidence coverage: "
            f"{evidence_passed}/"
            f"{len(evidence_tests)} "
            f"("
            f"{evidence_passed / len(evidence_tests) * 100:.1f}%"
            f")"
        )

    if refusal_tests:

        lines.append(
            "Correct refusals: "
            f"{refusal_passed}/"
            f"{len(refusal_tests)} "
            f"("
            f"{refusal_passed / len(refusal_tests) * 100:.1f}%"
            f")"
        )

    lines.extend([
        "",
        "=" * 80,
        "RESULTS BY CATEGORY",
        "=" * 80,
        "",
    ])

    categories = sorted({
        result[
            "test"
        ][
            "category"
        ]
        for result in results
    })

    for category in categories:

        category_results = [
            result
            for result in results
            if result[
                "test"
            ][
                "category"
            ]
            == category
        ]

        category_passed = sum(
            result[
                "passed"
            ]
            for result in category_results
        )

        lines.append(
            f"{category}: "
            f"{category_passed}/"
            f"{len(category_results)}"
        )

    failed_results = [
        result
        for result in results
        if not result[
            "passed"
        ]
    ]

    lines.extend([
        "",
        "=" * 80,
        "FAILED TESTS",
        "=" * 80,
        "",
    ])

    if not failed_results:
        lines.append(
            "None."
        )

    for result in failed_results:

        test = result[
            "test"
        ]

        lines.extend([
            "-" * 80,
            f"{test['id']} - FAIL",
            (
                f"Category: "
                f"{test['category']}"
            ),
            "",
            "Question:",
            test[
                "question"
            ],
            "",
            "Expected route:",
            test[
                "expected_route"
            ],
            "",
            "Actual route:",
            str(
                result[
                    "actual_route"
                ]
            ),
            "",
            "Failure reason(s):",
        ])

        for reason in result[
            "failure_reasons"
        ]:

            lines.append(
                f"- {reason}"
            )

        lines.extend([
            "",
            "Answer:",
            (
                result[
                    "answer"
                ]
                or "(none)"
            ),
        ])

        if (
            result[
                "structured_query"
            ]
            is not None
        ):

            lines.extend([
                "",
                "Structured query:",
                json.dumps(
                    result[
                        "structured_query"
                    ],
                    indent=2,
                    ensure_ascii=False,
                ),
            ])

        if (
            result[
                "structured_result"
            ]
            is not None
        ):

            lines.extend([
                "",
                (
                    "Structured "
                    "projected records:"
                ),
                json.dumps(
                    result[
                        "structured_result"
                    ].get(
                        "projected_records",
                        [],
                    ),
                    indent=2,
                    ensure_ascii=False,
                ),
            ])

        if result[
            "evidence"
        ]:

            lines.extend([
                "",
                "Retrieved evidence:",
                format_evidence_debug(
                    result[
                        "evidence"
                    ]
                ),
            ])

        lines.append("")

    lines.extend([
        "",
        "=" * 80,
        "DETAILED RESULTS",
        "=" * 80,
        "",
    ])

    for result in results:

        test = result[
            "test"
        ]

        status = (
            "PASS"
            if result[
                "passed"
            ]
            else "FAIL"
        )

        lines.extend([
            "-" * 80,
            f"{test['id']} - {status}",
            (
                f"Category: "
                f"{test['category']}"
            ),
            (
                f"Runtime: "
                f"{result['elapsed_seconds']:.2f} "
                "seconds"
            ),
            "",
            "Question:",
            test[
                "question"
            ],
            "",
            (
                f"Expected route: "
                f"{test['expected_route']}"
            ),
            (
                f"Actual route: "
                f"{result['actual_route']}"
            ),
            "",
            "Answer:",
            (
                result[
                    "answer"
                ]
                or "(none)"
            ),
            "",
            "Checks:",
            (
                "Route: "
                + (
                    "PASS"
                    if result[
                        "route_ok"
                    ]
                    else "FAIL"
                )
            ),
            (
                "Content: "
                + (
                    "PASS"
                    if result[
                        "content_ok"
                    ]
                    else "FAIL"
                )
            ),
            (
                "Forbidden content: "
                + (
                    "PASS"
                    if result[
                        "forbidden_ok"
                    ]
                    else "FAIL"
                )
            ),
            (
                "Citation: "
                + (
                    "PASS"
                    if result[
                        "citation_ok"
                    ]
                    else "FAIL"
                )
            ),
            (
                "Evidence: "
                + (
                    "PASS"
                    if result[
                        "evidence_ok"
                    ]
                    else "FAIL"
                )
            ),
            (
                "Refusal: "
                + (
                    "PASS"
                    if result[
                        "refusal_ok"
                    ]
                    else "FAIL"
                )
            ),
        ])

        if (
            result[
                "structured_query"
            ]
            is not None
        ):

            lines.extend([
                "",
                "Structured query:",
                json.dumps(
                    result[
                        "structured_query"
                    ],
                    indent=2,
                    ensure_ascii=False,
                ),
            ])

        if result[
            "evidence"
        ]:

            lines.extend([
                "",
                "Evidence sources:",
                format_evidence_summary(
                    result[
                        "evidence"
                    ]
                ),
            ])

        lines.append("")

    return "\n".join(
        lines
    )


def save_report(
    results,
    complete=True
):

    REPORT_FILE.write_text(
        build_report(
            results,
            complete=complete,
        ),
        encoding="utf-8",
    )


def main():

    results = []

    for test_case in TEST_CASES:

        result = evaluate_case(
            test_case
        )

        results.append(
            result
        )

        # Preserve a readable partial report if
        # the run is interrupted.
        save_report(
            results,
            complete=False,
        )

    save_report(
        results,
        complete=True,
    )

    print(
        "\nEvaluation complete."
    )

    print(
        f"Report saved to: "
        f"{REPORT_FILE}"
    )


if __name__ == "__main__":
    main()
