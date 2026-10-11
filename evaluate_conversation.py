from datetime import datetime
from pathlib import Path
import time

from chatbot import (
    REFUSAL_TEXT,
    process_question,
)

from session_state import (
    SessionState,
)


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
    / (
        "evaluation_conversation_"
        f"{RUN_ID}.txt"
    )
)


def normalize_text(text):
    if text is None:
        return ""

    text = str(text).lower()

    text = text.replace(
        "\\",
        ""
    )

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


def group_matches(
    text,
    group
):
    if isinstance(
        group,
        str
    ):
        group = [
            group
        ]

    normalized = normalize_text(
        text
    )

    return any(
        normalize_text(item)
        in normalized
        for item in group
    )


def missing_groups(
    text,
    groups
):
    return [
        group
        for group in groups
        if not group_matches(
            text,
            group
        )
    ]


def present_forbidden(
    text,
    forbidden
):
    normalized = normalize_text(
        text
    )

    return [
        item
        for item in forbidden
        if normalize_text(item)
        in normalized
    ]


SCENARIOS = [

    {
        "id": "C01",
        "name": (
            "Filter previous duration result "
            "by domain"
        ),
        "turns": [
            {
                "question": (
                    "Which tests take more "
                    "than 5 minutes?"
                ),
                "required": [
                    [
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ],
                    ["Penn N-Back Test"],
                    ["Effort Discounting Test"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Which of those are "
                    "Executive Function?"
                ),
                "required": [
                    [
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ],
                    ["Penn N-Back Test"],
                ],
                "forbidden": [
                    "Effort Discounting Test",
                ],
                "expected_route": "structured",
                "expected_scope": [
                    (
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ),
                    "Penn N-Back Test",
                    "Effort Discounting Test",
                ],
            },
        ],
    },

    {
        "id": "C02",
        "name": (
            "Filter previous short tests "
            "by domain"
        ),
        "turns": [
            {
                "question": (
                    "Which tests take less "
                    "than 3 minutes?"
                ),
                "required": [
                    ["Digit Symbol Recall Test"],
                    ["Motor Praxis Test"],
                    ["Finger Tapping Test"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Which of those are "
                    "Sensorimotor Speed?"
                ),
                "required": [
                    ["Motor Praxis Test"],
                    ["Finger Tapping Test"],
                ],
                "forbidden": [
                    "Digit Symbol Recall Test",
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C03",
        "name": (
            "Retrieve metadata for "
            "previous result set"
        ),
        "turns": [
            {
                "question": (
                    "Which tests are in the "
                    "Social Cognition domain?"
                ),
                "required": [
                    [
                        "Penn Emotion "
                        "Recognition Test"
                    ],
                    [
                        "Penn Emotion "
                        "Differentiation Test"
                    ],
                    [
                        "Penn Age "
                        "Differentiation Test"
                    ],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "How long are they?"
                ),
                "required": [
                    [
                        "Penn Emotion "
                        "Recognition Test"
                    ],
                    ["4 minutes"],
                    [
                        "Penn Emotion "
                        "Differentiation Test"
                    ],
                    [
                        "Penn Age "
                        "Differentiation Test"
                    ],
                    ["3 minutes"],
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C04",
        "name": (
            "Singular pronoun from "
            "structured to RAG"
        ),
        "turns": [
            {
                "question": (
                    "How long is the "
                    "Penn N-Back Test?"
                ),
                "required": [
                    ["Penn N-Back Test"],
                    ["10 minutes"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "What does it measure?"
                ),
                "required": [
                    ["working memory"],
                ],
                "expected_route": "rag",
                "resolved_contains": [
                    "Penn N-Back Test",
                ],
            },
        ],
    },

    {
        "id": "C05",
        "name": (
            "Filter missing-duration "
            "result set"
        ),
        "turns": [
            {
                "question": (
                    "Which tests have no "
                    "duration listed?"
                ),
                "required": [
                    ["Stroop Test"],
                    [
                        "Psychomotor "
                        "Vigilance Test"
                    ],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Which of those are "
                    "Executive Function?"
                ),
                "required": [
                    [
                        "Digit-Symbol "
                        "Substitution Test"
                    ],
                    [
                        "Psychomotor "
                        "Vigilance Test"
                    ],
                    [
                        "Penn Trailmaking "
                        "Test B"
                    ],
                    ["Stroop Test"],
                ],
                "forbidden": [
                    "Penn List Learning Test",
                    (
                        "Penn Conditional "
                        "Exclusion Test"
                    ),
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C06",
        "name": (
            "Sort within previous "
            "result set"
        ),
        "turns": [
            {
                "question": (
                    "Which tests take more "
                    "than 5 minutes?"
                ),
                "required": [
                    [
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ],
                    ["Penn N-Back Test"],
                    ["Effort Discounting Test"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Which one is shortest?"
                ),
                "required": [
                    ["Effort Discounting Test"],
                    ["6 minutes"],
                ],
                "forbidden": [
                    (
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ),
                    "Penn N-Back Test",
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C07",
        "name": (
            "Count within previous "
            "result set"
        ),
        "turns": [
            {
                "question": (
                    "Which tests take at "
                    "least 5 minutes?"
                ),
                "required": [
                    ["Penn N-Back Test"],
                    [
                        "Penn Continuous "
                        "Performance Test"
                    ],
                    [
                        "Penn Matrix "
                        "Analysis Test"
                    ],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "How many of those are "
                    "Executive Function?"
                ),
                "required": [
                    ["4"],
                ],
                "resolved_contains": [
                    "how many",
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C08",
        "name": (
            "Unresolved reference "
            "without history"
        ),
        "turns": [
            {
                "question": (
                    "Which of those are "
                    "Executive Function?"
                ),
                "required": [
                    [
                        "not sure",
                        "please name",
                        "referring to",
                    ],
                ],
                "expected_route": (
                    "clarification"
                ),
            },
        ],
    },

    {
        "id": "C09A",
        "name": (
            "Rank within previous "
            "result set"
        ),
        "turns": [
            {
                "question": (
                    "Which tests take more "
                    "than 5 minutes?"
                ),
                "required": [
                    [
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ],
                    ["Penn N-Back Test"],
                    ["Effort Discounting Test"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Which one is shortest?"
                ),
                "required": [
                    ["Effort Discounting Test"],
                    ["6 minutes"],
                ],
                "forbidden": [
                    (
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ),
                    "Penn N-Back Test",
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C09B",
        "name": (
            "Compare filtered conversational "
            "result set"
        ),
        "turns": [
            {
                "question": (
                    "Which tests take more "
                    "than 5 minutes?"
                ),
                "required": [
                    [
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ],
                    ["Penn N-Back Test"],
                    ["Effort Discounting Test"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Which of those are "
                    "Executive Function?"
                ),
                "required": [
                    [
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ],
                    ["Penn N-Back Test"],
                ],
                "forbidden": [
                    "Effort Discounting Test",
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Do those two take the "
                    "same amount of time?"
                ),
                "required": [
                    [
                        "Abstraction Inhibition "
                        "and Memory Test"
                    ],
                    ["Penn N-Back Test"],
                    ["10 minutes"],
                    [
                        "same",
                        "both",
                        "equal",
                        "tied",
                    ],
                ],
                "forbidden": [
                    "Effort Discounting Test",
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C10",
        "name": (
            "Do not equate battery resume "
            "with pausing an individual test"
        ),
        "turns": [
            {
                "question": (
                    "Can I pause a CNB test?"
                ),
                "expected_route": "rag",
                "expected_refusal": True,
            },
        ],
    },

    {
        "id": "C11",
        "name": (
            "Preserve local-laptop condition "
            "for data storage"
        ),
        "turns": [
            {
                "question": (
                    "When using a local laptop offline, "
                    "where is the data stored before upload?"
                ),
                "required": [
                    [
                        "stored locally",
                        "saved locally",
                    ],
                    [
                        "laptop",
                        "local laptop",
                    ],
                ],
                "expected_route": "rag",
            },
        ],
    },

    {
        "id": "C12",
        "name": (
            "Known missing duration remains "
            "answerable in follow-up"
        ),
        "turns": [
            {
                "question": (
                    "List tests with no duration listed."
                ),
                "required": [
                    ["Stroop Test"],
                    ["Psychomotor Vigilance Test"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "How long does Stroop take?"
                ),
                "required": [
                    ["Stroop Test"],
                    [
                        "does not list a duration",
                        "duration is not listed",
                        "no duration listed",
                        "not listed",
                    ],
                ],
                "forbidden": [
                    "Stroop Test takes 5 minutes",
                    "Stroop Test is listed as 5 minutes",
                    "Stroop Test (5 minutes)",
                ],
                "expected_route": "structured",
            },
        ],
    },

    {
        "id": "C13",
        "name": (
            "Broad ProctTrack workflow reaches "
            "required completion steps"
        ),
        "turns": [
            {
                "question": (
                    "What is ProctTrack?"
                ),
                "required": [
                    ["ProctTrack"],
                    ["proctored"],
                    [
                        "track",
                        "tracking",
                    ],
                ],
                "expected_route": "rag",
            },
            {
                "question": (
                    "Can you give me more information "
                    "regarding how to use it?"
                ),
                "required": [
                    ["ProctTrack"],
                    [
                        "Assessments",
                        "New Assessment",
                    ],
                    ["Search"],
                    [
                        "Datasetid",
                        "Dataset ID",
                    ],
                    [
                        "status code",
                        "Status Code",
                    ],
                    ["Edit"],
                    ["Save"],
                    [
                        "overall session",
                        "session status",
                        "status and comment",
                    ],
                ],
                "expected_route": "rag",
                "resolved_contains": [
                    "ProctTrack",
                ],
            },
        ],
    },

    {
        "id": "C14",
        "name": (
            "Explicit topic shift overrides an older "
            "conversation subject"
        ),
        "turns": [
            {
                "question": (
                    "What is ProctTrack?"
                ),
                "required": [
                    ["ProctTrack"],
                    ["proctored"],
                    [
                        "track",
                        "tracking",
                    ],
                ],
                "expected_route": "rag",
            },
            {
                "question": (
                    "Can you give me more details about it?"
                ),
                "required": [
                    ["ProctTrack"],
                ],
                "expected_route": "rag",
                "resolved_contains": [
                    "ProctTrack",
                ],
            },
            {
                "question": (
                    "How do I check the history of any "
                    "assessments that I conducted?"
                ),
                "required": [
                    ["Assessments"],
                    ["History"],
                    ["Battery"],
                    ["Site"],
                    ["Search"],
                ],
                "expected_route": "rag",
            },
            {
                "question": (
                    "Are you still talking of ProctTrack?"
                ),
                "required": [
                    [
                        "No",
                        "not",
                    ],
                    [
                        "Assessment History",
                        "assessment history",
                        "history",
                    ],
                ],
                "expected_route": "conversation_context",
            },
        ],
    },

    {
        "id": "C15",
        "name": (
            "Singular pronoun follows newest prose topic "
            "instead of older structured scope"
        ),
        "turns": [
            {
                "question": (
                    "Which tests take less than 3 minutes?"
                ),
                "required": [
                    ["Digit Symbol Recall Test"],
                    ["Motor Praxis Test"],
                    ["Finger Tapping Test"],
                ],
                "expected_route": "structured",
            },
            {
                "question": (
                    "Which of them is the shortest?"
                ),
                "required": [
                    ["Digit Symbol Recall Test"],
                    ["1.5 minutes"],
                ],
                "expected_route": "structured",
            },
            {
                "question": "What is ProctTrack?",
                "required": [
                    ["ProctTrack"],
                    ["proctored"],
                    ["track", "tracking"],
                ],
                "expected_route": "rag",
            },
            {
                "question": (
                    "Can you give me more information about "
                    "how to use it?"
                ),
                "required": [
                    ["ProctTrack"],
                    ["Assessments", "New Assessment"],
                    ["Search"],
                    ["Datasetid", "Dataset ID"],
                    ["status code", "Status Code"],
                    ["Edit"],
                    ["Save"],
                    [
                        "overall session",
                        "session status",
                        "status and comment",
                    ],
                ],
                "expected_route": "rag",
                "resolved_contains": [
                    "ProctTrack",
                ],
            },
        ],
    },
    {
        "id": "C16",
        "name": "Conversation shell handles generic user interaction",
        "turns": [
            {
                "question": "Hi",
                "required": [
                    ["PennCNB Knowledge Assistant"],
                    ["PennCNB"],
                ],
                "expected_route": "conversation_shell",
                "expected_intent": "greeting",
            },
            {
                "question": "Who are you?",
                "required": [
                    ["PennCNB Knowledge Assistant"],
                    ["approved PennCNB"],
                    ["cite", "cites"],
                ],
                "expected_route": "conversation_shell",
                "expected_intent": "identity",
            },
            {
                "question": "What can you help me with?",
                "required": [
                    ["PennCNB"],
                    ["tests"],
                    ["ProctTrack"],
                    ["administration"],
                ],
                "expected_route": "conversation_shell",
                "expected_intent": "capabilities",
            },
            {
                "question": "What can I ask you?",
                "required": [
                    ["PennCNB"],
                    ["tests"],
                    ["ProctTrack"],
                ],
                "expected_route": "conversation_shell",
                "expected_intent": "capabilities",
            },
            {
                "question": "Thanks",
                "required": [
                    ["welcome"],
                    ["PennCNB"],
                ],
                "expected_route": "conversation_shell",
                "expected_intent": "thanks",
            },
            {
                "question": "Bye",
                "required": [
                    ["PennCNB"],
                    ["Take care"],
                ],
                "expected_route": "conversation_shell",
                "expected_intent": "goodbye",
            },
        ],
    },
    {
        "id": "C17",
        "name": "Conversation shell does not replace the active PennCNB topic",
        "turns": [
            {
                "question": "What is ProctTrack?",
                "required": [
                    ["ProctTrack"],
                    ["proctored"],
                    ["track", "tracking"],
                ],
                "expected_route": "rag",
            },
            {
                "question": "Thanks",
                "required": [
                    ["welcome"],
                    ["PennCNB"],
                ],
                "expected_route": "conversation_shell",
                "expected_intent": "thanks",
            },
            {
                "question": "Can you tell me more about how to use it?",
                "required": [
                    ["ProctTrack"],
                    ["Search"],
                    ["Datasetid", "Dataset ID"],
                    ["Edit"],
                    ["Save"],
                    ["overall session", "session status", "status and comment"],
                ],
                "expected_route": "rag",
                "resolved_contains": ["ProctTrack"],
            },
        ],
    },
]


def evaluate_turn(
    turn_definition,
    trace
):
    failures = []

    answer = trace[
        "answer"
    ]

    missing = missing_groups(
        answer,
        turn_definition.get(
            "required",
            [],
        ),
    )

    if missing:
        failures.append(
            "Missing required answer content: "
            + repr(missing)
        )

    forbidden = present_forbidden(
        answer,
        turn_definition.get(
            "forbidden",
            [],
        ),
    )

    if forbidden:
        failures.append(
            "Forbidden answer content present: "
            + repr(forbidden)
        )

    expected_route = (
        turn_definition.get(
            "expected_route"
        )
    )

    if (
        expected_route
        and trace[
            "route"
        ]
        != expected_route
    ):
        failures.append(
            "Route mismatch: "
            f"expected {expected_route}, "
            f"got {trace['route']}."
        )

    expected_intent = (
        turn_definition.get(
            "expected_intent"
        )
    )

    if (
        expected_intent
        and trace.get(
            "conversation_intent"
        )
        != expected_intent
    ):
        failures.append(
            "Conversation intent mismatch: "
            f"expected {expected_intent}, "
            "got "
            f"{trace.get('conversation_intent')}."
        )

    for text in turn_definition.get(
        "resolved_contains",
        [],
    ):
        if normalize_text(text) not in normalize_text(
            trace[
                "resolved_question"
            ]
        ):
            failures.append(
                "Resolved question missing: "
                + repr(text)
            )

    expected_scope = (
        turn_definition.get(
            "expected_scope"
        )
    )

    if expected_scope is not None:
        if set(
            trace[
                "scope_test_names"
            ]
        ) != set(
            expected_scope
        ):
            failures.append(
                "Scope mismatch: "
                f"expected {expected_scope}, "
                "got "
                f"{trace['scope_test_names']}."
            )

    if turn_definition.get(
        "expected_refusal",
        False,
    ):
        if normalize_text(
            answer
        ) != normalize_text(
            REFUSAL_TEXT
        ):
            failures.append(
                "Expected exact refusal, "
                "but received another answer."
            )

    return failures


def run_scenario(scenario):
    session = SessionState()
    turn_results = []

    for turn_number, definition in enumerate(
        scenario["turns"],
        start=1,
    ):
        started = time.perf_counter()

        trace = process_question(
            definition[
                "question"
            ],
            session_state=session,
        )

        failures = evaluate_turn(
            definition,
            trace,
        )

        elapsed = (
            time.perf_counter()
            - started
        )

        turn_results.append({
            "turn_number": turn_number,
            "definition": definition,
            "trace": trace,
            "failures": failures,
            "passed": not failures,
            "elapsed_seconds": elapsed,
        })

    return {
        "scenario": scenario,
        "turn_results": turn_results,
        "passed": all(
            item["passed"]
            for item in turn_results
        ),
    }


def evidence_refinement_summary(trace):
    assessment = trace.get(
        "evidence_assessment"
    )

    if not assessment:
        return None

    initial = assessment.get(
        "initial",
        {},
    )
    after_continuity = assessment.get(
        "after_continuity",
        initial,
    )
    final = assessment.get(
        "final",
        {},
    )
    continuity = assessment.get(
        "continuity_expansions",
        [],
    )
    retries = assessment.get(
        "retrieval_retries",
        [],
    )

    continuity_new = sum(
        len(
            item.get(
                "new_evidence_ids",
                [],
            )
        )
        for item in continuity
    )

    return (
        "Evidence refinement: "
        f"initial={initial.get('overall_status')}; "
        "continuity_attempted="
        f"{assessment.get('continuity_attempted', False)}; "
        f"continuity_new={continuity_new}; "
        "after_continuity="
        f"{after_continuity.get('overall_status')}; "
        f"retry_attempted={assessment.get('retry_attempted', False)}; "
        f"retries={len(retries)}; "
        f"final={final.get('overall_status')}"
    )


def build_report(
    scenario_results
):
    total_scenarios = len(
        scenario_results
    )

    passed_scenarios = sum(
        result["passed"]
        for result in scenario_results
    )

    all_turns = [
        turn
        for scenario_result
        in scenario_results
        for turn in scenario_result[
            "turn_results"
        ]
    ]

    passed_turns = sum(
        turn["passed"]
        for turn in all_turns
    )

    lines = [
        (
            "PENNCNB KNOWLEDGE ASSISTANT "
            "- CONVERSATION EVALUATION"
        ),
        "",
        (
            "Run started: "
            + RUN_TIMESTAMP.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        ),
        "",
        "=" * 80,
        "SUMMARY",
        "=" * 80,
        "",
        (
            f"Scenarios passed: "
            f"{passed_scenarios}/"
            f"{total_scenarios}"
        ),
        (
            f"Turns passed: "
            f"{passed_turns}/"
            f"{len(all_turns)}"
        ),
    ]

    if total_scenarios:
        lines.append(
            "Scenario accuracy: "
            f"{passed_scenarios / total_scenarios * 100:.1f}%"
        )

    if all_turns:
        lines.append(
            "Turn accuracy: "
            f"{passed_turns / len(all_turns) * 100:.1f}%"
        )

    lines.extend([
        "",
        "=" * 80,
        "FAILED SCENARIOS",
        "=" * 80,
        "",
    ])

    failed = [
        result
        for result in scenario_results
        if not result["passed"]
    ]

    if not failed:
        lines.append(
            "None."
        )

    for result in failed:
        scenario = result[
            "scenario"
        ]

        lines.extend([
            "-" * 80,
            (
                f"{scenario['id']} - "
                f"{scenario['name']}"
            ),
        ])

        for turn in result[
            "turn_results"
        ]:
            if turn[
                "passed"
            ]:
                continue

            trace = turn[
                "trace"
            ]

            lines.extend([
                "",
                (
                    f"Turn "
                    f"{turn['turn_number']} - FAIL"
                ),
                "Question:",
                turn[
                    "definition"
                ][
                    "question"
                ],
                "",
                "Resolved question:",
                trace[
                    "resolved_question"
                ],
                "",
                "Scope:",
                repr(
                    trace[
                        "scope_test_names"
                    ]
                ),
                "",
                "Route:",
                trace[
                    "route"
                ],
                "",
                "Answer:",
                trace[
                    "answer"
                ],
            ])

            refinement = (
                evidence_refinement_summary(
                    trace
                )
            )

            if refinement:
                lines.extend([
                    "",
                    refinement,
                ])

            lines.extend([
                "",
                "Failure reason(s):",
            ])

            for failure in turn[
                "failures"
            ]:
                lines.append(
                    f"- {failure}"
                )

        lines.append("")

    lines.extend([
        "",
        "=" * 80,
        "DETAILED RESULTS",
        "=" * 80,
        "",
    ])

    for result in scenario_results:
        scenario = result[
            "scenario"
        ]

        scenario_status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        lines.extend([
            "-" * 80,
            (
                f"{scenario['id']} - "
                f"{scenario_status}"
            ),
            scenario["name"],
            "",
        ])

        for turn in result[
            "turn_results"
        ]:
            trace = turn[
                "trace"
            ]

            status = (
                "PASS"
                if turn["passed"]
                else "FAIL"
            )

            lines.extend([
                (
                    f"Turn "
                    f"{turn['turn_number']} "
                    f"- {status}"
                ),
                (
                    f"Runtime: "
                    f"{turn['elapsed_seconds']:.2f} "
                    "seconds"
                ),
                "Question:",
                turn[
                    "definition"
                ][
                    "question"
                ],
                "Resolved question:",
                trace[
                    "resolved_question"
                ],
                (
                    "Scope: "
                    + repr(
                        trace[
                            "scope_test_names"
                        ]
                    )
                ),
                (
                    "Result test names: "
                    + repr(
                        trace[
                            "result_test_names"
                        ]
                    )
                ),
                (
                    "Route: "
                    + trace["route"]
                ),
                "Answer:",
                trace["answer"],
            ])

            refinement = (
                evidence_refinement_summary(
                    trace
                )
            )

            if refinement:
                lines.append(
                    refinement
                )

            lines.append("")

    return "\n".join(lines)


def main():
    results = []

    for scenario in SCENARIOS:
        result = run_scenario(
            scenario
        )

        results.append(result)

        REPORT_FILE.write_text(
            build_report(results),
            encoding="utf-8",
        )

    print(
        "\nConversation evaluation complete."
    )

    print(
        "Report saved to: "
        f"{REPORT_FILE}"
    )


if __name__ == "__main__":
    main()
