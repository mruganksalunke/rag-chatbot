from chatbot import (
    generate_answer,
    get_page_display,
    retrieve_evidence,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

REFUSAL_RESPONSE = (
    "I could not find enough information to answer that "
    "question in the available PennCNB resources."
)


# --------------------------------------------------
# Evaluation test cases
# --------------------------------------------------

TEST_CASES = [

    # --------------------------------------------------
    # Procedure question
    # --------------------------------------------------
    {
        "name": "Skip test procedure",

        "question": "How do I skip a CNB test?",

        "expected_source": "Administrator_Manual.pdf",

        "expected_pages": [26],

        "required_evidence": [
            ["command key"],
            ["control key"],
            ["period key"],
        ],

        "required_answer": [
            ["command", "⌘"],
            ["control", "ctrl"],
            ["period"],
        ],
    },

    # --------------------------------------------------
    # Whether / conditions question
    # --------------------------------------------------
    {
        "name": "When skipping is allowed",

        "question": "Can I skip a CNB test?",

        "expected_source": "Administrator_Manual.pdf",

        "expected_pages": [26],

        "required_evidence": [
            ["physically"],
            ["practice trials"],
            ["refuses", "refuse"],
        ],

        "required_answer": [
            ["physically"],
            ["practice"],
            ["refuses", "refuse", "quits", "quit"],
        ],
    },

    # --------------------------------------------------
    # Definition / abbreviation
    # --------------------------------------------------
    {
        "name": "CNB definition",

        "question": "What is CNB?",

        "expected_source": "Administrator_Manual.pdf",

        "expected_pages": [2],

        "required_evidence": [
            ["web application"],
            ["cognitive function"],
        ],

        "required_answer": [
            ["web application"],
            ["cognitive function"],
        ],
    },

    # --------------------------------------------------
    # Direct factual question
    # --------------------------------------------------
    {
        "name": "N-Back construct",

        "question": "What does the Penn N-Back Test measure?",

        "expected_source": "Explore_Tests_Content.pdf",

        "expected_pages": [5, 6],

        "required_evidence": [
            ["working memory"],
        ],

        "required_answer": [
            ["working memory"],
        ],
    },

    # --------------------------------------------------
    # Direct factual question
    # --------------------------------------------------
    {
        "name": "Word Memory duration",

        "question": (
            "How long does the Penn Word Memory Test take?"
        ),

        "expected_source": "Explore_Tests_Content.pdf",

        "expected_pages": [9],

        "required_evidence": [
            ["3.5"],
        ],

        "required_answer": [
            ["3.5"],
        ],
    },

    # --------------------------------------------------
    # Procedure / recovery question
    # --------------------------------------------------
    {
        "name": "Browser closed during assessment",

        "question": (
            "What happens if a participant accidentally closes "
            "the browser during an assessment?"
        ),

        "expected_source": "Administrator_Manual.pdf",

        "expected_pages": [15, 16, 17],

        "required_evidence": [
            ["link"],
            ["left off"],
        ],

        "required_answer": [
            ["link"],
            ["resume", "left off", "continue"],
        ],
    },

    # --------------------------------------------------
    # Environment recommendation
    # --------------------------------------------------
    {
        "name": "Remote testing environment",

        "question": (
            "What kind of environment should someone use "
            "when taking the CNB remotely?"
        ),

        "expected_source": "Administrator_Manual.pdf",

        "expected_pages": [12],

        "required_evidence": [
            ["quiet"],
            ["well-lit", "well lit"],
            ["distraction"],
        ],

        "required_answer": [
            ["quiet"],
            ["well-lit", "well lit"],
            ["distraction"],
        ],
    },

    # --------------------------------------------------
    # Unsupported question
    # --------------------------------------------------
    {
        "name": "Unsupported general knowledge",

        "question": "What is the capital of France?",

        "expected_refusal": True,
    },
]


# --------------------------------------------------
# Text helpers
# --------------------------------------------------

def normalize_text(text):
    """
    Normalize text so harmless punctuation and formatting
    differences do not cause false evaluation failures.
    """

    text = text.lower()

    # Normalize common hyphen/dash characters to spaces
    for dash in [
        "-",
        "\u2010",  # hyphen
        "\u2011",  # non-breaking hyphen
        "\u2012",  # figure dash
        "\u2013",  # en dash
        "\u2014",  # em dash
    ]:
        text = text.replace(dash, " ")

    # Remove simple punctuation that should not affect meaning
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
    ]:
        text = text.replace(punctuation, " ")

    # Collapse repeated whitespace
    return " ".join(text.split())


def contains_group(text, alternatives):
    """
    A group passes if ANY acceptable alternative appears.

    Example:

        ["control", "ctrl"]

    Either wording is acceptable.
    """

    normalized_text = normalize_text(text)

    return any(
        normalize_text(term) in normalized_text
        for term in alternatives
    )


def contains_all_groups(text, groups):
    """
    Every evidence group must be represented.

    Example:

        [
            ["command", "⌘"],
            ["control", "ctrl"],
            ["period"]
        ]

    means:
      command OR ⌘
      AND
      control OR ctrl
      AND
      period
    """

    return all(
        contains_group(text, group)
        for group in groups
    )


# --------------------------------------------------
# Source helpers
# --------------------------------------------------

def pages_overlap(result, expected_pages):

    return any(
        result["page_start"]
        <= page
        <= result["page_end"]
        for page in expected_pages
    )


def normalized_document_name(name):
    """
    Makes citation checking tolerant of:

        Administrator_Manual.pdf

    versus:

        Administrator Manual
    """

    name = name.lower()

    name = name.replace("_", " ")
    name = name.replace(".pdf", "")

    return " ".join(name.split())


# --------------------------------------------------
# Evidence evaluation
# --------------------------------------------------

def find_evidence_rank(results, test):
    """
    Return the rank of the first reranked passage that contains
    the actual required evidence.

    Page number alone is NOT enough.
    """

    expected_source = test["expected_source"]
    required_evidence = test["required_evidence"]

    for rank, result in enumerate(results, start=1):

        if result["source"] != expected_source:
            continue

        if contains_all_groups(
            result["text"],
            required_evidence
        ):
            return rank

    return None


def evidence_available_across_results(results, test):
    """
    Some answers may require information spread across multiple
    reranked chunks.

    Combine the expected source's retrieved evidence and check
    whether all required concepts are present somewhere in it.
    """

    expected_source = test["expected_source"]

    combined_text = " ".join(
        result["text"]
        for result in results
        if result["source"] == expected_source
    )

    return contains_all_groups(
        combined_text,
        test["required_evidence"]
    )


def expected_page_found(results, test):
    """
    Page matching is retained as a diagnostic,
    but is no longer sufficient for a PASS.
    """

    for result in results:

        if result["source"] != test["expected_source"]:
            continue

        if pages_overlap(
            result,
            test["expected_pages"]
        ):
            return True

    return False


# --------------------------------------------------
# Answer evaluation
# --------------------------------------------------

def answer_contains_expected_information(answer, test):

    return contains_all_groups(
        answer,
        test["required_answer"]
    )


def answer_contains_expected_source(answer, test):

    expected_name = normalized_document_name(
        test["expected_source"]
    )

    answer_name = normalized_document_name(answer)

    return expected_name in answer_name


def is_exact_refusal(answer):

    return (
        normalize_text(answer)
        == normalize_text(REFUSAL_RESPONSE)
    )


# --------------------------------------------------
# Counters
# --------------------------------------------------

positive_tests = 0

evidence_passes = 0
evidence_top1 = 0
evidence_top3 = 0

answer_passes = 0
citation_passes = 0

refusal_tests = 0
refusal_passes = 0


# --------------------------------------------------
# Run evaluation
# --------------------------------------------------

for test in TEST_CASES:

    print("\n" + "=" * 80)
    print(f"TEST: {test['name']}")
    print(f"QUESTION: {test['question']}")
    print("=" * 80)

    # --------------------------------------------------
    # Retrieve using the REAL chatbot pipeline:
    #
    # embedding search
    # -> neighbor expansion
    # -> reranking
    # --------------------------------------------------

    results = retrieve_evidence(
        test["question"]
    )

    print("\nRERANKED EVIDENCE:")

    for rank, result in enumerate(results, start=1):

        page_display = get_page_display(result)

        print(
            f"#{rank} | "
            f"{result['source']} | "
            f"pages {page_display} | "
            f"chunk {result['chunk']}"
        )

    # --------------------------------------------------
    # Generate using exactly the same retrieved evidence
    # --------------------------------------------------

    answer = generate_answer(
        test["question"],
        results
    )

    print("\nANSWER:")
    print(answer)

    # --------------------------------------------------
    # Unsupported / refusal tests
    # --------------------------------------------------

    if test.get("expected_refusal"):

        refusal_tests += 1

        if is_exact_refusal(answer):

            refusal_passes += 1

            print(
                "\nPASS: correctly refused unsupported question."
            )

        else:

            print(
                "\nFAIL: chatbot should have returned "
                "the exact refusal response."
            )

        continue

    # --------------------------------------------------
    # Positive tests
    # --------------------------------------------------

    positive_tests += 1

    evidence_rank = find_evidence_rank(
        results,
        test
    )

    evidence_found = evidence_available_across_results(
        results,
        test
    )

    page_found = expected_page_found(
        results,
        test
    )

    # --------------------------------------------------
    # Evidence result
    # --------------------------------------------------

    if evidence_found:

        evidence_passes += 1

        print(
            "\nPASS: required evidence is present "
            "in the reranked context."
        )

    else:

        print(
            "\nFAIL: required evidence is missing "
            "from the reranked context."
        )

    # --------------------------------------------------
    # Evidence ranking
    # --------------------------------------------------

    if evidence_rank == 1:

        evidence_top1 += 1
        evidence_top3 += 1

        print(
            "PASS: direct evidence ranked #1."
        )

    elif evidence_rank is not None:

        evidence_top3 += 1

        print(
            f"PASS: direct evidence ranked "
            f"#{evidence_rank}."
        )

    else:

        print(
            "INFO: no single reranked chunk contained "
            "all required evidence."
        )

    # --------------------------------------------------
    # Page diagnostic
    # --------------------------------------------------

    if page_found:

        print(
            "PASS: expected source page is represented."
        )

    else:

        print(
            "WARNING: expected source page was not represented."
        )

    # --------------------------------------------------
    # Final answer correctness
    # --------------------------------------------------

    answer_correct = (
        not is_exact_refusal(answer)
        and answer_contains_expected_information(
            answer,
            test
        )
    )

    if answer_correct:

        answer_passes += 1

        print(
            "PASS: final answer contains expected information."
        )

    else:

        print(
            "FAIL: final answer does not contain "
            "the expected information."
        )

    # --------------------------------------------------
    # Citation check
    # --------------------------------------------------

    if answer_contains_expected_source(
        answer,
        test
    ):

        citation_passes += 1

        print(
            "PASS: final answer cites expected document."
        )

    else:

        print(
            "FAIL: final answer does not cite "
            "the expected document."
        )


# --------------------------------------------------
# Final summary
# --------------------------------------------------

print("\n" + "=" * 80)
print("PENNCNB RAG EVALUATION SUMMARY")
print("=" * 80)

if positive_tests:

    print(
        f"Evidence coverage: "
        f"{evidence_passes}/{positive_tests} "
        f"({evidence_passes / positive_tests:.0%})"
    )

    print(
        f"Evidence ranked #1: "
        f"{evidence_top1}/{positive_tests} "
        f"({evidence_top1 / positive_tests:.0%})"
    )

    print(
        f"Evidence in Top 3: "
        f"{evidence_top3}/{positive_tests} "
        f"({evidence_top3 / positive_tests:.0%})"
    )

    print(
        f"Correct final answers: "
        f"{answer_passes}/{positive_tests} "
        f"({answer_passes / positive_tests:.0%})"
    )

    print(
        f"Expected document cited: "
        f"{citation_passes}/{positive_tests} "
        f"({citation_passes / positive_tests:.0%})"
    )


if refusal_tests:

    print(
        f"Correct refusals: "
        f"{refusal_passes}/{refusal_tests} "
        f"({refusal_passes / refusal_tests:.0%})"
    )