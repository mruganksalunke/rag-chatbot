import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from catalog import tests


RESOLVER_MODEL = "gpt-6-luna"
RECENT_TURN_LIMIT = 6

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in .env")

client = OpenAI(api_key=api_key)

TEST_NAMES = [
    row["test_name"]
    for row in tests
]

TEST_NAME_LOOKUP = {
    name.lower(): name
    for name in TEST_NAMES
}

REFERENCE_PATTERN = re.compile(
    (
        r"\b("
        r"those|these|them|they|their|"
        r"it|its|that one|this one|"
        r"the one|which one|ones|"
        r"first one|second one|third one|"
        r"first|second|third|"
        r"former|latter"
        r")\b"
    ),
    flags=re.IGNORECASE,
)

# References that inherently point to a prior result set or ordered list.
# These require an explicit structured scope when prior test results exist.
# Singular pronouns such as "it" are intentionally excluded because they can
# refer to a non-catalog conversational subject (for example, a workflow or
# interface) introduced in the immediately preceding turn.
RESULT_SET_REFERENCE_PATTERN = re.compile(
    (
        r"\b("
        r"those|these|them|they|their|ones|"
        r"which one|"
        r"first one|second one|third one|"
        r"first|second|third|former|latter"
        r")\b"
    ),
    flags=re.IGNORECASE,
)


# These are semantic operation anchors, not PennCNB facts.  They let the
# resolver verify that a rewrite did not silently change what computation the
# user asked for while resolving a conversational reference.
INTENT_ANCHOR_PATTERNS = {
    "count": [
        r"\bhow\s+many\b",
        r"\bcount\b",
        r"\bnumber\s+of\b",
    ],
    "sort_shortest": [
        r"\bshortest\b",
        r"\bleast\s+time\b",
    ],
    "sort_longest": [
        r"\blongest\b",
        r"\bmost\s+time\b",
    ],
    "comparison_same": [
        r"\bsame\b",
        r"\bequal\b",
        r"\btied\b",
    ],
    "comparison_different": [
        r"\bdifferent\b",
        r"\bdiffer\b",
    ],
    "duration_lookup": [
        r"\bhow\s+long\b",
        r"\bduration\b",
    ],
    "measure": [
        r"\bmeasure(?:s|d)?\b",
    ],
    "involve": [
        r"\binvolve(?:s|d)?\b",
        r"\bwhat\s+does\b.*\bdo\b",
    ],
    "procedure_how": [
        r"\bhow\s+(?:do|does|can|should)\b",
    ],
    "existence": [
        r"\bare\s+there\b",
        r"\bis\s+there\b",
        r"\bdo\s+any\b",
        r"\bdoes\s+any\b",
    ],
    "greater_than": [
        r"\bmore\s+than\b",
        r"\blonger\s+than\b",
        r"\bgreater\s+than\b",
    ],
    "greater_equal": [
        r"\bat\s+least\b",
        r"\bor\s+longer\b",
    ],
    "less_than": [
        r"\bless\s+than\b",
        r"\bshorter\s+than\b",
    ],
    "less_equal": [
        r"\bat\s+most\b",
        r"\bor\s+shorter\b",
    ],
    "exact": [
        r"\bexactly\b",
    ],
    "range": [
        r"\bbetween\b",
    ],
    "missing": [
        r"\bno\s+duration\b",
        r"\bwithout\s+(?:a\s+)?(?:listed\s+)?duration\b",
        r"\bmissing\s+duration\b",
        r"\bnot\s+listed\b",
    ],
}


def get_intent_signature(text):
    """
    Return the computational/question-intent anchors expressed in text.

    This is deliberately domain-light: it protects operations such as count,
    rank, comparison, duration lookup, thresholds, and descriptive intent.  It
    does not decide the answer or add PennCNB knowledge.
    """

    if not isinstance(text, str):
        return set()

    signature = set()

    for name, patterns in INTENT_ANCHOR_PATTERNS.items():
        if any(
            re.search(pattern, text, flags=re.IGNORECASE)
            for pattern in patterns
        ):
            signature.add(name)

    return signature


def resolution_preserves_intent(original_question, resolved_question):
    """
    A resolver may add entity names, but it may not remove an operation the
    user explicitly requested.
    """

    original = get_intent_signature(original_question)
    resolved = get_intent_signature(resolved_question)

    return original.issubset(resolved)


def contains_context_reference(question):
    return bool(
        REFERENCE_PATTERN.search(question)
    )


def strip_code_fences(text):
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines:
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    return text


def parse_json_response(text):
    cleaned = strip_code_fences(text)

    try:
        return json.loads(cleaned)

    except json.JSONDecodeError:
        return None


def canonicalize_test_name(value):
    if not isinstance(value, str):
        return None

    return TEST_NAME_LOOKUP.get(
        value.strip().lower()
    )


def get_allowed_context_test_names(session_state):
    return set(
        session_state.recent_test_names(
            limit=RECENT_TURN_LIMIT
        )
    )


def format_recent_context(session_state):
    blocks = []

    for index, turn in enumerate(
        session_state.recent_turns(
            limit=RECENT_TURN_LIMIT
        ),
        start=1,
    ):
        result_names = (
            ", ".join(turn.result_test_names)
            if turn.result_test_names
            else "(none)"
        )

        block = (
            f"TURN {index}\n"
            f"User: {turn.user_question}\n"
            f"Resolved: {turn.resolved_question}\n"
            f"Assistant: {turn.assistant_answer}\n"
            f"Route: {turn.route}\n"
            f"Result test names: {result_names}"
        )

        blocks.append(block)

    return "\n\n".join(blocks)


def standalone_resolution(question):
    return {
        "needs_context": False,
        "can_resolve": True,
        "resolved_question": question,
        "scope_test_names": [],
        "conversation_meta": False,
    }


def unresolved_resolution(question):
    return {
        "needs_context": True,
        "can_resolve": False,
        "resolved_question": question,
        "scope_test_names": [],
        "conversation_meta": False,
    }


def resolve_question(question, session_state):
    """
    Resolve references in a follow-up question.

    Conversation history is used only for reference resolution.
    It is never treated as authoritative PennCNB evidence.
    """

    if (
        session_state is None
        or not session_state.has_history()
    ):
        return standalone_resolution(question)

    recent_context = format_recent_context(
        session_state
    )

    allowed_names = get_allowed_context_test_names(
        session_state
    )

    allowed_name_text = (
        "\n".join(
            f"- {name}"
            for name in sorted(allowed_names)
        )
        if allowed_names
        else "(none)"
    )

    all_test_name_text = "\n".join(
        f"- {name}"
        for name in TEST_NAMES
    )

    prompt = f"""
You are the conversation-context resolver for the PennCNB
Knowledge Assistant.

You do NOT answer the user's question.

Your only job is to turn a conversational follow-up into a
standalone question and, when appropriate, identify the exact
previous test result set that the user is referring to.

RECENT CONVERSATION:

{recent_context}


TEST NAMES AVAILABLE FROM RECENT RESULT SETS:

{allowed_name_text}


ALL VALID PENNCB TEST NAMES:

{all_test_name_text}


CURRENT USER QUESTION:

{question}


RULES:

1. Conversation memory is ONLY for reference resolution.

2. Do not use a prior assistant answer as factual authority.

3. Do not add new PennCNB facts.

4. If the current question is already a standalone PennCNB information
   question, and it is NOT a conversation-meta question, return it
   unchanged with:
   - needs_context = false
   - can_resolve = true
   - scope_test_names = []
   - conversation_meta = false

5. If words such as "those", "these", "them", "they", "it",
   "the second one", "which one", or similar expressions refer
   to a previous test result set, resolve them from the recent
   conversation.

6. scope_test_names may contain ONLY test names that appeared in
   a recent Result test names list.

7. For a structured metadata question over a previous result set,
   use scope_test_names to carry the previous entity set. Resolve the
   reference with the smallest possible rewrite. DO NOT paraphrase away
   the user's requested operation, quantifier, comparison, rank, threshold,
   or question type.

   In particular, preserve intent such as:
   - count: "how many" / count / number of
   - selection: which tests
   - ranking: shortest / longest
   - comparison: same / different
   - lookup: how long / duration / domain / subdomain
   - thresholds: more than / at least / less than / at most / exactly
   - missing-value questions

   Example 1:

   Previous result test names:
   - Test A
   - Test B
   - Test C

   Current:
   "Which of those are Executive Function?"

   resolved_question:
   "Which of the referenced tests are in the Executive Function domain?"

   scope_test_names:
   ["Test A", "Test B", "Test C"]

   Example 2:

   Current:
   "How many of those are Executive Function?"

   resolved_question:
   "How many of the referenced tests are in the Executive Function domain?"

   IMPORTANT: Do NOT rewrite this as "Which tests are in the Executive
   Function domain?" because that changes a count request into a list request.

8. For a singular reference to one specific prior test, name the
   test explicitly in resolved_question.

   Example:

   Previous result test names:
   - Test A

   Current:
   "What does it measure?"

   resolved_question:
   "What does Test A measure?"

   scope_test_names:
   ["Test A"]

9. If the user says "first", "second", "third", etc., use the
   order of the relevant recent Result test names list.

10. For descriptive prose questions about one or more prior tests,
    include the explicit test name(s) in resolved_question so
    document retrieval has the entity names available.

11. CURRENT-TURN PRECEDENCE:

    An explicit concept, feature, workflow, object, or subject introduced
    in the CURRENT USER QUESTION takes precedence over an older
    conversational subject.

    Conversation history is used to fill in genuinely missing information,
    such as pronouns, ellipsis, omitted test names, or references like
    "those". It must not overwrite an explicit current-turn topic.

    Example:

    Earlier topic:
    ProctTrack

    Current:
    "How do I check the history of assessments I conducted?"

    This is a new explicit topic. Keep the question about assessment
    history. Do not rewrite it as a ProctTrack question just because
    ProctTrack was discussed earlier.

12. CONVERSATION-META QUESTIONS:

    Some follow-ups ask about the conversation itself rather than asking
    for a PennCNB fact.

    Examples:
    - "Are you still talking about ProctTrack?"
    - "Was your previous answer about Assessment History?"
    - "What were you referring to?"
    - "Did you mean X or Y?"

    For a conversation-meta question:
    - conversation_meta = true
    - needs_context = true
    - can_resolve = true
    - keep resolved_question as the user's current wording
    - scope_test_names = []

    Do NOT convert a conversation-meta question into a PennCNB factual
    question. A downstream conversation-history route will answer it from
    the immediately preceding turn.

13. SINGULAR NON-CATALOG REFERENCES:

    A singular reference such as "it", "its", "this one", or "that one"
    may refer to an explicitly named conversational subject that is NOT a
    catalog test or test-result set (for example, a workflow, interface,
    feature, operation, or section discussed in the immediately preceding
    turn).

    In that case:
    - rewrite the current question so the named subject appears explicitly
    - needs_context = true
    - can_resolve = true
    - scope_test_names = []
    - conversation_meta = false

    An empty scope_test_names is VALID for this case. The scope field is only
    for canonical PennCNB test result sets; it is not a general-purpose topic
    memory field.

    Example:

    Previous resolved question:
    "What is Workflow X?"

    Current:
    "Can you explain how to use it?"

    resolved_question:
    "Can you explain how to use Workflow X?"

    scope_test_names:
    []

14. If the reference is ambiguous or cannot be resolved from the
    available history:
    - needs_context = true
    - can_resolve = false
    - scope_test_names = []
    - conversation_meta = false

15. Do not answer the question.

15. Return ONLY valid JSON.

OUTPUT SCHEMA:

{{
    "needs_context": true,
    "can_resolve": true,
    "resolved_question": "...",
    "scope_test_names": [
        "Exact Test Name"
    ],
    "conversation_meta": false
}}
"""

    response = client.responses.create(
        model=RESOLVER_MODEL,
        input=prompt,
    )

    parsed = parse_json_response(
        response.output_text
    )

    if not isinstance(parsed, dict):
        if contains_context_reference(question):
            return unresolved_resolution(question)

        return standalone_resolution(question)

    needs_context = parsed.get(
        "needs_context"
    )

    can_resolve = parsed.get(
        "can_resolve"
    )

    resolved_question = parsed.get(
        "resolved_question"
    )

    scope_values = parsed.get(
        "scope_test_names",
        [],
    )

    conversation_meta = parsed.get(
        "conversation_meta",
        False,
    )

    if not isinstance(needs_context, bool):
        needs_context = contains_context_reference(
            question
        )

    if not isinstance(can_resolve, bool):
        can_resolve = True

    if not isinstance(resolved_question, str):
        resolved_question = question

    if not isinstance(scope_values, list):
        scope_values = []

    if not isinstance(conversation_meta, bool):
        conversation_meta = False

    # Conversation-meta questions are deliberately not rewritten into
    # document questions. They are answered from the immediately preceding
    # conversation turn by chatbot.py.
    if conversation_meta:
        return {
            "needs_context": True,
            "can_resolve": True,
            "resolved_question": question.strip(),
            "scope_test_names": [],
            "conversation_meta": True,
        }

    canonical_scope = []
    invalid_scope = False

    for value in scope_values:
        canonical = canonicalize_test_name(
            value
        )

        if canonical is None:
            invalid_scope = True
            continue

        if canonical not in allowed_names:
            invalid_scope = True
            continue

        if canonical not in canonical_scope:
            canonical_scope.append(canonical)

    if (
        needs_context
        and (
            invalid_scope
            or not can_resolve
        )
    ):
        return unresolved_resolution(question)

    if (
        needs_context
        and contains_context_reference(question)
        and not canonical_scope
        and allowed_names
    ):
        # A prior structured result set may coexist with a newer, explicit
        # non-catalog topic. Do not force every singular pronoun back onto the
        # older test scope.
        #
        # Set/ordinal references ("those", "them", "second one", etc.) still
        # require an explicit canonical scope. For a singular generic pronoun
        # ("it", "its", "this one", "that one"), accept the resolver's
        # rewrite only when it actually replaced the unresolved reference with
        # an explicit subject. This preserves ambiguity protection while
        # allowing topic handoff from structured results to prose workflows.
        if RESULT_SET_REFERENCE_PATTERN.search(question):
            return unresolved_resolution(question)

        if (
            contains_context_reference(resolved_question)
            or resolved_question.strip().lower()
            == question.strip().lower()
        ):
            return unresolved_resolution(question)

    resolved_question = resolved_question.strip()

    # Final deterministic guard: conversation resolution may identify the
    # entity scope, but it may not change the computational intent. If the
    # model's rewrite drops an explicit intent anchor, keep the user's
    # original wording and rely on scope_test_names to resolve the reference.
    # Downstream structured routing/planning already receives that scope.
    if (
        needs_context
        and canonical_scope
        and not resolution_preserves_intent(
            question,
            resolved_question,
        )
    ):
        resolved_question = question.strip()

    return {
        "needs_context": needs_context,
        "can_resolve": can_resolve,
        "resolved_question": resolved_question,
        "scope_test_names": canonical_scope,
        "conversation_meta": False,
    }
