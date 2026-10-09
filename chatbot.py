import os

from dotenv import load_dotenv
from openai import OpenAI

from search import (
    search,
    expand_with_neighbors,
)

from catalog_answer import (
    get_catalog_attempt,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RETRIEVAL_TOP_K = 10
RERANK_TOP_K = 3
NEIGHBOR_WINDOW = 2

CHAT_MODEL = "gpt-6-luna"

DEBUG = False


REFUSAL_TEXT = (
    "I could not find enough information to answer that\n"
    "question in the available PennCNB resources."
)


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
# Helper functions
# --------------------------------------------------

def get_page_display(result):
    """
    Return a human-readable page or page range.
    """

    if (
        result["page_start"]
        == result["page_end"]
    ):

        return str(
            result["page_start"]
        )

    return (
        f"{result['page_start']}-"
        f"{result['page_end']}"
    )


def get_score_display(result):
    """
    Human-readable retrieval score information.
    """

    similarity = result.get(
        "similarity"
    )

    hybrid_score = result.get(
        "hybrid_score"
    )

    retrieval_sources = result.get(
        "retrieval_sources",
        []
    )

    if hybrid_score is not None:

        sources = (
            "+".join(
                retrieval_sources
            )
            if retrieval_sources
            else "hybrid"
        )

        return (
            f"hybrid={hybrid_score:.4f} "
            f"[{sources}]"
        )

    if similarity is not None:

        return (
            f"semantic={similarity:.4f}"
        )

    return "neighbor"


# --------------------------------------------------
# Format evidence for generator
# --------------------------------------------------

def format_context(results):

    context_blocks = []

    for i, result in enumerate(
        results,
        start=1
    ):

        page_display = (
            get_page_display(
                result
            )
        )

        block = (
            f"SOURCE {i}\n"
            f"Document: {result['source']}\n"
            f"Pages: {page_display}\n"
            f"Chunk: {result['chunk']}\n"
            f"Text:\n"
            f"{result['text']}"
        )

        context_blocks.append(
            block
        )

    return "\n\n".join(
        context_blocks
    )


# --------------------------------------------------
# Debug output
# --------------------------------------------------

def print_candidates(results):

    if not DEBUG:
        return

    print(
        "\nDEBUG - Candidates BEFORE reranking:"
    )

    for rank, result in enumerate(
        results,
        start=1
    ):

        page_display = (
            get_page_display(
                result
            )
        )

        score_display = (
            get_score_display(
                result
            )
        )

        print(
            f"#{rank} | "
            f"{result['source']} | "
            f"pages {page_display} | "
            f"chunk {result['chunk']} | "
            f"{score_display}"
        )


def print_reranked_results(results):

    if not DEBUG:
        return

    print(
        "\nDEBUG - Results AFTER reranking:"
    )

    for rank, result in enumerate(
        results,
        start=1
    ):

        page_display = (
            get_page_display(
                result
            )
        )

        score_display = (
            get_score_display(
                result
            )
        )

        print(
            f"\n#{rank} | "
            f"{result['source']} | "
            f"pages {page_display} | "
            f"chunk {result['chunk']} | "
            f"{score_display}"
        )

        print(
            result["text"]
        )


# --------------------------------------------------
# Reranking
# --------------------------------------------------

def rerank_results(
    question,
    results,
    top_k=3
):

    candidates = []

    for i, result in enumerate(
        results,
        start=1
    ):

        page_display = (
            get_page_display(
                result
            )
        )

        candidate = (
            f"CANDIDATE {i}\n"
            f"Document: {result['source']}\n"
            f"Pages: {page_display}\n"
            f"Chunk: {result['chunk']}\n"
            f"Text:\n"
            f"{result['text']}\n"
        )

        candidates.append(
            candidate
        )

    candidate_text = "\n\n".join(
        candidates
    )

    prompt = f"""
You are a reranker for a PennCNB document retrieval system.

Your job is NOT to answer the user's question.

Your job is to determine which candidate passages most directly
contain the information needed to answer the user's exact question.

USER QUESTION:

{question}


CANDIDATE PASSAGES:

{candidate_text}


RANKING RULES:

1. Rank passages based on whether they DIRECTLY contain the
   information needed to answer the user's question.

2. Do not rank a passage highly merely because it contains
   similar words or discusses the same general topic.

3. Pay close attention to the user's exact intent.

4. If the user asks HOW to perform an action:
   prioritize passages containing actual procedural steps,
   commands, buttons, keyboard shortcuts, or instructions.

5. If the user asks WHEN something should be done:
   prioritize passages describing conditions or circumstances.

6. If the user asks WHETHER or CAN something be done:
   prioritize passages describing whether the action is allowed
   and under what conditions.

7. If the user asks WHAT something is or WHAT it measures:
   prioritize passages containing the direct definition or
   description.

8. If the user asks what information should be included,
   submitted, provided, entered, or reported:
   prioritize passages that explicitly list the requested
   information.

9. If the question asks WHO runs, owns, leads, manages, created,
   developed, operates, maintains, or is responsible for
   something, rank highly only passages that explicitly establish
   that requested relationship.

   Do not treat support, configuration, account assignment,
   administration, or related activities as equivalent evidence
   for ownership, leadership, or operational responsibility.

10. Prefer a passage containing the actual answer over one that
    merely contains a matching heading or related terminology.

Return ONLY the candidate numbers, ordered from most relevant
to least relevant.

Return exactly {top_k} candidate numbers if possible.

Example:

4,2,7
"""

    response = client.responses.create(
        model=CHAT_MODEL,
        input=prompt,
    )

    ranking_text = (
        response.output_text.strip()
    )

    ranked_indices = []

    for item in ranking_text.split(
        ","
    ):

        item = item.strip()

        if not item.isdigit():
            continue

        index = (
            int(item) - 1
        )

        if (
            0 <= index < len(results)
            and index not in ranked_indices
        ):

            ranked_indices.append(
                index
            )

    # Fallback: preserve original order for any missing slots.
    if len(
        ranked_indices
    ) < top_k:

        for index in range(
            len(results)
        ):

            if index not in ranked_indices:

                ranked_indices.append(
                    index
                )

            if len(
                ranked_indices
            ) >= top_k:
                break

    return [
        results[index]
        for index in ranked_indices[
            :top_k
        ]
    ]


# --------------------------------------------------
# Retrieve + expand + rerank
# --------------------------------------------------

def retrieve_evidence(question):

    initial_results = search(
        question,
        top_k=RETRIEVAL_TOP_K,
    )

    expanded_results = (
        expand_with_neighbors(
            initial_results,
            neighbor_window=NEIGHBOR_WINDOW,
        )
    )

    print_candidates(
        expanded_results
    )

    reranked_results = (
        rerank_results(
            question,
            expanded_results,
            top_k=RERANK_TOP_K,
        )
    )

    print_reranked_results(
        reranked_results
    )

    return reranked_results


# --------------------------------------------------
# Answer generation
# --------------------------------------------------

ANSWER_INSTRUCTIONS = """
You are the PennCNB Knowledge Assistant.

You must answer questions using ONLY the information contained
in the provided PennCNB source passages.

Rules:

1. Do not use outside knowledge.

2. Do not invent, infer, or assume unsupported information.

3. Carefully inspect ALL provided passages before deciding that
   an answer is unavailable.

4. If at least one passage directly supports an answer, answer
   using that passage even if other passages are unrelated.

5. Answer the user's SPECIFIC intent.

6. Distinguish carefully between:

   - HOW: instructions or procedure.
   - WHEN: conditions or circumstances.
   - CAN / WHETHER: whether something is permitted or possible.
   - WHAT: definition, description, measurement, or fact.
   - WHO: a specifically supported person/team/role relationship.

7. If the user asks HOW to perform an action and a source
   contains procedural instructions, provide those instructions.

   Do not substitute reasons, eligibility criteria, background
   information, or general discussion for the requested procedure.

8. When multiple retrieved passages directly answer the question
   and provide complementary details, combine those details into
   one complete answer.

9. Do not ignore a directly relevant passage simply because
   another passage also answers part of the question.

10. For questions asking about recommendations, requirements,
    conditions, environments, procedures, or information to
    include/submit/provide, include the important directly
    supported details from all relevant retrieved passages.

11. Cite every source passage used to support the answer.

12. If none of the passages directly contain enough information
    to answer the question, respond exactly:

    "I could not find enough information to answer that
    question in the available PennCNB resources."

13. When refusing:
    - Do not add explanations.
    - Do not add citations.

14. When answering:
    - Cite only sources that directly support the answer.
    - Include the document name and page or page range.
    - Never cite a source simply because it was retrieved.

15. SOURCE NAME FIDELITY:

    Copy the document name EXACTLY as it appears in the retrieved
    source metadata.

    Do not shorten, rename, prettify, or reformat document names.

    Example:

    Administrator_Manual.pdf

    must remain:

    Administrator_Manual.pdf

    and must NOT become:

    Administrator Manual

16. RELATIONSHIP FIDELITY:

    When the user's question asks about a specific relationship
    such as who runs, owns, leads, manages, created, developed,
    operates, maintains, or is responsible for something, the
    source must explicitly support that requested relationship.

    Do not infer one relationship from another.

    Providing support does not prove ownership or leadership.
    Assigning administrator IDs does not prove who runs PennCNB.
    Configuring equipment does not prove who operates PennCNB.

    If the retrieved sources only provide related but different
    roles, use the standard refusal.

17. Do not infer values from table layout, neighboring rows,
    nearby numbers, headings, or apparent column alignment unless
    the source text explicitly connects the requested entity with
    the requested value.

18. Answer directly and concisely.
"""


STRICT_FALLBACK_INSTRUCTION = """
IMPORTANT STRUCTURED-FALLBACK RULE:

A structured PennCNB source already confirmed that the requested
entity exists, but the specific value requested by the user was
NOT listed in that structured source.

You may answer from the retrieved prose ONLY if a source passage
explicitly connects the exact entity asked about with the exact
requested value.

Do NOT infer the value from:

- nearby numbers
- adjacent table rows
- neighboring tests
- document layout
- column ordering
- headings
- surrounding values
- apparent table alignment
- another test's value

If no retrieved passage explicitly establishes that exact
entity-value relationship, use the standard refusal.
"""


def evidence_explicitly_supports_answer(
    question,
    results
):
    """
    Extra evidence-sufficiency gate used only when a structured
    source had a missing requested value.

    The verifier does NOT answer the question. It decides whether
    the retrieved prose explicitly establishes the requested
    entity-value relationship.
    """

    context = format_context(
        results
    )

    prompt = f"""
You are an evidence sufficiency verifier for a PennCNB assistant.

Do NOT answer the user's question.

Determine whether at least one retrieved passage EXPLICITLY states
the exact value requested for the exact entity in the question.

USER QUESTION:

{question}


RETRIEVED SOURCES:

{context}


STRICT RULES:

- Do not infer from nearby numbers.
- Do not infer from table row/column positioning.
- Do not transfer a value from another test or entity.
- Do not use background knowledge.
- The requested entity and requested value must be explicitly
  connected by the source text.

Return ONLY:

YES

or

NO
"""

    response = client.responses.create(
        model=CHAT_MODEL,
        input=prompt,
    )

    decision = (
        response.output_text
        .strip()
        .upper()
    )

    return decision == "YES"


def generate_answer(
    question,
    results,
    require_explicit_entity_value=False,
):
    """
    Generate an answer from already-retrieved evidence.
    """

    context = format_context(
        results
    )

    extra_instruction = ""

    if require_explicit_entity_value:

        extra_instruction = (
            STRICT_FALLBACK_INSTRUCTION
        )

    prompt = f"""
USER QUESTION:

{question}


RETRIEVED PENNCNB SOURCES:

{context}


{extra_instruction}

Using ONLY the retrieved PennCNB sources above,
answer the user's question.
"""

    response = client.responses.create(
        model=CHAT_MODEL,
        instructions=ANSWER_INSTRUCTIONS,
        input=prompt,
    )

    return (
        response.output_text.strip()
    )


# --------------------------------------------------
# Full answer pipeline
# --------------------------------------------------

def answer_question(question):

    catalog_attempt = (
        get_catalog_attempt(
            question
        )
    )

    # Structured answer succeeded.
    if (
        catalog_attempt[
            "answer"
        ]
        is not None
    ):

        return catalog_attempt[
            "answer"
        ]

    # Otherwise retrieve prose evidence.
    results = retrieve_evidence(
        question
    )

    require_explicit_entity_value = (
        catalog_attempt[
            "use_catalog"
        ]
        and catalog_attempt[
            "missing_requested_value"
        ]
    )

    if require_explicit_entity_value:

        explicit_support = (
            evidence_explicitly_supports_answer(
                question,
                results,
            )
        )

        if not explicit_support:
            return REFUSAL_TEXT

    return generate_answer(
        question,
        results,
        require_explicit_entity_value=(
            require_explicit_entity_value
        ),
    )


# --------------------------------------------------
# Interactive chatbot
# --------------------------------------------------

if __name__ == "__main__":

    print(
        "\nPennCNB Knowledge Assistant"
    )

    print(
        "Type 'quit' to exit.\n"
    )

    while True:

        question = input(
            "You: "
        ).strip()

        if question.lower() in {
            "quit",
            "exit",
            "q",
        }:
            break

        if not question:
            continue

        try:

            answer = answer_question(
                question
            )

            print(
                "\nCNB Assistant:"
            )

            print(
                answer
            )

            print()

        except Exception as error:

            print(
                "\nERROR:"
            )

            print(
                error
            )

            print()
