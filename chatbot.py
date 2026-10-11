import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from search import (
    search,
    expand_with_neighbors,
)

from catalog import tests

from catalog_answer import (
    get_catalog_attempt,
)

from catalog_router import (
    route_hybrid_question,
)

from query_planner import (
    route_multi_need_question,
)

from planned_answer import (
    answer_planned_question,
)

from evidence import (
    EvidenceBundle,
    rag_items_from_results,
)

from evidence_assessor import (
    assess_and_refine_evidence,
)

from hybrid_answer import (
    answer_hybrid_question,
)

from context_resolver import (
    contains_context_reference,
    resolve_question,
)

from session_state import (
    SessionState,
)

from conversation_shell import (
    get_conversation_shell_response,
)

from structured_router import (
    route_structured_question,
)

from structured_query import (
    execute_structured_query,
)

from structured_answer import (
    LEGACY_TEST_DATASET_ID,
    answer_structured_result,
)


RETRIEVAL_TOP_K = 10
RERANK_TOP_K = 4
NEIGHBOR_WINDOW = 2

# When a broad workflow is directly supported but appears to stop
# mid-procedure, inspect a small forward slice of the same source before
# launching another semantic search. This helps recover later manual steps
# that may not repeat the workflow name or the user's exact wording.
CONTINUITY_FORWARD_CHUNKS = 6
CONTINUITY_MAX_RESULTS = 12

CHAT_MODEL = "gpt-6-luna"

DEBUG = False

# One bounded repair attempt keeps the verifier useful without
# creating an open-ended generation loop.
MAX_RAG_REPAIR_ATTEMPTS = 1


REFUSAL_TEXT = (
    "I could not find enough information to answer that\n"
    "question in the available PennCNB resources."
)


CLARIFICATION_TEXT = (
    "I’m not sure which earlier test or test set you mean. "
    "Please name the test or tests you’re referring to."
)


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


TEST_NAMES = [
    row["test_name"]
    for row in tests
]


def get_page_display(result):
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
    similarity = result.get(
        "similarity"
    )

    hybrid_score = result.get(
        "hybrid_score"
    )

    retrieval_sources = result.get(
        "retrieval_sources",
        [],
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


def detect_test_names(text):
    """
    Detect canonical test names explicitly mentioned in text.
    Used only to maintain conversational entity state.
    """

    if not text:
        return []

    lower_text = text.lower()

    found = []

    for name in TEST_NAMES:
        if name.lower() in lower_text:
            found.append(name)

    return found


def get_result_test_names(
    catalog_attempt
):
    """
    Extract the test result set represented by a structured
    query without treating representative distinct metadata rows
    as a test result set.
    """

    result = catalog_attempt.get(
        "result"
    )

    if not result:
        return []

    return_fields = result.get(
        "return_fields",
        [],
    )

    distinct = result.get(
        "distinct",
        False,
    )

    if (
        distinct
        and return_fields
        and "test_name" not in return_fields
    ):
        return []

    names = []

    for record in result.get(
        "records",
        [],
    ):
        name = record.get(
            "test_name"
        )

        if (
            name
            and name not in names
        ):
            names.append(name)

    return names


def split_evidence_units(text):
    """
    Present retrieved PDF text as small sentence-like evidence units.

    This does not change retrieval or remove text. It only makes
    extraction boundaries visible to the answerer and verifier so a
    qualifier from one sentence is less likely to be attached to the
    next list item or instruction after PDF extraction has flattened
    the page.
    """

    if not text:
        return []

    normalized = re.sub(
        r"\s+",
        " ",
        str(text),
    ).strip()

    if not normalized:
        return []

    # Deliberately conservative: split only at ordinary sentence
    # endings followed by what looks like the beginning of a new
    # sentence. Every character remains represented in the context.
    units = re.split(
        r'(?<=[.!?])\s+(?=["“‘\'\(]*[A-Z0-9])',
        normalized,
    )

    return [
        unit.strip()
        for unit in units
        if unit.strip()
    ]


def format_context(results):
    context_blocks = []

    for i, result in enumerate(
        results,
        start=1,
    ):
        page_display = (
            get_page_display(result)
        )

        units = split_evidence_units(
            result.get(
                "text",
                "",
            )
        )

        if units:
            unit_text = "\n".join(
                f"[{i}.{j}] {unit}"
                for j, unit in enumerate(
                    units,
                    start=1,
                )
            )
        else:
            unit_text = "[no text]"

        block = (
            f"SOURCE {i}\n"
            f"Document: {result['source']}\n"
            f"Pages: {page_display}\n"
            f"Chunk: {result['chunk']}\n"
            "Evidence units:\n"
            f"{unit_text}"
        )

        context_blocks.append(
            block
        )

    return "\n\n".join(
        context_blocks
    )


def print_candidates(results):
    if not DEBUG:
        return

    print(
        "\nDEBUG - Candidates BEFORE reranking:"
    )

    for rank, result in enumerate(
        results,
        start=1,
    ):
        page_display = (
            get_page_display(result)
        )

        score_display = (
            get_score_display(result)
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
        start=1,
    ):
        page_display = (
            get_page_display(result)
        )

        score_display = (
            get_score_display(result)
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


def rerank_results(
    question,
    results,
    top_k=3,
):
    candidates = []

    for i, result in enumerate(
        results,
        start=1,
    ):
        page_display = (
            get_page_display(result)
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

10. Prefer a passage containing the actual answer over one that
    merely contains a matching heading or related terminology.

11. PROCESS-STAGE FIDELITY:

    Distinguish the exact stage or action the user asks about.
    For example:
    - save / store is not the same as upload
    - upload is not the same as download
    - register is not the same as administer
    - administer is not the same as score
    - score is not the same as interpret

    If the user asks how data are saved or stored, prioritize a
    passage that directly states where or how the data are stored.
    A later upload procedure may be complementary, but it must not
    outrank the direct storage statement merely because it has more
    procedural detail.

12. Preserve explicit conditions attached to the requested fact.
    For example, a statement about storage during offline use on a
    local laptop should be ranked as conditional evidence, not as a
    universal statement about all PennCNB administration.

13. NAMED SOURCE-CONCEPT FIDELITY:

    If the user's wording explicitly names a distinctive operation,
    feature, command, interface, workflow, or section term that also
    appears in the source, treat that exact named concept as an intent
    anchor. Prefer passages that define or give instructions for that
    same named concept.

    Do not replace it with a nearby or related operation merely because
    the related operation seems more likely to match the user's broader
    goal. A related operation may be useful as clarification, but it must
    not outrank the passage that directly defines or instructs the exact
    named concept the user used.

14. BROAD WORKFLOW COVERAGE:

    If the user asks generally how to use an interface, feature, workflow,
    or process, prefer a complementary set of passages covering distinct
    essential stages of that workflow rather than several passages that
    all describe only the beginning.

    Relevant stages may include:
    - how to access or start the workflow
    - the main action(s)
    - required user-entered information
    - required Edit / Save / Submit / Confirm actions
    - required completion or finalization steps

    Do not prioritize unrelated downstream procedures merely to increase
    coverage. Distinguish broad workflow questions from narrow procedural
    questions. For example, "How do I use X?" may require the essential
    workflow, while "How do I open X?" should prioritize only access
    instructions.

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

        index = int(item) - 1

        if (
            0 <= index < len(results)
            and index not in ranked_indices
        ):
            ranked_indices.append(
                index
            )

    if len(ranked_indices) < top_k:
        for index in range(
            len(results)
        ):
            if index not in ranked_indices:
                ranked_indices.append(
                    index
                )

            if len(ranked_indices) >= top_k:
                break

    return [
        results[index]
        for index in ranked_indices[:top_k]
    ]


_CONTINUITY_CORPUS = None
_CONTINUITY_POSITIONS = None


def _load_continuity_corpus():
    """
    Lazily load the already-generated chunk store so bounded workflow
    refinement can follow the physical document sequence. This does not
    alter ingestion or embeddings.
    """

    global _CONTINUITY_CORPUS
    global _CONTINUITY_POSITIONS

    if (
        _CONTINUITY_CORPUS is not None
        and _CONTINUITY_POSITIONS is not None
    ):
        return (
            _CONTINUITY_CORPUS,
            _CONTINUITY_POSITIONS,
        )

    try:
        import json

        with open(
            "processed_chunks.json",
            "r",
            encoding="utf-8",
        ) as file_handle:
            corpus = json.load(
                file_handle
            )
    except (
        OSError,
        ValueError,
        TypeError,
    ):
        corpus = []

    positions = {}

    for index, chunk in enumerate(
        corpus
    ):
        key = (
            chunk.get("source"),
            chunk.get("page_start"),
            chunk.get("page_end"),
            chunk.get("text"),
        )
        positions.setdefault(
            key,
            [],
        ).append(index)

    _CONTINUITY_CORPUS = corpus
    _CONTINUITY_POSITIONS = positions

    return corpus, positions


def expand_forward_continuity(
    anchor_items,
    forward_chunks=CONTINUITY_FORWARD_CHUNKS,
    max_results=CONTINUITY_MAX_RESULTS,
):
    """
    Return a bounded set of chunks that physically follow directly
    supporting evidence in the same source document.

    This is intentionally not another semantic search. The goal is to
    preserve document continuity for multi-page procedures whose later
    steps may omit the section name or other query terms.
    """

    corpus, positions = (
        _load_continuity_corpus()
    )

    if not corpus:
        return []

    results = []
    seen = set()

    for anchor in anchor_items:
        key = (
            anchor.source,
            anchor.page_start,
            anchor.page_end,
            anchor.text,
        )

        anchor_positions = (
            positions.get(key, [])
        )

        for anchor_index in anchor_positions:
            source = anchor.source

            for offset in range(
                1,
                forward_chunks + 1,
            ):
                candidate_index = (
                    anchor_index + offset
                )

                if candidate_index >= len(
                    corpus
                ):
                    break

                candidate = corpus[
                    candidate_index
                ]

                if candidate.get(
                    "source"
                ) != source:
                    break

                candidate_key = (
                    candidate.get("source"),
                    candidate.get("page_start"),
                    candidate.get("page_end"),
                    candidate.get("chunk"),
                    candidate.get("text"),
                )

                if candidate_key in seen:
                    continue

                seen.add(candidate_key)

                result = dict(
                    candidate
                )
                result["similarity"] = None
                result[
                    "retrieval_sources"
                ] = ["continuity"]
                results.append(result)

                if len(results) >= max_results:
                    return results

    return results


def retrieve_evidence(question):
    initial_results = search(
        question,
        top_k=RETRIEVAL_TOP_K,
    )

    expanded_results = (
        expand_with_neighbors(
            initial_results,
            neighbor_window=(
                NEIGHBOR_WINDOW
            ),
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

16. RELATIONSHIP FIDELITY:

    When the user's question asks about a specific relationship
    such as who runs, owns, leads, manages, created, developed,
    operates, maintains, or is responsible for something, the
    source must explicitly support that requested relationship.

    Do not infer one relationship from another.

17. Do not infer values from table layout, neighboring rows,
    nearby numbers, headings, or apparent column alignment unless
    the source text explicitly connects the requested entity with
    the requested value.

18. Conversation history is never factual evidence. If a
    conversational reference was resolved before retrieval, use
    the resolved entity names only to understand the question.
    Facts must still come from the provided PennCNB sources.

19. GRANULARITY FIDELITY:

    Preserve the level of the action or object named in the
    user's question.

    Distinguish among:
    - battery
    - session
    - test/task
    - trial

    Evidence that a battery or session can be reopened or resumed
    at the next task does NOT prove that an individual test can be
    paused in the middle and resumed later.

    Do not convert:
        "resume the battery/session"
    into:
        "pause or resume an individual test"

    If the exact level asked about is not directly supported,
    use the standard refusal.

20. CONDITION / SCOPE FIDELITY:

    Preserve important conditions attached to source statements.

    A procedure described specifically for local laptops,
    offline administration, remote administration, a particular
    interface, or another limited circumstance must not be
    generalized to every PennCNB administration.

    Example:
    If the source says data are stored locally DURING OFFLINE
    ADMINISTRATION ON LOCAL LAPTOPS, state that condition.
    Do not say that all PennCNB data are always stored locally.

21. ACTION / PROCESS-STAGE FIDELITY:

    Answer the specific process stage requested by the user before
    describing related upstream or downstream steps.

    Distinguish among actions such as:
    - save / store
    - upload
    - download
    - register
    - administer
    - score
    - interpret

    Do not substitute one stage for another.

    For example, if the user asks how data are saved and a source
    says that data are stored locally during offline administration
    on local laptops, state that storage fact first. You may then
    explain the later upload process if it is directly supported and
    useful.

22. EXTRACTION / SENTENCE FIDELITY:

    Retrieved PDF text can occasionally contain interrupted or
    garbled sentences because of page layout, hyperlinks, tables, or
    extraction order. Treat those passages conservatively.

    Do not attach an orphaned phrase to a nearby field, list item,
    person, or action unless the source text clearly establishes that
    relationship. Preserve only relationships that are explicit.

23. MINIMAL-SUFFICIENCY / RELEVANCE FIDELITY:

    Answer the question asked, using the minimum directly supported
    detail needed to answer it well.

    Do not append related procedures, fields, requirements, or
    troubleshooting details merely because they appear in a retrieved
    passage. This is especially important when those extra details
    come from interrupted or garbled PDF extraction.

    Example:
    - If the user asks who to contact for support, identify the
      supported contact method/team. Do not automatically append
      support-ticket fields unless the user asks what to include.

24. EVIDENCE-UNIT / MODIFIER FIDELITY:

    Retrieved passages are displayed as numbered evidence units to make
    sentence boundaries visible after PDF extraction. Adjacent evidence
    units are NOT automatically one instruction.

    A modifier or qualifier such as exactly, only, must, before, after,
    within a time limit, or under a condition may be applied to a field,
    list item, or action only when the source grammar clearly attaches
    that modifier to the same field, item, or action.

    Do not carry a qualifier from one evidence unit onto a neighboring
    field or instruction merely because they are close together.

25. PROCEDURAL CONSEQUENCE COMPLETENESS:

    For a HOW/procedure question, provide the directly supported action
    needed to perform the procedure. If the same directly relevant
    procedure also states a material immediate consequence, limitation,
    or irreversible outcome that changes what the user should understand
    about performing that action, include it concisely.

    Do not omit a material consequence merely to make the answer shorter,
    but do not append unrelated downstream details.

26. LINK / DESTINATION FIDELITY:

    Distinguish a direct URL for the destination the user requested from
    a general site URL that can be used to navigate to that destination.

    If the sources establish only a main site plus a menu/navigation path,
    say that no direct destination URL is established and then provide the
    supported navigation path. Do not label the main site itself as the
    direct destination link.

27. NAMED SOURCE-CONCEPT / OPERATION FIDELITY:

    If the user's wording explicitly names a distinctive operation,
    feature, command, interface, workflow, or section term that is also
    explicitly present in the retrieved PennCNB sources, preserve that
    named concept as the primary intent.

    If the source defines that named concept or gives steps for it, answer
    that definition/procedure directly. Do not silently substitute a
    neighboring concept just because it appears to better match the
    user's presumed broader goal.

    If the user's wording mixes the named operation with an inaccurate
    object or goal, clarify the terminology briefly while still answering
    the named operation. A related operation may be mentioned afterward
    when it prevents confusion and is directly supported.

    General pattern:
      exact named source concept -> answer that concept first -> then
      distinguish related concepts if useful.

28. WORKFLOW COMPLETENESS:

    When the user asks broadly how to use a named interface, feature,
    workflow, or process, provide the essential directly supported
    sequence needed to carry out that workflow from entry through its
    normal required completion point.

    Include required actions such as Edit, Save, Submit, Confirm, assigning
    a final status, or another explicit completion step when the source
    presents them as part of the same workflow.

    Do not stop merely because the answer has already described how to
    access or begin the workflow.

    Distinguish broad workflow questions from narrow procedural questions:
    - "How do I use X?" -> cover the essential workflow.
    - "How do I open X?" -> answer how to open it.
    - "How do I assign a status?" -> answer that specific operation.

    Do not reproduce every optional setting, example, or adjacent
    instruction. Include only essential steps belonging to the same
    workflow.

29. Answer directly and concisely.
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
    results,
):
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

    return (
        decision == "YES"
    )


def generate_answer(
    question,
    results,
    require_explicit_entity_value=False,
    repair_feedback=None,
    prior_answer=None,
):
    context = format_context(
        results
    )

    extra_instruction = ""

    if require_explicit_entity_value:
        extra_instruction = (
            STRICT_FALLBACK_INSTRUCTION
        )

    repair_instruction = ""

    if repair_feedback:
        repair_instruction = f"""
IMPORTANT ANSWER-REPAIR INSTRUCTION:

A grounding verifier found a problem in a previous draft.

PREVIOUS DRAFT:

{prior_answer or ""}

VERIFIER FEEDBACK:

{repair_feedback}

Write a corrected answer using ONLY the retrieved sources.
Do not defend the earlier draft. Fix the identified issue directly.
If the evidence cannot support a corrected answer, use the standard
refusal exactly.
"""

    prompt = f"""
USER QUESTION:

{question}


RETRIEVED PENNCB SOURCES:

{context}


{extra_instruction}

{repair_instruction}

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


def parse_verifier_response(text):
    """
    Parse the verifier's intentionally small text protocol.

    Expected forms:
        PASS\n<optional feedback>
        REVISE\n<feedback>
        REFUSE\n<feedback>

    Anything malformed is treated conservatively as REVISE.
    """

    raw = (
        text or ""
    ).strip()

    if not raw:
        return {
            "decision": "REVISE",
            "feedback": (
                "Verifier returned no decision. Re-check every claim "
                "against the retrieved evidence."
            ),
        }

    lines = raw.splitlines()

    decision = (
        lines[0]
        .strip()
        .upper()
    )

    if decision not in {
        "PASS",
        "REVISE",
        "REFUSE",
    }:
        decision = "REVISE"
        feedback = raw
    else:
        feedback = "\n".join(
            lines[1:]
        ).strip()

    return {
        "decision": decision,
        "feedback": feedback,
    }


def verify_rag_answer(
    question,
    answer,
    results,
):
    """
    General semantic grounding check for prose RAG answers.

    This verifier is deliberately different from the narrow
    structured-value verifier above. It checks the completed draft
    against the user's exact intent and the retrieved evidence.
    """

    context = format_context(
        results
    )

    prompt = f"""
You are the final grounding verifier for a PennCNB knowledge
assistant.

Do NOT answer the user's question yourself.

Evaluate whether the DRAFT ANSWER is fully supported by the RETRIEVED
SOURCES and actually answers the USER QUESTION at the same semantic
level.

USER QUESTION:

{question}


DRAFT ANSWER:

{answer}


RETRIEVED SOURCES:

{context}


VERIFICATION RULES:

1. Every factual claim in the draft must be directly supported by the
   retrieved PennCNB sources. Do not use outside knowledge.

2. RELATIONSHIP FIDELITY:
   A passage about administering a PennCNB session does not establish
   who runs, owns, leads, manages, develops, operates, or maintains
   PennCNB. The exact relationship asked by the user must be explicit.

3. GRANULARITY FIDELITY:
   Do not treat evidence about a battery/session as evidence about an
   individual test/task or trial unless the source explicitly does so.

4. PROCESS-STAGE FIDELITY:
   save/store, upload, download, register, administer, score, and
   interpret are different actions. The draft must directly answer the
   action the user asked about.

5. CONDITION FIDELITY:
   Conditions such as local-laptop use, offline administration, remote
   administration, or a particular interface must be preserved.

6. LIST / REQUIREMENT COMPLETENESS:
   If the user asks what information, fields, requirements, or items
   should be included/provided/submitted, and the directly relevant
   evidence clearly enumerates multiple required items, the draft must
   preserve all clearly stated items. Missing a clearly stated item is
   a revision error.

7. EXTRACTION FIDELITY:
   PDF text may be garbled or interrupted. Do not allow the draft to
   attach orphaned extraction fragments to neighboring fields or list
   items unless that relationship is clearly stated in the source.

8. MINIMAL-SUFFICIENCY / RELEVANCE FIDELITY:
   The draft should answer the user's exact question without adding
   unrelated or merely adjacent procedures, fields, requirements, or
   troubleshooting details.

   If the user's question is already fully answered by a simpler
   directly supported statement, extra claims should be removed when
   they are unnecessary, weakly related, or derived from garbled text.

   Example: a question asking who to contact for support does not need
   support-ticket field requirements unless the user asks what to
   include in the ticket.

9. PROCEDURAL CONSEQUENCE COMPLETENESS:
   For HOW/procedure questions, check the directly relevant procedure
   evidence for material immediate consequences, limitations, or
   irreversible outcomes. If such a consequence changes what performing
   the action means and the draft omits it, return REVISE. Do not require
   unrelated downstream details.

10. MODIFIER ATTACHMENT:
    A qualifier such as exactly, only, must, timing, or another condition
    is supported only if the source grammar clearly attaches it to the
    same field, list item, or action. Adjacency across evidence-unit
    boundaries is not enough. If the draft transfers a qualifier from a
    neighboring instruction, return REVISE and instruct the answerer to
    remove that qualifier.

11. LINK / DESTINATION FIDELITY:
    A general website URL is not automatically a direct link to a
    requested support page, team, form, or other destination. If the
    evidence provides a main site and a navigation item but no direct
    destination URL, the draft may give the main site plus navigation,
    but it must not describe the main-site URL as the direct destination
    link.

12. NAMED SOURCE-CONCEPT / OPERATION FIDELITY:
    If the user explicitly names a distinctive source-defined operation,
    feature, command, interface, workflow, or section term, verify that
    the draft answers that same concept when the retrieved evidence
    defines it or provides its procedure.

    Do not PASS a draft that replaces the named concept with a different
    nearby operation based on a guess about what the user probably meant.
    It is acceptable to clarify a terminology mismatch and then mention a
    related operation, but the named source concept must be answered first.

13. WORKFLOW ENDPOINT COMPLETENESS:
    If the user asks broadly how to use a feature, interface, workflow,
    or process, explicitly scan ALL retrieved evidence for essential
    stages needed to carry out that workflow through its normal required
    completion point.

    Do not PASS a draft that explains only how to access, begin, monitor,
    or navigate the workflow when the retrieved evidence also contains a
    required later action needed to complete it, such as Edit, Save,
    Submit, Confirm, assigning a final status, or another explicit
    completion/finalization step.

    If the refined evidence contains a later required completion action
    that the draft omits, return REVISE and name the missing stage in the
    feedback so the bounded repair can add it.

    Distinguish broad workflow questions from narrow procedural questions.
    For example:
    - "How do I use X?" may require the essential workflow.
    - "How do I open X?" should only require access instructions.
    - "How do I assign a status?" should only require that specific action.

    Do not require optional settings, examples, or every detail in the
    source. Require only essential actions that belong to the same workflow.

14. A concise answer does not need to repeat every irrelevant detail.
    Do not demand unnecessary completeness.

15. If the draft is already the standard refusal, mark PASS unless the
    retrieved sources actually contain a direct answer to the user's
    exact question.

Choose exactly one decision:

PASS
- The draft is supported, faithful, and sufficiently answers the exact
  question.

REVISE
- The retrieved evidence can support an answer, but the draft is
  incomplete, overbroad, misrelated, or contains a fixable unsupported
  claim.

REFUSE
- The retrieved evidence does not directly support the exact fact,
  relationship, granularity, or action requested by the user. A safe
  corrected answer cannot be produced from these sources.

Return exactly this format:

PASS
<brief feedback>

or

REVISE
<brief, specific correction instruction>

or

REFUSE
<brief reason>
"""

    response = client.responses.create(
        model=CHAT_MODEL,
        input=prompt,
    )

    return parse_verifier_response(
        response.output_text
    )


def generate_verified_answer(
    question,
    results,
    require_explicit_entity_value=False,
):
    """
    Generate a RAG answer, verify it against the evidence, and allow
    one bounded repair attempt.

    Returns:
        (final_answer, verification_trace)
    """

    draft = generate_answer(
        question,
        results,
        require_explicit_entity_value=(
            require_explicit_entity_value
        ),
    )

    trace = {
        "initial_answer": draft,
        "checks": [],
        "repair_attempted": False,
    }

    first_check = verify_rag_answer(
        question,
        draft,
        results,
    )

    trace[
        "checks"
    ].append(
        first_check
    )

    if first_check[
        "decision"
    ] == "PASS":
        trace[
            "final_decision"
        ] = "PASS"
        return (
            draft,
            trace,
        )

    if first_check[
        "decision"
    ] == "REFUSE":
        trace[
            "final_decision"
        ] = "REFUSE"
        return (
            REFUSAL_TEXT,
            trace,
        )

    current_answer = draft

    for _ in range(
        MAX_RAG_REPAIR_ATTEMPTS
    ):
        trace[
            "repair_attempted"
        ] = True

        repaired = generate_answer(
            question,
            results,
            require_explicit_entity_value=(
                require_explicit_entity_value
            ),
            repair_feedback=(
                first_check[
                    "feedback"
                ]
            ),
            prior_answer=(
                current_answer
            ),
        )

        trace[
            "repaired_answer"
        ] = repaired

        second_check = verify_rag_answer(
            question,
            repaired,
            results,
        )

        trace[
            "checks"
        ].append(
            second_check
        )

        if second_check[
            "decision"
        ] == "PASS":
            trace[
                "final_decision"
            ] = "PASS_AFTER_REPAIR"
            return (
                repaired,
                trace,
            )

        # A second REVISE is treated conservatively as insufficiently
        # grounded rather than entering an open-ended repair loop.
        trace[
            "final_decision"
        ] = "REFUSE_AFTER_REPAIR"

        return (
            REFUSAL_TEXT,
            trace,
        )

    trace[
        "final_decision"
    ] = "REFUSE"

    return (
        REFUSAL_TEXT,
        trace,
    )


def answer_conversation_meta(
    question,
    session_state,
):
    """
    Answer a question about what the immediately preceding turn was
    discussing. Conversation history is the only evidence here; this
    route must not introduce new PennCNB facts.
    """

    if (
        session_state is None
        or not session_state.has_history()
    ):
        return (
            "I don't have an earlier answer "
            "to compare that with."
        )

    previous_turns = (
        session_state.recent_turns(
            limit=1
        )
    )

    if not previous_turns:
        return (
            "I don't have an earlier answer "
            "to compare that with."
        )

    previous_turn = previous_turns[0]

    prompt = f"""
You answer questions about the immediately preceding conversation
turn for the PennCNB Knowledge Assistant.

Do NOT answer from PennCNB documentation or outside knowledge.
Your only evidence is the previous completed conversation turn below.

PREVIOUS USER QUESTION:
{previous_turn.user_question}

PREVIOUS RESOLVED QUESTION:
{previous_turn.resolved_question}

PREVIOUS ASSISTANT ANSWER:
{previous_turn.assistant_answer}

PREVIOUS ROUTE:
{previous_turn.route}

CURRENT USER QUESTION:
{question}

RULES:

1. Determine what the immediately previous assistant answer was actually
   discussing.

2. If the user asks whether the previous answer was about a named subject,
   answer yes or no based on the previous turn itself.

3. Do not assume that an older conversation topic remained active if the
   immediately previous turn clearly moved to another topic.

4. If the previous answer was about a different named feature, interface,
   workflow, or subject, briefly identify that subject.

5. Do not introduce new PennCNB facts, procedures, or source claims.

6. Answer directly and concisely.
"""

    response = client.responses.create(
        model=CHAT_MODEL,
        input=prompt,
    )

    return (
        response.output_text.strip()
    )


def build_simple_rag_plan(question):
    """
    Represent an ordinary single-turn RAG question as one explicit
    evidence need so it can use the same pre-generation sufficiency
    and bounded-retrieval-refinement layer as planned questions.

    This is intentionally generic: it does not encode PennCNB section
    names or phrase-specific workflow rules.
    """

    return {
        "use_plan": True,
        "primary_result_step_id": None,
        "steps": [
            {
                "id": "R1",
                "type": "rag",
                "purpose": question,
                "use_conversation_scope": False,
                "rag_request": {
                    "target_mode": "global",
                    "source_step_id": None,
                    "test_names": [],
                    "question_template": question,
                },
            }
        ],
    }


def answer_simple_rag_with_evidence_pipeline(question):
    """
    Run an ordinary RAG question through the evidence-sufficiency
    layer before generation. If the initial evidence is incomplete but
    a focused same-corpus search is likely to help, the assessor may
    request one bounded retry. The final answer is then generated and
    grounded against the refined evidence set.
    """

    initial_results = retrieve_evidence(
        question
    )

    plan = build_simple_rag_plan(
        question
    )

    bundle = EvidenceBundle(
        question=question,
    )

    bundle.extend(
        rag_items_from_results(
            initial_results,
            start_index=1,
            entity=None,
            need_id="R1",
            purpose=question,
            prefix="R",
        )
    )

    bundle.step_summaries.append(
        {
            "step_id": "R1",
            "step_type": "rag",
            "purpose": question,
            "target_mode": "global",
            "target_entities": [],
            "questions": [question],
        }
    )

    execution = {
        "bundle": bundle,
        "structured_results": {},
        "raw_rag_results": list(
            initial_results
        ),
        "rag_targets_by_step": {
            "R1": [
                {
                    "entity": None,
                    "question": question,
                }
            ]
        },
        "primary_result_test_names": [],
    }

    assessment_trace = (
        assess_and_refine_evidence(
            question,
            plan,
            execution,
            retrieve_evidence,
            continuity_fn=(
                expand_forward_continuity
            ),
        )
    )

    final_assessment = (
        assessment_trace["final"]
    )

    answerable_units = [
        unit
        for unit in final_assessment.get(
            "units",
            [],
        )
        if unit.get(
            "answerable",
            False,
        )
    ]

    refined_results = execution[
        "raw_rag_results"
    ]

    if not answerable_units:
        verification_trace = {
            "initial_answer": None,
            "checks": [],
            "repair_attempted": False,
            "final_decision": (
                "REFUSE_PRE_GENERATION_INSUFFICIENT"
            ),
            "evidence_assessment": (
                assessment_trace
            ),
        }

        return {
            "answer": REFUSAL_TEXT,
            "evidence": refined_results,
            "evidence_assessment": (
                assessment_trace
            ),
            "answer_verification": (
                verification_trace
            ),
            "simple_rag_plan": plan,
        }

    (
        answer,
        verification_trace,
    ) = generate_verified_answer(
        question,
        refined_results,
    )

    verification_trace[
        "evidence_assessment"
    ] = assessment_trace

    return {
        "answer": answer,
        "evidence": refined_results,
        "evidence_assessment": (
            assessment_trace
        ),
        "answer_verification": (
            verification_trace
        ),
        "simple_rag_plan": plan,
    }


def process_question(
    question,
    session_state=None,
):
    """
    Full context-aware question pipeline.

    Returns both the answer and a trace so the conversation
    evaluator can inspect context resolution and routing.
    """

    # Conversation-shell messages are interface conversation, not knowledge
    # questions. Handle them before context resolution/retrieval and do not add
    # them to SessionState, so greetings/thanks do not replace the most recent
    # PennCNB topic used for later follow-up resolution.
    shell_result = get_conversation_shell_response(
        question
    )

    if shell_result is not None:
        return {
            "answer": shell_result["answer"],
            "route": shell_result["route"],
            "conversation_intent": shell_result["intent"],
            "resolved_question": question,
            "scope_test_names": [],
            "result_test_names": [],
            "context_resolution": None,
            "catalog_attempt": None,
            "planner_plan": None,
            "planned_result": None,
            "simple_rag_plan": None,
            "evidence": [],
            "evidence_assessment": None,
            "answer_verification": None,
            "hybrid_plan": None,
            "hybrid_result": None,
        }

    resolution = {
        "needs_context": False,
        "can_resolve": True,
        "resolved_question": question,
        "scope_test_names": [],
        "conversation_meta": False,
    }

    if session_state is not None:
        if session_state.has_history():
            resolution = resolve_question(
                question,
                session_state,
            )

        elif contains_context_reference(
            question
        ):
            resolution = {
                "needs_context": True,
                "can_resolve": False,
                "resolved_question": question,
                "scope_test_names": [],
                "conversation_meta": False,
            }

    if not resolution[
        "can_resolve"
    ]:
        return {
            "answer": CLARIFICATION_TEXT,
            "route": "clarification",
            "conversation_intent": None,
            "resolved_question": question,
            "scope_test_names": [],
            "result_test_names": [],
            "context_resolution": (
                resolution
            ),
            "catalog_attempt": None,
            "evidence": [],
            "answer_verification": None,
            "planner_plan": None,
            "planned_result": None,
            "hybrid_plan": None,
            "hybrid_result": None,
        }

    resolved_question = resolution[
        "resolved_question"
    ]

    scope_test_names = resolution[
        "scope_test_names"
    ]

    if resolution.get(
        "conversation_meta",
        False,
    ):
        answer = answer_conversation_meta(
            question,
            session_state,
        )

        route = "conversation_context"
        result_test_names = []

        if session_state is not None:
            session_state.add_turn(
                user_question=question,
                resolved_question=(
                    resolved_question
                ),
                assistant_answer=answer,
                route=route,
                result_test_names=[],
            )

        return {
            "answer": answer,
            "route": route,
            "conversation_intent": None,
            "resolved_question": (
                resolved_question
            ),
            "scope_test_names": [],
            "result_test_names": [],
            "context_resolution": (
                resolution
            ),
            "catalog_attempt": None,
            "planner_plan": None,
            "planned_result": None,
            "evidence": [],
            "answer_verification": None,
            "hybrid_plan": None,
            "hybrid_result": None,
        }

    # Phase 8.2 dynamic structured-data path. The historical Explore Tests
    # catalog remains on its existing, heavily regression-tested route. New
    # CSV/XLSX/JSON datasets are discovered from the structured manifest and
    # queried deterministically without hardcoding their field names here.
    dynamic_structured_route = route_structured_question(
        resolved_question,
        exclude_dataset_ids={LEGACY_TEST_DATASET_ID},
    )

    if dynamic_structured_route.get("use_structured"):
        dynamic_structured_result = execute_structured_query(
            dynamic_structured_route["query"]
        )
        answer = answer_structured_result(
            resolved_question,
            dynamic_structured_result,
        )
        route = "structured_dynamic"

        result_test_names = []
        for record in dynamic_structured_result.get("projected_records", []):
            name = record.get("test_name")
            if isinstance(name, str) and name in TEST_NAMES and name not in result_test_names:
                result_test_names.append(name)

        if session_state is not None:
            session_state.add_turn(
                user_question=question,
                resolved_question=resolved_question,
                assistant_answer=answer,
                route=route,
                result_test_names=result_test_names,
            )

        return {
            "answer": answer,
            "route": route,
            "conversation_intent": None,
            "resolved_question": resolved_question,
            "scope_test_names": scope_test_names,
            "result_test_names": result_test_names,
            "context_resolution": resolution,
            "catalog_attempt": None,
            "planner_plan": None,
            "planned_result": None,
            "simple_rag_plan": None,
            "evidence": [],
            "evidence_assessment": None,
            "answer_verification": None,
            "hybrid_plan": None,
            "hybrid_result": None,
            "dynamic_structured_route": dynamic_structured_route,
            "dynamic_structured_result": dynamic_structured_result,
        }

    planner_plan = route_multi_need_question(
        resolved_question,
        scope_test_names=(
            scope_test_names
        ),
    )

    planned_result = None
    catalog_attempt = None
    evidence = []
    evidence_assessment = None
    answer_verification = None
    simple_rag_plan = None
    hybrid_plan = None
    hybrid_result = None

    if planner_plan.get(
        "use_plan"
    ):
        planned_result = answer_planned_question(
            resolved_question,
            planner_plan,
            retrieve_fn=(
                retrieve_evidence
            ),
            scope_test_names=(
                scope_test_names
            ),
        )

        answer = planned_result[
            "answer"
        ]
        route = planned_result[
            "route"
        ]
        evidence = planned_result[
            "rag_evidence"
        ]
        answer_verification = planned_result[
            "answer_verification"
        ]
        evidence_assessment = planned_result.get(
            "evidence_assessment"
        )
        result_test_names = list(
            planned_result[
                "primary_result_test_names"
            ]
        )

    else:
        catalog_attempt = get_catalog_attempt(
            resolved_question,
            scope_test_names=(
                scope_test_names
            ),
        )

        if (
            catalog_attempt[
                "answer"
            ]
            is not None
        ):
            answer = catalog_attempt[
                "answer"
            ]

            route = "structured"

            result_test_names = (
                get_result_test_names(
                    catalog_attempt
                )
            )

        else:
            # If the structured-only router could not answer the complete
            # question, retain the v5 hybrid router as a backward-compatible
            # fallback. The top-level planner handles decomposed questions
            # first; this path still catches a mixed question if the planner
            # conservatively declines it.
            #
            # We skip this for a known structured value that is simply
            # missing, because the existing structured_to_rag fallback has
            # stricter entity-value protections for that case.
            if not catalog_attempt[
                "use_catalog"
            ]:
                hybrid_plan = (
                    route_hybrid_question(
                        resolved_question,
                        scope_test_names=(
                            scope_test_names
                        ),
                    )
                )

            if (
                hybrid_plan
                and hybrid_plan.get(
                    "use_hybrid"
                )
            ):
                hybrid_result = (
                    answer_hybrid_question(
                        resolved_question,
                        hybrid_plan,
                        retrieve_fn=(
                            retrieve_evidence
                        ),
                        scope_test_names=(
                            scope_test_names
                        ),
                    )
                )

                answer = hybrid_result[
                    "answer"
                ]
                route = "hybrid"
                evidence = hybrid_result[
                    "rag_evidence"
                ]
                answer_verification = (
                    hybrid_result[
                        "answer_verification"
                    ]
                )
                evidence_assessment = (
                    hybrid_result.get(
                        "evidence_assessment"
                    )
                )
                result_test_names = list(
                    hybrid_result[
                        "selected_test_names"
                    ]
                )

            else:
                require_explicit = (
                    catalog_attempt[
                        "use_catalog"
                    ]
                    and catalog_attempt[
                        "missing_requested_value"
                    ]
                )

                if require_explicit:
                    # Keep the existing strict entity-value fallback for
                    # structured fields whose authoritative value is missing.
                    # This path intentionally remains separate from ordinary
                    # prose RAG so prose cannot overwrite structured authority.
                    evidence = retrieve_evidence(
                        resolved_question
                    )

                    explicit_support = (
                        evidence_explicitly_supports_answer(
                            resolved_question,
                            evidence,
                        )
                    )

                    if not explicit_support:
                        answer = REFUSAL_TEXT
                        answer_verification = {
                            "final_decision": (
                                "REFUSE_STRUCTURED_VALUE_PRECHECK"
                            ),
                            "checks": [],
                            "repair_attempted": False,
                        }
                    else:
                        (
                            answer,
                            answer_verification,
                        ) = generate_verified_answer(
                            resolved_question,
                            evidence,
                            require_explicit_entity_value=True,
                        )

                    route = "structured_to_rag"

                else:
                    # Ordinary one-step prose RAG now uses the same
                    # pre-generation evidence-sufficiency and one-retry
                    # refinement layer as planned questions. This closes the
                    # architecture gap where relevant but incomplete evidence
                    # could previously go straight to generation.
                    simple_rag_result = (
                        answer_simple_rag_with_evidence_pipeline(
                            resolved_question
                        )
                    )

                    answer = simple_rag_result[
                        "answer"
                    ]
                    evidence = simple_rag_result[
                        "evidence"
                    ]
                    evidence_assessment = (
                        simple_rag_result[
                            "evidence_assessment"
                        ]
                    )
                    answer_verification = (
                        simple_rag_result[
                            "answer_verification"
                        ]
                    )
                    simple_rag_plan = (
                        simple_rag_result[
                            "simple_rag_plan"
                        ]
                    )

                    route = "rag"

                result_test_names = list(
                    scope_test_names
                )

                if not result_test_names:
                    result_test_names = (
                        detect_test_names(
                            resolved_question
                        )
                    )

                if not result_test_names:
                    result_test_names = (
                        detect_test_names(
                            answer
                        )
                    )

    if session_state is not None:
        session_state.add_turn(
            user_question=question,
            resolved_question=(
                resolved_question
            ),
            assistant_answer=answer,
            route=route,
            result_test_names=(
                result_test_names
            ),
        )

    return {
        "answer": answer,
        "route": route,
        "conversation_intent": None,
        "resolved_question": (
            resolved_question
        ),
        "scope_test_names": (
            scope_test_names
        ),
        "result_test_names": (
            result_test_names
        ),
        "context_resolution": (
            resolution
        ),
        "catalog_attempt": (
            catalog_attempt
        ),
        "planner_plan": planner_plan,
        "planned_result": planned_result,
        "simple_rag_plan": simple_rag_plan,
        "evidence": evidence,
        "evidence_assessment": (
            evidence_assessment
        ),
        "answer_verification": (
            answer_verification
        ),
        "hybrid_plan": hybrid_plan,
        "hybrid_result": hybrid_result,
    }


def answer_question(
    question,
    session_state=None,
):
    """
    Backward-compatible public answer function.

    Existing single-turn code can keep calling:
        answer_question(question)

    Session context is enabled only when a SessionState object is
    supplied.
    """

    return process_question(
        question,
        session_state=(
            session_state
        ),
    )[
        "answer"
    ]


if __name__ == "__main__":

    session = SessionState()

    print(
        "\nPennCNB Knowledge Assistant"
    )

    print(
        "Type 'quit' to exit."
    )

    print(
        "Type '/reset' to clear conversation context.\n"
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

        if question.lower() == "/reset":
            session.clear()

            print(
                "\nCNB Assistant:"
            )

            print(
                "Conversation context cleared.\n"
            )

            continue

        if not question:
            continue

        try:
            trace = process_question(
                question,
                session_state=session,
            )

            print(
                "\nCNB Assistant:"
            )

            print(
                trace[
                    "answer"
                ]
            )

            if DEBUG:
                print(
                    "\nDEBUG - Context resolution:"
                )

                print(
                    trace[
                        "context_resolution"
                    ]
                )

                print(
                    "DEBUG - Resolved question:"
                )

                print(
                    trace[
                        "resolved_question"
                    ]
                )

                print(
                    "DEBUG - Scope:"
                )

                print(
                    trace[
                        "scope_test_names"
                    ]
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
