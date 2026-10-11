import os

from dotenv import load_dotenv
from openai import OpenAI

from catalog import execute_catalog_query
from evidence import (
    EvidenceBundle,
    rag_items_from_results,
    structured_items_from_records,
)


HYBRID_MODEL = "gpt-6-luna"
MAX_HYBRID_REPAIR_ATTEMPTS = 1

REFUSAL_TEXT = (
    "I could not find enough information to answer that\n"
    "question in the available PennCNB resources."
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


HYBRID_ANSWER_INSTRUCTIONS = """
You are the PennCNB Knowledge Assistant.

You are answering a HYBRID question using two authoritative evidence
sources at once:

1. STRUCTURED catalog evidence.
2. Retrieved prose evidence from approved PennCNB documents.

Rules:

1. Use ONLY the provided evidence. Do not use outside knowledge.

2. STRUCTURED SET AUTHORITY:
   The structured result set is authoritative for which tests satisfy
   structured filters such as domain, subdomain, duration thresholds,
   missing values, sorting, or other catalog conditions.

   Prose retrieval must NEVER add another test to that qualifying set.

3. STRUCTURED FIELD AUTHORITY:
   For test_name, domain, subdomain, and duration_minutes, preserve the
   structured values exactly.

4. PROSE ENRICHMENT:
   Retrieved prose may explain what a selected test measures, how it
   works, what participants do, stimuli, scoring, procedures, support,
   training, or workflows when directly supported.

5. ENTITY FIDELITY:
   Do not transfer prose about one test to another test.

6. MISSING-VALUE FIDELITY:
   If structured evidence marks a field as NOT LISTED, do not infer a
   value from nearby numbers, table layout, neighboring rows, headings,
   or another test.

   A prose passage may supply that value only if it explicitly connects
   the exact entity to the exact value.

7. PARTIAL SUPPORT:
   A hybrid question may contain multiple parts. If one part is
   supported and another is not, answer the supported part and clearly
   say that the unsupported part cannot be established from the
   available PennCNB resources. Do not invent the missing part.

8. GRANULARITY, RELATIONSHIP, CONDITION, AND PROCESS-STAGE FIDELITY:
   Preserve the exact relationship, object level, condition, and action
   requested by the user.

9. RESULT-SET FIDELITY:
   If the user asks what EACH selected test measures or involves,
   describe only the tests in the authoritative structured result set.

10. Cite every factual statement with the exact source document name
    and page or page range shown in the evidence.

11. Do not cite an evidence item merely because it was retrieved.

12. Answer directly and concisely.
"""


def get_selected_test_names(result):
    names = []

    for record in result.get(
        "records",
        [],
    ):
        name = record.get("test_name")

        if name and name not in names:
            names.append(name)

    return names


def build_rag_targets(
    rag_request,
    selected_test_names,
):
    mode = rag_request[
        "target_mode"
    ]
    template = rag_request[
        "question_template"
    ]

    if mode == "catalog_results":
        names = list(
            selected_test_names
        )

        return [
            {
                "entity": name,
                "question": template.replace(
                    "{test_name}",
                    name,
                ),
            }
            for name in names
        ]

    if mode == "named_tests":
        return [
            {
                "entity": name,
                "question": template.replace(
                    "{test_name}",
                    name,
                ),
            }
            for name in rag_request[
                "test_names"
            ]
        ]

    return [
        {
            "entity": None,
            "question": template,
        }
    ]


def collect_hybrid_evidence(
    question,
    catalog_result,
    rag_request,
    retrieve_fn,
):
    selected_test_names = (
        get_selected_test_names(
            catalog_result
        )
    )

    bundle = EvidenceBundle(
        question=question,
        selected_test_names=(
            selected_test_names
        ),
    )

    bundle.extend(
        structured_items_from_records(
            catalog_result.get(
                "records",
                [],
            )
        )
    )

    raw_rag_results = []
    seen_rag = set()
    rag_index = 1

    targets = build_rag_targets(
        rag_request,
        selected_test_names,
    )

    for target in targets:
        results = retrieve_fn(
            target["question"]
        )

        unique_results = []

        for result in results:
            key = (
                target["entity"],
                result.get("source"),
                result.get("page_start"),
                result.get("page_end"),
                result.get("chunk"),
            )

            if key in seen_rag:
                continue

            seen_rag.add(key)
            unique_results.append(result)
            raw_rag_results.append(result)

        new_items = rag_items_from_results(
            unique_results,
            start_index=rag_index,
            entity=target["entity"],
        )

        rag_index += len(new_items)
        bundle.extend(new_items)

    return (
        bundle,
        raw_rag_results,
        targets,
    )


def generate_hybrid_answer(
    question,
    bundle,
    rag_request,
    repair_feedback=None,
    prior_answer=None,
):
    evidence_text = (
        bundle.format_for_prompt()
    )

    repair_instruction = ""

    if repair_feedback:
        repair_instruction = f"""
A grounding verifier found a problem in a previous draft.

PREVIOUS DRAFT:

{prior_answer or ""}

VERIFIER FEEDBACK:

{repair_feedback}

Write a corrected answer using ONLY the evidence below. If a portion
of the user's question is unsupported, say so for that portion rather
than inventing an answer.
"""

    prompt = f"""
USER QUESTION:

{question}

HYBRID RAG REQUEST PLAN:

Target mode: {rag_request['target_mode']}
Question template: {rag_request['question_template']}
Named targets: {rag_request.get('test_names', [])}

{evidence_text}

{repair_instruction}

Answer the user's complete question using the structured and prose
evidence together.
"""

    response = client.responses.create(
        model=HYBRID_MODEL,
        instructions=(
            HYBRID_ANSWER_INSTRUCTIONS
        ),
        input=prompt,
    )

    return response.output_text.strip()


def parse_verifier_response(text):
    raw = (text or "").strip()

    if not raw:
        return {
            "decision": "REVISE",
            "feedback": (
                "No verifier decision was returned. "
                "Re-check all hybrid claims."
            ),
        }

    lines = raw.splitlines()
    decision = lines[0].strip().upper()

    if decision not in {
        "PASS",
        "REVISE",
        "REFUSE",
    }:
        return {
            "decision": "REVISE",
            "feedback": raw,
        }

    return {
        "decision": decision,
        "feedback": "\n".join(
            lines[1:]
        ).strip(),
    }


def verify_hybrid_answer(
    question,
    answer,
    bundle,
    rag_request,
):
    evidence_text = (
        bundle.format_for_prompt()
    )

    prompt = f"""
You are the final grounding verifier for a PennCNB HYBRID answer.

Do NOT answer the user's question yourself.

USER QUESTION:

{question}

DRAFT ANSWER:

{answer}

HYBRID PLAN:

Target mode: {rag_request['target_mode']}
Question template: {rag_request['question_template']}
Named targets: {rag_request.get('test_names', [])}

{evidence_text}

VERIFICATION RULES:

1. Every factual claim must be supported by the provided evidence.

2. The AUTHORITATIVE STRUCTURED RESULT SET alone determines which
   tests satisfy the structured filters. The draft must not present an
   unselected test as satisfying those filters.

3. Structured values for test name, domain, subdomain, and duration
   must not be contradicted or replaced by prose inference.

4. Prose claims must stay attached to the correct entity.

5. If a structured value is NOT LISTED, the draft must not supply a
   value from nearby numbers, table layout, neighboring rows, headings,
   or another entity. A value is allowed only if prose evidence
   explicitly states the exact entity-value relationship.

6. If the prose request applies to catalog_results, the answer should
   address the selected tests and must not silently substitute other
   tests.

7. If part of the question is unsupported, it is acceptable to answer
   the supported part and state that the unsupported part cannot be
   established. Do not require a total refusal when partial support is
   possible.

8. Preserve relationship, granularity, condition, and process-stage
   fidelity.

9. Citations must use only document names and pages represented in the
   evidence.

Choose exactly one:

PASS
- The draft is fully grounded and answers the supported parts of the
  hybrid question faithfully.

REVISE
- The evidence can support a better answer, but the draft has a
  fixable omission, entity leak, structured/prose conflict, unsupported
  inference, or citation problem.

REFUSE
- The evidence cannot support any meaningful part of the requested
  answer safely.

Return exactly:

PASS
<brief feedback>

or

REVISE
<brief correction instruction>

or

REFUSE
<brief reason>
"""

    response = client.responses.create(
        model=HYBRID_MODEL,
        input=prompt,
    )

    return parse_verifier_response(
        response.output_text
    )


def answer_hybrid_question(
    question,
    hybrid_plan,
    retrieve_fn,
    scope_test_names=None,
):
    """
    Execute the structured phase first, use that result to constrain
    prose retrieval, then generate and verify one combined answer.
    """

    query = dict(
        hybrid_plan["query"]
    )

    if scope_test_names:
        query["scope_test_names"] = list(
            scope_test_names
        )

    catalog_result = (
        execute_catalog_query(
            query
        )
    )

    rag_request = hybrid_plan[
        "rag_request"
    ]

    (
        bundle,
        raw_rag_results,
        rag_targets,
    ) = collect_hybrid_evidence(
        question,
        catalog_result,
        rag_request,
        retrieve_fn,
    )

    draft = generate_hybrid_answer(
        question,
        bundle,
        rag_request,
    )

    trace = {
        "initial_answer": draft,
        "checks": [],
        "repair_attempted": False,
    }

    first_check = verify_hybrid_answer(
        question,
        draft,
        bundle,
        rag_request,
    )

    trace["checks"].append(
        first_check
    )

    if first_check["decision"] == "PASS":
        trace["final_decision"] = "PASS"
        final_answer = draft

    elif (
        first_check["decision"] == "REVISE"
        and MAX_HYBRID_REPAIR_ATTEMPTS > 0
    ):
        trace["repair_attempted"] = True

        repaired = generate_hybrid_answer(
            question,
            bundle,
            rag_request,
            repair_feedback=(
                first_check["feedback"]
            ),
            prior_answer=draft,
        )

        second_check = verify_hybrid_answer(
            question,
            repaired,
            bundle,
            rag_request,
        )

        trace["checks"].append(
            second_check
        )

        if second_check["decision"] == "PASS":
            trace["final_decision"] = (
                "PASS_AFTER_REPAIR"
            )
            final_answer = repaired
        else:
            trace["final_decision"] = (
                "REFUSE_AFTER_REPAIR"
            )
            final_answer = REFUSAL_TEXT

    else:
        trace["final_decision"] = "REFUSE"
        final_answer = REFUSAL_TEXT

    return {
        "answer": final_answer,
        "catalog_query": query,
        "catalog_result": catalog_result,
        "selected_test_names": (
            bundle.selected_test_names
        ),
        "rag_request": rag_request,
        "rag_targets": rag_targets,
        "evidence_bundle": bundle,
        "rag_evidence": raw_rag_results,
        "answer_verification": trace,
    }
