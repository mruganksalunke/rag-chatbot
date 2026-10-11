import os

from dotenv import load_dotenv
from openai import OpenAI

from catalog import execute_catalog_query
from evidence import (
    EvidenceBundle,
    rag_items_from_results,
    structured_items_from_records,
)

from evidence_assessor import (
    assess_and_refine_evidence,
)


PLANNED_MODEL = "gpt-6-luna"
MAX_PLAN_REPAIR_ATTEMPTS = 1

REFUSAL_TEXT = (
    "I could not find enough information to answer that\n"
    "question in the available PennCNB resources."
)


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY was not found in .env"
    )

client = OpenAI(api_key=api_key)


PLANNED_ANSWER_INSTRUCTIONS = """
You are the PennCNB Knowledge Assistant.

You are answering a COMPOUND question that has already been decomposed
into authoritative plan steps.

Use ONLY the provided execution results and evidence.

CORE RULES:

1. COMPLETE THE PLAN:
   Address every plan step that is relevant to the user's question.
   Do not silently drop one sub-question because another has a stronger
   answer.

2. STRUCTURED STEP AUTHORITY:
   Each structured step is authoritative ONLY for the information need
   represented by that step. Preserve its filters, result set, count,
   comparison, and returned field values exactly.

3. DO NOT COLLAPSE RESULT SETS:
   Separate structured steps may intentionally use different entity
   restrictions. Never replace one step's result set with another
   step's result set.

4. PRIMARY RESULT SET:
   The primary result set identifies the test set that the overall
   answer mainly returns and that a later conversational reference such
   as "those tests" should normally refer to. Helper lookup steps do not
   redefine that set.

5. STRUCTURED FIELD AUTHORITY:
   test_name, domain, subdomain, and duration_minutes come from the
   structured catalog. Do not override them with prose inference.

6. MISSING VALUE FIDELITY:
   If a structured field is shown as NOT LISTED, say that it is not
   listed. Do not infer a value from nearby table numbers, neighboring
   tests, prose layout, or background knowledge.

7. RAG TARGET AUTHORITY:
   A prose step using structured_results may describe ONLY the entities
   from the referenced structured result step. A named_tests prose step
   may describe ONLY the named entities in that step.

8. ENTITY FIDELITY:
   Never transfer prose about one test to another test.

9. RELATIONSHIP / GRANULARITY / CONDITION / PROCESS-STAGE FIDELITY:
   Preserve the exact relationship, object level, condition, and action
   requested by the user.

10. PRE-GENERATION EVIDENCE ASSESSMENT:
    The EvidenceBundle contains an explicit sufficiency assessment for
    each information need. Treat it as a hard control layer:
    - sufficient: answer from the cited supporting evidence.
    - known_missing: report the authoritative missing value as missing.
    - conflict_resolved: follow the stated authority decision.
    - insufficient: do not invent an answer; say it cannot be established
      from the available PennCNB resources.
    - conflict: do not choose a side unless the assessment explicitly
      resolves the conflict; state that the available evidence conflicts
      and the fact cannot be established safely.

11. PARTIAL SUPPORT:
    If one information need is supported and another is not, answer the
    supported need and explicitly say that the unsupported need cannot
    be established from the available PennCNB resources. Do not invent
    the missing part and do not totally refuse when meaningful supported
    information remains.

12. RETRIEVAL RETRIES:
    If bounded retrieval retries are recorded, use the final assessment
    after those retries. Do not assume that a retry succeeded merely
    because more passages were retrieved.

13. CITATIONS:
    Cite every factual statement using only the exact document name and
    page or page range represented in the evidence. Do not cite evidence
    that does not support the statement.

14. Answer directly and concisely. Use bullets or a compact table when
    that makes multiple results easier to read.
"""


def get_test_names(result):
    names = []

    for record in result.get("records", []):
        name = record.get("test_name")

        if name and name not in names:
            names.append(name)

    return names


def determine_plan_route(plan):
    step_types = {
        step["type"]
        for step in plan.get("steps", [])
    }

    if step_types == {"structured"}:
        return "structured"

    if "structured" in step_types and "rag" in step_types:
        return "hybrid"

    return "rag"


def build_rag_targets(
    rag_request,
    structured_results,
):
    mode = rag_request["target_mode"]
    template = rag_request["question_template"]

    if mode == "structured_results":
        source_step_id = rag_request[
            "source_step_id"
        ]

        source_result = structured_results.get(
            source_step_id,
            {},
        )

        names = get_test_names(source_result)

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


def execute_plan(
    question,
    plan,
    retrieve_fn,
    scope_test_names=None,
):
    structured_results = {}
    raw_rag_results = []
    rag_targets_by_step = {}

    bundle = EvidenceBundle(
        question=question,
    )

    structured_evidence_index = 1
    rag_evidence_index = 1

    for step in plan["steps"]:
        step_id = step["id"]
        step_type = step["type"]
        purpose = step["purpose"]

        if step_type == "structured":
            query = dict(step["query"])

            if (
                step.get(
                    "use_conversation_scope",
                    False,
                )
                and scope_test_names
            ):
                query[
                    "scope_test_names"
                ] = list(scope_test_names)

            result = execute_catalog_query(query)
            structured_results[step_id] = result

            names = get_test_names(result)
            bundle.result_sets[step_id] = names

            bundle.step_summaries.append(
                {
                    "step_id": step_id,
                    "step_type": "structured",
                    "purpose": purpose,
                    "query": query,
                    "count": result.get("count"),
                    "return_fields": result.get(
                        "return_fields",
                        [],
                    ),
                    "comparison_result": result.get(
                        "comparison_result"
                    ),
                    "result_test_names": names,
                }
            )

            items = structured_items_from_records(
                result.get("records", []),
                start_index=(
                    structured_evidence_index
                ),
                need_id=step_id,
                purpose=purpose,
                prefix="S",
            )

            structured_evidence_index += len(items)
            bundle.extend(items)

        elif step_type == "rag":
            rag_request = step["rag_request"]
            targets = build_rag_targets(
                rag_request,
                structured_results,
            )

            rag_targets_by_step[step_id] = targets
            target_entities = []
            target_questions = []
            seen = set()

            for target in targets:
                entity = target["entity"]
                target_question = target["question"]

                if entity and entity not in target_entities:
                    target_entities.append(entity)

                target_questions.append(target_question)

                results = retrieve_fn(
                    target_question
                )

                unique_results = []

                for result in results:
                    key = (
                        step_id,
                        entity,
                        result.get("source"),
                        result.get("page_start"),
                        result.get("page_end"),
                        result.get("chunk"),
                    )

                    if key in seen:
                        continue

                    seen.add(key)
                    unique_results.append(result)
                    raw_rag_results.append(result)

                items = rag_items_from_results(
                    unique_results,
                    start_index=rag_evidence_index,
                    entity=entity,
                    need_id=step_id,
                    purpose=purpose,
                    prefix="R",
                )

                rag_evidence_index += len(items)
                bundle.extend(items)

            bundle.step_summaries.append(
                {
                    "step_id": step_id,
                    "step_type": "rag",
                    "purpose": purpose,
                    "target_mode": rag_request[
                        "target_mode"
                    ],
                    "target_entities": target_entities,
                    "questions": target_questions,
                }
            )

    primary_step_id = plan.get(
        "primary_result_step_id"
    )

    if primary_step_id:
        primary_result_names = list(
            bundle.result_sets.get(
                primary_step_id,
                [],
            )
        )
    else:
        primary_result_names = []

    bundle.selected_test_names = (
        primary_result_names
    )

    return {
        "bundle": bundle,
        "structured_results": structured_results,
        "raw_rag_results": raw_rag_results,
        "rag_targets_by_step": (
            rag_targets_by_step
        ),
        "primary_result_test_names": (
            primary_result_names
        ),
    }


def generate_planned_answer(
    question,
    plan,
    bundle,
    repair_feedback=None,
    prior_answer=None,
):
    evidence_text = bundle.format_for_prompt()

    repair_instruction = ""

    if repair_feedback:
        repair_instruction = f"""
A grounding verifier found a problem in a previous draft.

PREVIOUS DRAFT:
{prior_answer or ""}

VERIFIER FEEDBACK:
{repair_feedback}

Write a corrected answer using ONLY the plan execution evidence below.
Do not defend the previous answer. Complete every supported information
need and preserve any NOT LISTED structured values.
"""

    prompt = f"""
USER QUESTION:
{question}

EXECUTION PLAN:
{plan}

{evidence_text}

{repair_instruction}

Answer the user's complete compound question from the plan execution
results above.
"""

    response = client.responses.create(
        model=PLANNED_MODEL,
        instructions=(
            PLANNED_ANSWER_INSTRUCTIONS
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
                "Re-check every plan step."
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


def verify_planned_answer(
    question,
    answer,
    plan,
    bundle,
):
    evidence_text = bundle.format_for_prompt()

    prompt = f"""
You are the final grounding verifier for a decomposed PennCNB answer.

Do NOT answer the user's question yourself.

USER QUESTION:
{question}

EXECUTION PLAN:
{plan}

DRAFT ANSWER:
{answer}

{evidence_text}

VERIFICATION RULES:

1. Every factual claim must be supported by the provided plan execution
   evidence. Do not use outside knowledge.

2. PLAN COMPLETENESS:
   The draft must address every supported information need represented
   by the plan. A meaningful structured lookup, list, count, comparison,
   or prose request may not be silently omitted.

3. STEP-SPECIFIC AUTHORITY:
   Each structured step is authoritative for its own filters and result
   set. Do not replace one structured step's result set with another.

4. PRIMARY RESULT SET:
   Helper lookup steps must not replace the primary result set in the
   answer or conversational trace.

5. STRUCTURED FIELD FIDELITY:
   test_name, domain, subdomain, duration, count, sorting, comparison,
   and missing-value status must match the structured execution result.

6. MISSING VALUE FIDELITY:
   NOT LISTED means the catalog does not list the value. The draft must
   not invent a value from nearby numbers, table layout, another test,
   or prose adjacency.

7. RAG SCOPE FIDELITY:
   Prose requested for structured_results may describe only entities in
   the referenced structured step. named_tests prose may describe only
   the named entities.

8. ENTITY / RELATIONSHIP / GRANULARITY / CONDITION / PROCESS-STAGE
   FIDELITY:
   Keep every prose claim attached to the exact entity, relationship,
   level, condition, and action supported by its evidence.

9. EVIDENCE-ASSESSMENT FIDELITY:
   Respect the pre-generation sufficiency assessment for each unit. A
   unit marked insufficient must not be answered as fact. A unit marked
   known_missing must preserve the missing value. A unit marked
   conflict_resolved must follow the recorded authority decision. An
   unresolved conflict must not be silently resolved by the draft; the
   draft must acknowledge that the evidence conflicts and avoid choosing
   an unsupported winner.

10. PARTIAL SUPPORT:
   If one need is unsupported but another is supported, the draft must
   answer the supported portion and explicitly state that the other
   cannot be established. Do not require total refusal when meaningful
   supported content remains.

11. CITATIONS:
    Citations must use only document names and pages represented in the
    evidence and must support the associated claim.

Choose exactly one:

PASS
- The draft faithfully completes all supported plan steps.

REVISE
- The evidence supports a better answer, but the draft has a fixable
  omission, result-set mix-up, unsupported inference, entity leak,
  structured/prose conflict, or citation problem.

REFUSE
- No meaningful part of the user's question can be answered safely from
  the plan execution evidence.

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
        model=PLANNED_MODEL,
        input=prompt,
    )

    return parse_verifier_response(
        response.output_text
    )


def answer_planned_question(
    question,
    plan,
    retrieve_fn,
    scope_test_names=None,
):
    execution = execute_plan(
        question,
        plan,
        retrieve_fn,
        scope_test_names=scope_test_names,
    )

    evidence_assessment = (
        assess_and_refine_evidence(
            question,
            plan,
            execution,
            retrieve_fn,
        )
    )

    bundle = execution["bundle"]
    final_assessment = evidence_assessment[
        "final"
    ]

    answerable_units = [
        unit
        for unit in final_assessment.get(
            "units",
            [],
        )
        if unit.get("status")
        in {
            "sufficient",
            "known_missing",
            "conflict_resolved",
        }
    ]

    # If the assessor says that no information need can be answered
    # safely, refuse before generation. This prevents the answer model
    # from trying to manufacture a response from merely related context.
    if not answerable_units:
        verification_trace = {
            "initial_answer": None,
            "checks": [],
            "repair_attempted": False,
            "final_decision": (
                "REFUSE_PRE_GENERATION_INSUFFICIENT"
            ),
        }
        final_answer = REFUSAL_TEXT

    else:
        draft = generate_planned_answer(
            question,
            plan,
            bundle,
        )

        verification_trace = {
            "initial_answer": draft,
            "checks": [],
            "repair_attempted": False,
        }

        first_check = verify_planned_answer(
            question,
            draft,
            plan,
            bundle,
        )

        verification_trace["checks"].append(
            first_check
        )

        if first_check["decision"] == "PASS":
            verification_trace[
                "final_decision"
            ] = "PASS"
            final_answer = draft

        elif (
            first_check["decision"] == "REVISE"
            and MAX_PLAN_REPAIR_ATTEMPTS > 0
        ):
            verification_trace[
                "repair_attempted"
            ] = True

            repaired = generate_planned_answer(
                question,
                plan,
                bundle,
                repair_feedback=(
                    first_check["feedback"]
                ),
                prior_answer=draft,
            )

            second_check = verify_planned_answer(
                question,
                repaired,
                plan,
                bundle,
            )

            verification_trace["checks"].append(
                second_check
            )

            if second_check["decision"] == "PASS":
                verification_trace[
                    "final_decision"
                ] = "PASS_AFTER_REPAIR"
                final_answer = repaired
            else:
                verification_trace[
                    "final_decision"
                ] = "REFUSE_AFTER_REPAIR"
                final_answer = REFUSAL_TEXT

        else:
            verification_trace[
                "final_decision"
            ] = "REFUSE"
            final_answer = REFUSAL_TEXT

    return {
        "answer": final_answer,
        "route": determine_plan_route(plan),
        "plan": plan,
        "step_results": execution[
            "structured_results"
        ],
        "rag_targets_by_step": execution[
            "rag_targets_by_step"
        ],
        "evidence_bundle": bundle,
        "rag_evidence": execution[
            "raw_rag_results"
        ],
        "primary_result_test_names": (
            execution[
                "primary_result_test_names"
            ]
        ),
        "evidence_assessment": (
            evidence_assessment
        ),
        "answer_verification": (
            verification_trace
        ),
    }

