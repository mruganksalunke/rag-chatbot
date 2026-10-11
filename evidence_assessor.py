import json
import os
from copy import deepcopy

from dotenv import load_dotenv
from openai import OpenAI

from evidence import rag_items_from_results


ASSESSOR_MODEL = "gpt-6-luna"
MAX_RETRIEVAL_RETRY_ROUNDS = 1

ANSWERABLE_STATUSES = {
    "sufficient",
    "known_missing",
    "conflict_resolved",
}

STRUCTURED_AUTHORITY_FIELDS = {
    "test_name",
    "domain",
    "subdomain",
    "duration_minutes",
}


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY was not found in .env"
    )

client = OpenAI(api_key=api_key)


def strip_code_fences(text):
    text = (text or "").strip()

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
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(result, dict):
        return None

    return result


def structured_need_assessment(step, result, bundle):
    step_id = step["id"]
    evidence_ids = [
        item.evidence_id
        for item in bundle.items
        if (
            item.need_id == step_id
            and item.evidence_type == "structured"
        )
    ]

    records = result.get("records", [])
    return_fields = result.get(
        "return_fields",
        [],
    )

    filters = result.get(
        "filters",
        [],
    )

    null_predicate_fields = {
        rule.get("field")
        for rule in filters
        if rule.get("operator") == "is_null"
    }

    missing_fields = []

    for field in return_fields:
        if field == "test_name":
            continue

        # If NULL is the predicate the user explicitly asked to find
        # (for example, "which tests have no duration listed?"),
        # the NULL values are the successful result of the query rather
        # than a failure to obtain a requested value.
        if field in null_predicate_fields:
            continue

        if any(
            record.get(field) is None
            for record in records
        ):
            missing_fields.append(field)

    if missing_fields:
        status = "known_missing"
        reason = (
            "The authoritative structured catalog executed the request, "
            "but one or more requested catalog fields are explicitly NOT "
            "LISTED. The missing value itself is authoritative and must not "
            "be filled from prose inference."
        )
    else:
        status = "sufficient"
        reason = (
            "The authoritative structured catalog executed the requested "
            "operation and supplies the result set/count/comparison needed "
            "for this step."
        )

    return {
        "unit_id": step_id,
        "step_id": step_id,
        "step_type": "structured",
        "entity": None,
        "question": step.get("purpose", ""),
        "status": status,
        "answerable": True,
        "authority": "authoritative_structured_catalog",
        "supporting_evidence_ids": evidence_ids,
        "conflicting_evidence_ids": [],
        "missing_fields": missing_fields,
        "reason": reason,
        "retry_recommended": False,
        "retry_query": None,
    }


def build_structured_facts_for_entity(bundle, entity):
    facts = []

    if entity is None:
        return facts

    for item in bundle.items:
        if (
            item.evidence_type != "structured"
            or item.entity != entity
        ):
            continue

        relevant = {
            key: value
            for key, value in item.data.items()
            if key in STRUCTURED_AUTHORITY_FIELDS
        }

        facts.append(
            {
                "evidence_id": item.evidence_id,
                "source": item.source,
                "pages": item.page_display(),
                "data": relevant,
            }
        )

    return facts


def build_rag_target_packets(plan, execution):
    bundle = execution["bundle"]
    targets_by_step = execution[
        "rag_targets_by_step"
    ]

    step_lookup = {
        step["id"]: step
        for step in plan.get("steps", [])
    }

    packets = []

    for step_id, targets in targets_by_step.items():
        step = step_lookup.get(step_id, {})
        purpose = step.get("purpose", "")

        for index, target in enumerate(
            targets,
            start=1,
        ):
            entity = target.get("entity")
            target_question = target.get(
                "question",
                "",
            )

            evidence_items = [
                item
                for item in bundle.items
                if (
                    item.evidence_type == "rag"
                    and item.need_id == step_id
                    and item.entity == entity
                )
            ]

            packets.append(
                {
                    "unit_id": f"{step_id}::{index}",
                    "step_id": step_id,
                    "step_type": "rag",
                    "purpose": purpose,
                    "entity": entity,
                    "question": target_question,
                    "structured_facts": (
                        build_structured_facts_for_entity(
                            bundle,
                            entity,
                        )
                    ),
                    "evidence": [
                        {
                            "evidence_id": item.evidence_id,
                            "source": item.source,
                            "pages": item.page_display(),
                            "text": item.text,
                        }
                        for item in evidence_items
                    ],
                }
            )

    return packets


def fallback_rag_assessment(packet, allow_retry):
    evidence_ids = [
        item["evidence_id"]
        for item in packet.get(
            "evidence",
            [],
        )
    ]

    return {
        "unit_id": packet["unit_id"],
        "step_id": packet["step_id"],
        "step_type": "rag",
        "entity": packet.get("entity"),
        "question": packet.get("question", ""),
        "status": "insufficient",
        "answerable": False,
        "partial_support": False,
        "authority": "supporting_prose",
        "supporting_evidence_ids": [],
        "conflicting_evidence_ids": [],
        "missing_fields": [],
        "reason": (
            "The sufficiency assessor could not establish direct support "
            "for this prose information need."
        ),
        "retry_recommended": bool(
            allow_retry and evidence_ids
        ),
        "retry_query": (
            packet.get("question")
            if allow_retry
            else None
        ),
    }


def assess_rag_packets(packets, allow_retry=True):
    if not packets:
        return []

    prompt_payload = []

    for packet in packets:
        prompt_payload.append(
            {
                "unit_id": packet["unit_id"],
                "step_id": packet["step_id"],
                "purpose": packet["purpose"],
                "entity": packet["entity"],
                "question": packet["question"],
                "authoritative_structured_facts": (
                    packet["structured_facts"]
                ),
                "rag_evidence": packet["evidence"],
            }
        )

    prompt = f"""
You are an evidence-sufficiency assessor for the PennCNB Knowledge
Assistant.

Do NOT answer the user's questions. Judge whether the retrieved evidence
is sufficient for each individual prose information need.

TARGETS AND EVIDENCE:
{json.dumps(prompt_payload, indent=2)}

AUTHORITY POLICY:

1. The structured PennCNB catalog is authoritative for these fields:
   test_name, domain, subdomain, duration_minutes.

2. RAG prose is supporting evidence for descriptions, procedures,
   relationships, conditions, and other narrative facts. It may NOT
   override an authoritative structured value.

3. A structured value of null / NOT LISTED is an authoritative known
   missing value. Nearby numbers, table layout, or prose adjacency do not
   fill it in.

4. If RAG explicitly contradicts an authoritative structured field,
   classify the target as conflict_resolved. The structured catalog wins.

5. If two prose passages directly contradict each other on the exact fact
   being requested and there is no authoritative structured rule that
   resolves it, classify the target as conflict.

SUFFICIENCY RULES:

6. sufficient means at least one retrieved passage directly supports the
   exact information need at the requested relationship, granularity,
   condition, entity, and process stage.

7. Do not treat related language as direct support. For example, evidence
   about administering a system does not establish who owns or created it.

8. Preserve distinctions such as battery vs individual test, save/store
   vs upload/download, register vs administer vs score, and offline/local
   laptop conditions vs general administration.

9. If the evidence is only topically related or does not establish the
   requested claim, classify it as insufficient and set partial_support
   to false.

9a. PARTIAL DIRECT SUPPORT:
    If the evidence directly supports a meaningful part of the exact
    requested need but does not yet cover all essential requested facets,
    keep status as insufficient but set partial_support to true. List the
    evidence that directly supports the answerable portion in
    supporting_evidence_ids.

    partial_support must NOT be used for merely related passages. It is
    reserved for evidence that can safely support a useful partial answer
    to the user's exact question.

10. A retry is appropriate only for an insufficient target when a more
    focused search of the SAME approved PennCNB corpus could plausibly
    locate direct evidence. Do not recommend a retry merely to avoid an
    unsupported result.

10a. Exact operational details are strong retry candidates when the
     current evidence is clearly about the correct process but omits the
     requested detail. Examples include an exact file path, button, menu,
     keyboard shortcut, field name, or other concrete procedural value.
     In that situation, recommend ONE focused retry that includes the
     process name plus the missing detail type.

10b. BROAD WORKFLOW COMPLETENESS:
     If the target asks broadly how to use a named feature, interface,
     workflow, or process, do not mark the evidence sufficient merely
     because it explains how to access the feature or covers only the
     beginning/middle of the workflow.

     Judge whether the retrieved evidence supports the essential workflow
     through its normal required completion point. Required completion
     actions can include things such as Edit, Save, Submit, Confirm, final
     status entry, or another explicitly required finalization step.

     If the evidence is clearly about the correct workflow and directly
     supports useful workflow stages but appears to stop before required
     completion/finalization instructions, classify the target as
     insufficient, set partial_support to true, preserve the directly
     supporting evidence IDs, and recommend ONE focused retry for the same
     named workflow's completion/finalization steps. Signals that the
     evidence may stop mid-workflow include describing a manually assigned
     value, comment, selection, edit, or ongoing monitoring step without
     showing how that user-entered state is committed, saved, submitted,
     confirmed, or finalized.

     The retry query should preserve the named workflow and describe the
     missing stage; it must not hardcode a source-specific answer.

     Do not apply this completeness requirement to a narrow question such
     as how to open a feature, how to perform one specific action, or what
     one status means. Do not demand optional settings or every detail.

10c. NAMED SOURCE-CONCEPT FIDELITY:
     When the user explicitly names a source-defined operation, interface,
     workflow, or feature, evidence about a nearby but different operation
     is not sufficient for that target. Preserve the named concept when
     deciding whether a retry could locate the missing evidence.

11. If allow_retry is false, retry_recommended must be false and
    retry_query must be null.

ALLOW_RETRY: {str(bool(allow_retry)).lower()}

Return ONLY valid JSON with this exact shape:

{{
  "targets": [
    {{
      "unit_id": "...",
      "status": "sufficient | insufficient | conflict | conflict_resolved",
      "reason": "brief evidence-based reason",
      "supporting_evidence_ids": ["..."],
      "conflicting_evidence_ids": ["..."],
      "partial_support": false,
      "retry_recommended": false,
      "retry_query": null
    }}
  ]
}}
"""

    response = client.responses.create(
        model=ASSESSOR_MODEL,
        input=prompt,
    )

    parsed = parse_json_response(
        response.output_text
    )

    returned = {}

    if parsed and isinstance(
        parsed.get("targets"),
        list,
    ):
        for item in parsed["targets"]:
            if not isinstance(item, dict):
                continue

            unit_id = item.get("unit_id")

            if isinstance(unit_id, str):
                returned[unit_id] = item

    assessments = []

    valid_statuses = {
        "sufficient",
        "insufficient",
        "conflict",
        "conflict_resolved",
    }

    for packet in packets:
        raw = returned.get(
            packet["unit_id"]
        )

        if not raw:
            assessments.append(
                fallback_rag_assessment(
                    packet,
                    allow_retry,
                )
            )
            continue

        status = str(
            raw.get(
                "status",
                "insufficient",
            )
        ).strip().lower()

        if status not in valid_statuses:
            status = "insufficient"

        evidence_ids = {
            item["evidence_id"]
            for item in packet["evidence"]
        }

        supporting = [
            value
            for value in raw.get(
                "supporting_evidence_ids",
                [],
            )
            if value in evidence_ids
        ]

        conflicting = [
            value
            for value in raw.get(
                "conflicting_evidence_ids",
                [],
            )
            if value in evidence_ids
        ]

        partial_support = bool(
            raw.get("partial_support")
        )

        if (
            status != "insufficient"
            or not supporting
        ):
            partial_support = False

        retry_recommended = bool(
            raw.get("retry_recommended")
        )

        if (
            not allow_retry
            or status != "insufficient"
        ):
            retry_recommended = False

        retry_query = raw.get(
            "retry_query"
        )

        if (
            not retry_recommended
            or not isinstance(
                retry_query,
                str,
            )
            or not retry_query.strip()
        ):
            retry_query = None
            retry_recommended = False

        assessments.append(
            {
                "unit_id": packet["unit_id"],
                "step_id": packet["step_id"],
                "step_type": "rag",
                "entity": packet.get("entity"),
                "question": packet.get(
                    "question",
                    "",
                ),
                "status": status,
                "answerable": (
                    status
                    in {
                        "sufficient",
                        "conflict_resolved",
                    }
                    or partial_support
                ),
                "partial_support": partial_support,
                "authority": "supporting_prose",
                "supporting_evidence_ids": supporting,
                "conflicting_evidence_ids": conflicting,
                "missing_fields": [],
                "reason": str(
                    raw.get("reason", "")
                ).strip(),
                "retry_recommended": retry_recommended,
                "retry_query": retry_query,
            }
        )

    return assessments


def summarize_assessment(units):
    answerable_count = sum(
        1
        for unit in units
        if unit.get("answerable", False)
    )

    unresolved_conflicts = [
        unit
        for unit in units
        if unit.get("status") == "conflict"
    ]

    insufficient = [
        unit
        for unit in units
        if unit.get("status") == "insufficient"
    ]

    if not units:
        overall = "insufficient"
    elif (
        not insufficient
        and not unresolved_conflicts
    ):
        overall = "sufficient"
    elif answerable_count > 0:
        overall = "partial"
    elif unresolved_conflicts:
        overall = "conflict"
    else:
        overall = "insufficient"

    conflicts = []

    for unit in units:
        if unit.get("status") not in {
            "conflict",
            "conflict_resolved",
        }:
            continue

        conflicts.append(
            {
                "unit_id": unit["unit_id"],
                "step_id": unit["step_id"],
                "entity": unit.get("entity"),
                "status": unit["status"],
                "resolved_by": (
                    "structured_catalog"
                    if unit["status"]
                    == "conflict_resolved"
                    else None
                ),
                "conflicting_evidence_ids": (
                    unit.get(
                        "conflicting_evidence_ids",
                        [],
                    )
                ),
                "reason": unit.get(
                    "reason",
                    "",
                ),
            }
        )

    missing = [
        {
            "unit_id": unit["unit_id"],
            "step_id": unit["step_id"],
            "entity": unit.get("entity"),
            "status": unit["status"],
            "missing_fields": unit.get(
                "missing_fields",
                [],
            ),
            "reason": unit.get("reason", ""),
        }
        for unit in units
        if unit.get("status") in {
            "known_missing",
            "insufficient",
        }
    ]

    return {
        "overall_status": overall,
        "units": units,
        "missing": missing,
        "conflicts": conflicts,
    }


def assess_execution(
    question,
    plan,
    execution,
    allow_retry=True,
):
    del question  # The plan units already preserve the exact sub-questions.

    bundle = execution["bundle"]
    structured_results = execution[
        "structured_results"
    ]

    units = []

    for step in plan.get("steps", []):
        if step.get("type") != "structured":
            continue

        result = structured_results.get(
            step["id"],
            {},
        )

        units.append(
            structured_need_assessment(
                step,
                result,
                bundle,
            )
        )

    packets = build_rag_target_packets(
        plan,
        execution,
    )

    units.extend(
        assess_rag_packets(
            packets,
            allow_retry=allow_retry,
        )
    )

    return summarize_assessment(units)


def next_rag_evidence_index(bundle):
    maximum = 0

    for item in bundle.items:
        evidence_id = item.evidence_id

        if not evidence_id.startswith("R"):
            continue

        suffix = evidence_id[1:]

        if suffix.isdigit():
            maximum = max(
                maximum,
                int(suffix),
            )

    return maximum + 1



def append_continuity_evidence(
    execution,
    continuity_requests,
    continuity_fn,
):
    """
    Expand forward from directly supporting prose evidence before
    launching another global semantic search. This is useful for
    multi-page manuals where later workflow steps may not repeat the
    section title or the user's exact terminology.

    The callback receives EvidenceItem anchors and returns ordinary
    retrieval-result dictionaries.
    """

    bundle = execution["bundle"]
    start_index = next_rag_evidence_index(
        bundle
    )

    evidence_by_id = {
        item.evidence_id: item
        for item in bundle.items
        if item.evidence_type == "rag"
    }

    existing_keys = {
        (
            item.need_id,
            item.entity,
            item.source,
            item.page_start,
            item.page_end,
            item.text,
        )
        for item in bundle.items
        if item.evidence_type == "rag"
    }

    trace = []

    for request in continuity_requests:
        step_id = request["step_id"]
        entity = request.get("entity")
        purpose = request.get("purpose", "")

        anchors = [
            evidence_by_id[evidence_id]
            for evidence_id in request.get(
                "supporting_evidence_ids",
                [],
            )
            if evidence_id in evidence_by_id
        ]

        if not anchors:
            continue

        results = continuity_fn(
            anchors
        )

        unique_results = []

        for result in results:
            key = (
                step_id,
                entity,
                result.get("source"),
                result.get("page_start"),
                result.get("page_end"),
                result.get("text"),
            )

            if key in existing_keys:
                continue

            existing_keys.add(key)
            unique_results.append(result)
            execution[
                "raw_rag_results"
            ].append(result)

        items = rag_items_from_results(
            unique_results,
            start_index=start_index,
            entity=entity,
            need_id=step_id,
            purpose=purpose,
            prefix="R",
        )

        start_index += len(items)
        bundle.extend(items)

        trace.append(
            {
                "step_id": step_id,
                "entity": entity,
                "anchor_evidence_ids": [
                    item.evidence_id
                    for item in anchors
                ],
                "new_evidence_ids": [
                    item.evidence_id
                    for item in items
                ],
            }
        )

    return trace

def append_retry_evidence(
    execution,
    plan,
    retry_requests,
    retrieve_fn,
):
    bundle = execution["bundle"]
    step_lookup = {
        step["id"]: step
        for step in plan.get("steps", [])
    }

    start_index = next_rag_evidence_index(
        bundle
    )

    retry_trace = []

    existing_keys = {
        (
            item.need_id,
            item.entity,
            item.source,
            item.page_start,
            item.page_end,
            item.text,
        )
        for item in bundle.items
        if item.evidence_type == "rag"
    }

    for request in retry_requests:
        step_id = request["step_id"]
        entity = request.get("entity")
        retry_query = request["retry_query"]
        step = step_lookup.get(step_id, {})
        purpose = step.get("purpose", "")

        results = retrieve_fn(
            retry_query
        )

        unique_results = []

        for result in results:
            key = (
                step_id,
                entity,
                result.get("source"),
                result.get("page_start"),
                result.get("page_end"),
                result.get("text"),
            )

            if key in existing_keys:
                continue

            existing_keys.add(key)
            unique_results.append(result)
            execution[
                "raw_rag_results"
            ].append(result)

        items = rag_items_from_results(
            unique_results,
            start_index=start_index,
            entity=entity,
            need_id=step_id,
            purpose=purpose,
            prefix="R",
        )

        start_index += len(items)
        bundle.extend(items)

        retry_trace.append(
            {
                "step_id": step_id,
                "entity": entity,
                "retry_query": retry_query,
                "new_evidence_ids": [
                    item.evidence_id
                    for item in items
                ],
            }
        )

    return retry_trace


def assess_and_refine_evidence(
    question,
    plan,
    execution,
    retrieve_fn,
    continuity_fn=None,
):
    """
    Assess evidence before generation and perform bounded refinement.

    Refinement order:
    1. assess initial evidence;
    2. for directly supported-but-incomplete prose workflows, expand
       forward in the same source when a continuity callback is supplied;
    3. reassess;
    4. if still insufficient and a focused retry is recommended, run one
       same-corpus retrieval retry;
    5. perform a final assessment with retries disabled.

    Planned/hybrid callers that do not supply continuity_fn preserve the
    previous one-retry behavior.
    """

    initial = assess_execution(
        question,
        plan,
        execution,
        allow_retry=(
            MAX_RETRIEVAL_RETRY_ROUNDS > 0
        ),
    )

    current = deepcopy(initial)
    continuity_trace = []

    if continuity_fn is not None:
        step_lookup = {
            step["id"]: step
            for step in plan.get("steps", [])
        }

        continuity_requests = []

        for unit in current["units"]:
            if not (
                unit.get("status") == "insufficient"
                and unit.get("partial_support")
                and unit.get("retry_recommended")
                and unit.get("supporting_evidence_ids")
            ):
                continue

            step = step_lookup.get(
                unit["step_id"],
                {},
            )

            continuity_requests.append(
                {
                    "step_id": unit["step_id"],
                    "entity": unit.get("entity"),
                    "purpose": step.get(
                        "purpose",
                        unit.get("question", ""),
                    ),
                    "supporting_evidence_ids": (
                        unit.get(
                            "supporting_evidence_ids",
                            [],
                        )
                    ),
                }
            )

        if continuity_requests:
            continuity_trace = (
                append_continuity_evidence(
                    execution,
                    continuity_requests,
                    continuity_fn,
                )
            )

            if any(
                item.get("new_evidence_ids")
                for item in continuity_trace
            ):
                current = assess_execution(
                    question,
                    plan,
                    execution,
                    allow_retry=(
                        MAX_RETRIEVAL_RETRY_ROUNDS > 0
                    ),
                )

    retry_requests = []

    for unit in current["units"]:
        if (
            unit.get("status") == "insufficient"
            and unit.get("retry_recommended")
            and unit.get("retry_query")
        ):
            retry_requests.append(
                {
                    "step_id": unit["step_id"],
                    "entity": unit.get("entity"),
                    "retry_query": unit[
                        "retry_query"
                    ],
                }
            )

    retry_trace = []

    if retry_requests:
        retry_trace = append_retry_evidence(
            execution,
            plan,
            retry_requests,
            retrieve_fn,
        )

        final = assess_execution(
            question,
            plan,
            execution,
            allow_retry=False,
        )
    else:
        final = deepcopy(current)

        for unit in final["units"]:
            unit["retry_recommended"] = False
            unit["retry_query"] = None

    trace = {
        "initial": initial,
        "continuity_attempted": bool(
            continuity_trace
        ),
        "continuity_expansions": continuity_trace,
        "after_continuity": current,
        "retry_attempted": bool(retry_trace),
        "retrieval_retries": retry_trace,
        "final": final,
    }

    execution["bundle"].assessment = deepcopy(
        final
    )
    execution["bundle"].retrieval_history = deepcopy(
        continuity_trace + retry_trace
    )

    return trace

