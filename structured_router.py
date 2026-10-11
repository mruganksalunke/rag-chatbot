from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

from structured_query import (
    execute_structured_query,
    get_dataset,
    list_datasets,
    validate_structured_query,
)


ROUTER_MODEL = "gpt-6-luna"

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in .env")
client = OpenAI(api_key=api_key)


def _fallback() -> Dict[str, Any]:
    return {"use_structured": False, "query": None}


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _parse(text: str) -> Dict[str, Any]:
    try:
        value = json.loads(_strip_code_fences(text))
    except json.JSONDecodeError:
        return _fallback()
    return value if isinstance(value, dict) else _fallback()


def _dataset_inventory(
    project_root: Path,
    question: str,
    exclude_dataset_ids=None,
) -> str:
    """Build the routing inventory for the current question.

    Native structured datasets remain eligible for every question. Extracted
    PDF tables are context-bound, so only tables whose explicit context terms
    occur in the question are exposed to the LLM router. This reduces routing
    ambiguity without hardcoding any battery, section, or field name.
    """
    exclude_dataset_ids = set(exclude_dataset_ids or [])
    blocks: List[str] = []

    for dataset in list_datasets(project_root):
        if dataset.get("dataset_id") in exclude_dataset_ids:
            continue

        policy = dataset.get("routing_policy", {}) or {}
        requires_context = bool(policy.get("requires_explicit_context"))

        # Context-bound extracted tables should not compete for unrelated
        # questions. Native datasets remain visible because a context term can
        # also legitimately be a value in a native dataset (for example, a
        # battery name in a site-summary table).
        if requires_context and not _question_matches_dataset_scope(question, dataset):
            continue

        profile = dataset.get("profile", {})
        field_lines = []
        for field in profile.get("fields", []):
            samples = field.get("samples", [])[:3]
            field_lines.append(
                f"  - {field['name']} ({field.get('type', 'unknown')})"
                + (f"; samples={json.dumps(samples, ensure_ascii=False)}" if samples else "")
            )

        context_terms = policy.get("context_terms", []) or []
        scope_lines = []
        if requires_context:
            scope_lines.extend(
                [
                    "Context-bound dataset: YES",
                    "The user's question explicitly matches this table's section/source context.",
                    "Context terms: " + json.dumps(context_terms, ensure_ascii=False),
                ]
            )
        else:
            scope_lines.append("Context-bound dataset: NO")

        blocks.append(
            "\n".join(
                [
                    f"DATASET {dataset['dataset_id']}",
                    f"Display name: {dataset.get('display_name')}",
                    f"Citation: {dataset.get('citation_name')}",
                    f"Authority: {dataset.get('authority')}",
                    f"Origin: {dataset.get('origin', 'native_structured')}",
                    f"Records: {profile.get('record_count', 0)}",
                    *scope_lines,
                    "Fields:",
                    *field_lines,
                ]
            )
        )

    return "\n\n".join(blocks) if blocks else "(none)"


def _normalize_context_text(value: str) -> str:
    return " ".join(
        "".join(ch.casefold() if ch.isalnum() else " " for ch in str(value)).split()
    )


def _question_matches_dataset_scope(question: str, dataset: Dict[str, Any]) -> bool:
    policy = dataset.get("routing_policy", {}) or {}
    if not policy.get("requires_explicit_context"):
        return True

    question_norm = _normalize_context_text(question)
    if not question_norm:
        return False

    for term in policy.get("context_terms", []) or []:
        term_norm = _normalize_context_text(term)
        if len(term_norm) < 2:
            continue
        if f" {term_norm} " in f" {question_norm} ":
            return True
    return False


def route_structured_question(
    question: str,
    project_root: Path = Path("."),
    exclude_dataset_ids=None,
) -> Dict[str, Any]:
    """
    Dynamic structured-data router.

    Unlike catalog_router.py, this router does not hardcode dataset field names.
    It reads the schema profiles produced by ingestion and selects a dataset and
    deterministic query from that inventory. Python validates and dry-runs the
    proposed query before it is returned.

    v8.2 ships this router as the migration target. The existing PennCNB
    catalog router can remain active until chatbot/planner integration is
    switched over and regression-tested.
    """
    project_root = project_root.resolve()
    try:
        inventory = _dataset_inventory(
            project_root,
            question=question,
            exclude_dataset_ids=exclude_dataset_ids,
        )
    except (FileNotFoundError, ValueError):
        return _fallback()
    if inventory == "(none)":
        return _fallback()

    prompt = f"""
You are the structured-data router for the PennCNB Knowledge Assistant.

Do NOT answer the user's question. Decide whether one structured dataset below
can answer the requested factual operation completely. If yes, choose exactly
one dataset and create a deterministic query using only fields that actually
exist in that dataset. If not, return use_structured=false so prose RAG or
another route can handle it.

AVAILABLE DATASETS AND DISCOVERED SCHEMAS:

{inventory}

SUPPORTED FILTER OPERATORS:
- equals
- not_equals
- greater_than
- greater_than_or_equal
- less_than
- less_than_or_equal
- contains
- is_null
- is_not_null

QUERY FORMAT:
{{
  "dataset_id": "exact dataset id",
  "filters": [
    {{"field": "exact field", "operator": "...", "value": null}}
  ],
  "return_fields": ["exact field"],
  "include_count": false,
  "distinct": false,
  "sort": null,
  "limit": null,
  "comparison": null
}}

sort may be:
{{"field": "exact field", "direction": "asc | desc"}}

comparison may be:
{{"field": "exact field", "operator": "all_equal"}}

INTENT CLASSIFICATION:
Before creating a query, classify the answer form the user is requesting.

- table_operation: the requested answer is exactly a relational/table operation
  over represented fields, such as a count, list, filter, exact field lookup,
  missing-value check, numeric comparison/range, sort/top-N, distinct values,
  or equality comparison.
- prose: the user is asking for a definition, description, purpose, rationale,
  explanation, procedure, interpretation, recommendation, or other narrative
  answer.

A table containing rows associated with an entity does NOT by itself answer a
request to define or describe that entity. Do not turn a definition question
into a dump of all rows or all fields.

Generic examples:
- "Which items are in X?" -> table_operation
- "How many items are in X?" -> table_operation
- "Which X items have category Y?" -> table_operation
- "What is X?" -> prose
- "Describe X" -> prose
- "Why was X developed?" -> prose

RULES:
1. Never invent a dataset, field, or value.
2. Set use_structured=true ONLY when intent_class is table_operation and one
   dataset can answer the requested operation completely.
3. Use structured data for counts, lists, filters, exact lookups, missing values,
   numeric comparisons/ranges, sorting, distinct values, and all-equal checks.
4. Use prose for definitions/descriptions and other narrative questions even
   when a related structured table exists.
5. Filters are AND-connected.
6. For longest/shortest, sort the relevant numeric field and use a limit.
7. For "how many", set include_count=true.
8. Context-bound datasets shown in this inventory have already passed their
   explicit context guard. Still choose them only when their fields answer the
   user's requested operation.
9. Prefer native authoritative structured datasets over extracted PDF tables
   when both fully answer the same question at the same scope.
10. Return ONLY JSON.

OUTPUT WHEN STRUCTURED:
{{"intent_class": "table_operation", "use_structured": true, "query": {{...}}}}

OUTPUT OTHERWISE:
{{"intent_class": "prose", "use_structured": false, "query": null}}

USER QUESTION:
{question}
"""

    response = client.responses.create(model=ROUTER_MODEL, input=prompt)
    result = _parse(response.output_text)
    if result.get("intent_class") != "table_operation":
        return _fallback()
    if result.get("use_structured") is not True:
        return _fallback()

    query = result.get("query")
    try:
        validated = validate_structured_query(query, project_root)
        dataset = get_dataset(validated["dataset_id"], project_root)
        if not _question_matches_dataset_scope(question, dataset):
            return _fallback()
        execute_structured_query(validated, project_root)
    except (TypeError, ValueError, FileNotFoundError):
        return _fallback()

    return {"use_structured": True, "query": validated}
