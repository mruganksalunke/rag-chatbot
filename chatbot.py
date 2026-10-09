import os

from dotenv import load_dotenv
from openai import OpenAI

from search import search, expand_with_neighbors
from catalog_answer import answer_catalog_question

# --------------------------------------------------
# Configuration
# --------------------------------------------------

RETRIEVAL_TOP_K = 8
RERANK_TOP_K = 3
NEIGHBOR_WINDOW = 2

CHAT_MODEL = "gpt-6-luna"

DEBUG = False


# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in .env")

client = OpenAI(api_key=api_key)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def get_page_display(result):
    """
    Return a human-readable page or page range.
    """

    if result["page_start"] == result["page_end"]:
        return str(result["page_start"])

    return (
        f"{result['page_start']}-"
        f"{result['page_end']}"
    )


def get_score_display(result):
    """
    Neighbor chunks do not have their own similarity score.
    """

    score = result.get("similarity")

    if score is None:
        return "neighbor"

    return f"{score:.4f}"


# --------------------------------------------------
# Format evidence for the answer generator
# --------------------------------------------------

def format_context(results):

    context_blocks = []

    for i, result in enumerate(results, start=1):

        page_display = get_page_display(result)

        block = (
            f"SOURCE {i}\n"
            f"Document: {result['source']}\n"
            f"Pages: {page_display}\n"
            f"Chunk: {result['chunk']}\n"
            f"Text:\n"
            f"{result['text']}"
        )

        context_blocks.append(block)

    return "\n\n".join(context_blocks)


# --------------------------------------------------
# Debug output
# --------------------------------------------------

def print_candidates(results):

    if not DEBUG:
        return

    print("\nDEBUG - Candidates BEFORE reranking:")

    for rank, result in enumerate(results, start=1):

        page_display = get_page_display(result)
        score_display = get_score_display(result)

        print(
            f"#{rank} | "
            f"{result['source']} | "
            f"pages {page_display} | "
            f"chunk {result['chunk']} | "
            f"score={score_display}"
        )

        # Temporary marker for our current skip-test test case
        if "To skip a task" in result["text"]:
            print(
                ">>> THIS CHUNK CONTAINS "
                "THE ACTUAL SKIP PROCEDURE <<<"
            )


def print_reranked_results(results):

    if not DEBUG:
        return

    print("\nDEBUG - Results AFTER reranking:")

    for rank, result in enumerate(results, start=1):

        page_display = get_page_display(result)
        score_display = get_score_display(result)

        print(
            f"\n#{rank} | "
            f"{result['source']} | "
            f"pages {page_display} | "
            f"chunk {result['chunk']} | "
            f"original_score={score_display}"
        )

        print(result["text"])


# --------------------------------------------------
# Reranking
# --------------------------------------------------

def rerank_results(question, results, top_k=3):

    candidates = []

    for i, result in enumerate(results, start=1):

        page_display = get_page_display(result)

        candidate = (
            f"CANDIDATE {i}\n"
            f"Document: {result['source']}\n"
            f"Pages: {page_display}\n"
            f"Chunk: {result['chunk']}\n"
            f"Text:\n"
            f"{result['text']}\n"
        )

        candidates.append(candidate)

    candidate_text = "\n\n".join(candidates)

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

3. Pay close attention to the user's intent.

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

8. Prefer a passage containing the actual answer over one that
   merely contains a matching heading or related terminology.

Return ONLY the candidate numbers, ordered from most relevant
to least relevant.

Return exactly {top_k} candidate numbers if possible.

Example:

4,2,7
"""

    response = client.responses.create(
        model=CHAT_MODEL,
        input=prompt
    )

    ranking_text = response.output_text.strip()

    ranked_indices = []

    # Parse response such as:
    # 4,2,7
    for item in ranking_text.split(","):

        item = item.strip()

        if not item.isdigit():
            continue

        index = int(item) - 1

        if (
            0 <= index < len(results)
            and index not in ranked_indices
        ):
            ranked_indices.append(index)

    # --------------------------------------------------
    # Fallback:
    # If the model returned fewer than top_k usable
    # candidates, fill remaining spots using original order.
    # --------------------------------------------------

    if len(ranked_indices) < top_k:

        for index in range(len(results)):

            if index not in ranked_indices:
                ranked_indices.append(index)

            if len(ranked_indices) >= top_k:
                break

    reranked = [
        results[index]
        for index in ranked_indices[:top_k]
    ]

    return reranked


# --------------------------------------------------
# Retrieve + expand + rerank
# --------------------------------------------------

def retrieve_evidence(question):

    # Step 1:
    # Semantic vector search
    initial_results = search(
        question,
        top_k=RETRIEVAL_TOP_K
    )

    # Step 2:
    # Bring neighboring chunks along.
    #
    # This is important for sections where one chunk contains
    # the heading/context and the next chunk contains the
    # actual procedure or answer.
    expanded_results = expand_with_neighbors(
        initial_results,
        neighbor_window=NEIGHBOR_WINDOW
    )

    print_candidates(expanded_results)

    # Step 3:
    # Rerank based on the user's exact intent
    reranked_results = rerank_results(
        question,
        expanded_results,
        top_k=RERANK_TOP_K
    )

    print_reranked_results(reranked_results)

    return reranked_results


# --------------------------------------------------
# Generate final answer
# --------------------------------------------------


ANSWER_INSTRUCTIONS = """
You are the PennCNB Knowledge Assistant.

You must answer questions using ONLY the information
contained in the provided PennCNB source passages.

Rules:

1. Do not use outside knowledge.

2. Do not invent, infer, or assume unsupported information.

3. Carefully inspect ALL provided passages before deciding
   that an answer is unavailable.

4. If at least one passage directly supports an answer,
   answer using that passage even if other passages are unrelated.

5. Answer the user's SPECIFIC intent.

6. Distinguish carefully between:

   - HOW: the user wants instructions or a procedure.
   - WHEN: the user wants conditions or circumstances.
   - CAN / WHETHER: the user wants to know whether something
     is permitted or possible.
   - WHAT: the user wants a definition, description,
     measurement, or fact.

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
    conditions, environments, or procedures, include the important
    directly supported details from all relevant retrieved passages.

11. Cite every source passage used to support the answer.
    If information comes from different pages or page ranges,
    include each relevant page or page range in the citation.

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

15. Answer directly and concisely.
"""


def generate_answer(question, results):
    """
    Generate an answer from already-retrieved evidence.

    Keeping this separate from retrieval lets evaluate.py test
    retrieval and generation independently using the SAME evidence.
    """

    context = format_context(results)

    prompt = f"""
USER QUESTION:

{question}


RETRIEVED PENNCNB SOURCES:

{context}


Using ONLY the retrieved PennCNB sources above,
answer the user's question.
"""

    response = client.responses.create(
        model=CHAT_MODEL,
        instructions=ANSWER_INSTRUCTIONS,
        input=prompt
    )

    return response.output_text.strip()


def answer_question(question):

    catalog_answer = answer_catalog_question(
        question
    )

    if catalog_answer is not None:
        return catalog_answer

    results = retrieve_evidence(question)

    return generate_answer(
        question,
        results
    )

# --------------------------------------------------
# Interactive chatbot
# --------------------------------------------------

if __name__ == "__main__":

    print("\nPennCNB Knowledge Assistant")
    print("Type 'quit' to exit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in {
            "quit",
            "exit",
            "q"
        }:
            break

        if not question:
            continue

        try:

            answer = answer_question(question)

            print("\nCNB Assistant:")
            print(answer)
            print()

        except Exception as error:

            print("\nERROR:")
            print(error)
            print()