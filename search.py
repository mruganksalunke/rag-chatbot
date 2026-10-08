import json
import os
import re
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in .env")

client = OpenAI(api_key=api_key)


# --------------------------------------------------
# Load chunks and stored embeddings
# --------------------------------------------------

with open("processed_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

embeddings = np.load("embeddings.npy")

print(f"Loaded {len(chunks)} chunks.")
print(f"Loaded embedding matrix: {embeddings.shape}")


# Make sure chunks and embeddings still correspond
if len(chunks) != len(embeddings):
    raise ValueError(
        "Number of chunks does not match number of embeddings. "
        "Run embed.py again."
    )


# --------------------------------------------------
# Cosine similarity
# --------------------------------------------------

def cosine_similarity(query_vector, document_vectors):
    """
    Compare one query embedding against all document embeddings.
    """

    query_norm = np.linalg.norm(query_vector)

    document_norms = np.linalg.norm(
        document_vectors,
        axis=1
    )

    similarities = np.dot(
        document_vectors,
        query_vector
    ) / (document_norms * query_norm)

    return similarities


def expand_query(query):
    """
    Expand known PennCNB abbreviations without changing
    the intent of the user's question.

    Example:

    "How do I use CNB remotely?"

    becomes:

    "How do I use PennCNB
     (Penn Computerized Neurocognitive Battery) remotely?"
    """

    expanded_query = re.sub(
        r"\bcnb\b",
        "PennCNB (Penn Computerized Neurocognitive Battery)",
        query,
        flags=re.IGNORECASE
    )

    return expanded_query




# --------------------------------------------------
# Search
# --------------------------------------------------

def search(query, top_k=10):

    # Convert the user's question into an embedding
    search_query = expand_query(query)

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=search_query
    )

    query_embedding = np.array(
        response.data[0].embedding,
        dtype=np.float32
    )

    # Compare question against every CNB chunk
    similarities = cosine_similarity(
        query_embedding,
        embeddings
    )

    # Highest scores first
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:

        result = chunks[index].copy()
        result["similarity"] = float(similarities[index])

        results.append(result)

    return results

def get_chunk_key(chunk):
    """
    Create a unique identifier for a chunk.
    """

    return (
        chunk["source"],
        chunk["page_start"],
        chunk["page_end"],
        chunk["chunk"]
    )


# Map each chunk to its physical position in processed_chunks.json
chunk_positions = {
    get_chunk_key(chunk): index
    for index, chunk in enumerate(chunks)
}

def expand_with_neighbors(results, neighbor_window=1):
    """
    Add neighboring chunks based on their actual order
    within the document.

    Unlike the previous implementation, neighbors may cross
    page boundaries.
    """

    expanded_results = []
    seen = set()

    # Keep the real similarity score if a neighboring chunk
    # was also independently retrieved by semantic search.
    retrieved_scores = {
        get_chunk_key(result): result.get("similarity")
        for result in results
    }

    for result in results:

        result_key = get_chunk_key(result)

        position = chunk_positions.get(result_key)

        if position is None:
            continue

        # Start with the retrieved chunk itself,
        # then look backward and forward.
        offsets = [0]

        for distance in range(1, neighbor_window + 1):
            offsets.extend([
                -distance,
                distance
            ])

        for offset in offsets:

            candidate_position = position + offset

            if not (
                0 <= candidate_position < len(chunks)
            ):
                continue

            candidate = chunks[candidate_position]

            # Never cross from one PDF into another PDF.
            if candidate["source"] != result["source"]:
                continue

            candidate_key = get_chunk_key(candidate)

            if candidate_key in seen:
                continue

            expanded_chunk = candidate.copy()

            # If this chunk was independently retrieved,
            # preserve its actual embedding similarity.
            # Otherwise it is present only because it is
            # a neighboring chunk.
            expanded_chunk["similarity"] = (
                retrieved_scores.get(candidate_key)
            )

            expanded_results.append(
                expanded_chunk
            )

            seen.add(candidate_key)

    return expanded_results

# --------------------------------------------------
# Interactive search
# --------------------------------------------------

if __name__ == "__main__":

    query = input("\nAsk a CNB question: ")

    results = search(query)

    print("\nTop retrieved chunks:")

    for rank, result in enumerate(results, start=1):

        print("\n" + "=" * 80)
        print(f"RESULT #{rank}")
        print(f"Similarity: {result['similarity']:.4f}")
        print(f"Source: {result['source']}")
        if result["page_start"] == result["page_end"]:
            print(f"Page: {result['page_start']}")
        else:
            print(
                f"Pages: "
                f"{result['page_start']}-{result['page_end']}"
            )
        print(f"Chunk: {result['chunk']}")
        print("-" * 80)
        print(result["text"])