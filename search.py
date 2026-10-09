import json
import os
import re
from collections import Counter

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CHUNKS_FILE = "processed_chunks.json"
EMBEDDINGS_FILE = "embeddings.npy"
EMBEDDING_MODEL = "text-embedding-3-small"


# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY was not found in .env"
    )

client = OpenAI(
    api_key=api_key
)


with open(
    CHUNKS_FILE,
    "r",
    encoding="utf-8"
) as f:
    chunks = json.load(f)


embeddings = np.load(
    EMBEDDINGS_FILE
)


if len(chunks) != len(embeddings):
    raise ValueError(
        "processed_chunks.json and embeddings.npy "
        "contain different numbers of records. "
        "Run ingest.py and embed.py again."
    )


# --------------------------------------------------
# Chunk identity / physical order
# --------------------------------------------------

def get_chunk_key(chunk):
    """
    Stable identity for one indexed chunk.
    """

    return (
        chunk["source"],
        chunk["page_start"],
        chunk["page_end"],
        chunk["chunk"],
    )


chunk_positions = {
    get_chunk_key(chunk): index
    for index, chunk in enumerate(chunks)
}


# --------------------------------------------------
# Query expansion
# --------------------------------------------------

def expand_query(query):
    """
    Expand CNB in-place without appending unrelated
    generic context to the user's question.
    """

    return re.sub(
        r"\bcnb\b",
        "PennCNB (Penn Computerized Neurocognitive Battery)",
        query,
        flags=re.IGNORECASE,
    )


# --------------------------------------------------
# Semantic similarity
# --------------------------------------------------

def cosine_similarity(
    query_vector,
    document_vectors
):
    """
    Compute cosine similarity between one query vector
    and all document vectors.
    """

    query_norm = np.linalg.norm(
        query_vector
    )

    document_norms = np.linalg.norm(
        document_vectors,
        axis=1
    )

    denominator = (
        document_norms
        * query_norm
    )

    # Avoid divide-by-zero.
    denominator = np.where(
        denominator == 0,
        1e-12,
        denominator
    )

    return np.dot(
        document_vectors,
        query_vector
    ) / denominator


def semantic_search(
    query,
    top_k=12
):
    """
    Embedding-based semantic retrieval.
    """

    search_query = expand_query(
        query
    )

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=search_query,
    )

    query_vector = np.array(
        response.data[0].embedding,
        dtype=np.float32,
    )

    similarities = cosine_similarity(
        query_vector,
        embeddings,
    )

    ranked_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    results = []

    for rank, index in enumerate(
        ranked_indices,
        start=1
    ):

        result = chunks[
            int(index)
        ].copy()

        result[
            "similarity"
        ] = float(
            similarities[index]
        )

        result[
            "semantic_rank"
        ] = rank

        results.append(
            result
        )

    return results


# --------------------------------------------------
# Lexical retrieval
# --------------------------------------------------

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "include",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "should",
    "that",
    "the",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
    "your",
}


def tokenize(
    text,
    remove_stopwords=False
):
    """
    Lowercase alphanumeric tokenizer.
    """

    tokens = re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )

    if remove_stopwords:

        tokens = [
            token
            for token in tokens
            if token not in STOPWORDS
        ]

    return tokens


# Pre-tokenize the small corpus once at import time.
DOCUMENT_TOKENS = [
    tokenize(
        chunk["text"],
        remove_stopwords=True,
    )
    for chunk in chunks
]


DOCUMENT_RAW_TOKENS = [
    tokenize(
        chunk["text"],
        remove_stopwords=False,
    )
    for chunk in chunks
]


DOCUMENT_FREQUENCY = {}

for tokens in DOCUMENT_TOKENS:

    for term in set(tokens):

        DOCUMENT_FREQUENCY[
            term
        ] = (
            DOCUMENT_FREQUENCY.get(
                term,
                0
            )
            + 1
        )


def get_query_ngrams(
    query,
    min_n=2,
    max_n=4
):
    """
    Build useful query phrases for lexical phrase bonuses.

    Example:
    "submitting a support ticket"
    creates phrase candidates including:
    "support ticket"
    "a support ticket"
    "submitting a support ticket"
    """

    tokens = tokenize(
        query,
        remove_stopwords=False,
    )

    phrases = []

    for n in range(
        min_n,
        max_n + 1
    ):

        for start in range(
            0,
            len(tokens) - n + 1
        ):

            gram = tokens[
                start:start + n
            ]

            # Ignore phrases containing only stopwords.
            if all(
                token in STOPWORDS
                for token in gram
            ):
                continue

            phrases.append(
                " ".join(gram)
            )

    return phrases


def lexical_search(
    query,
    top_k=12
):
    """
    Lightweight lexical retrieval.

    Uses:
    - query-term TF-IDF style scoring
    - exact phrase bonuses for useful 2-4 word query n-grams

    This complements semantic search for source wording such as:
    "submitting a support ticket".
    """

    query_terms = tokenize(
        query,
        remove_stopwords=True,
    )

    if not query_terms:
        return []

    query_term_counts = Counter(
        query_terms
    )

    query_phrases = get_query_ngrams(
        query
    )

    document_count = len(
        DOCUMENT_TOKENS
    )

    scores = []

    for index, tokens in enumerate(
        DOCUMENT_TOKENS
    ):

        if not tokens:

            scores.append(
                0.0
            )
            continue

        token_counts = Counter(
            tokens
        )

        score = 0.0

        for term, query_tf in (
            query_term_counts.items()
        ):

            document_tf = token_counts.get(
                term,
                0
            )

            if document_tf == 0:
                continue

            df = DOCUMENT_FREQUENCY.get(
                term,
                0
            )

            idf = np.log(
                (
                    document_count + 1
                )
                / (
                    df + 1
                )
            ) + 1.0

            # Sublinear TF avoids letting repeated terms dominate.
            tf_weight = (
                1.0
                + np.log(
                    document_tf
                )
            )

            score += (
                query_tf
                * tf_weight
                * idf
            )

        # Exact phrase bonuses.
        raw_document_text = " ".join(
            DOCUMENT_RAW_TOKENS[index]
        )

        for phrase in query_phrases:

            if phrase in raw_document_text:

                phrase_length = len(
                    phrase.split()
                )

                # Longer exact phrases are more informative.
                score += (
                    1.5
                    * phrase_length
                )

        scores.append(
            float(score)
        )

    ranked_indices = np.argsort(
        scores
    )[::-1]

    results = []

    for index in ranked_indices:

        lexical_score = float(
            scores[index]
        )

        if lexical_score <= 0:
            continue

        result = chunks[
            int(index)
        ].copy()

        result[
            "lexical_score"
        ] = lexical_score

        result[
            "lexical_rank"
        ] = (
            len(results) + 1
        )

        results.append(
            result
        )

        if len(results) >= top_k:
            break

    return results


# --------------------------------------------------
# Hybrid retrieval
# --------------------------------------------------

def search(
    query,
    top_k=10,
    semantic_top_k=14,
    lexical_top_k=14,
    rrf_k=60,
    semantic_weight=1.0,
    lexical_weight=1.15,
):
    """
    Hybrid retrieval using weighted Reciprocal Rank Fusion.

    Semantic retrieval and lexical retrieval have different
    score scales, so we combine their RANKS instead of trying
    to compare raw similarity values directly.

    A slight lexical weight helps exact source wording survive
    when embeddings favor semantically related but less direct
    passages.
    """

    semantic_results = semantic_search(
        query,
        top_k=semantic_top_k,
    )

    lexical_results = lexical_search(
        query,
        top_k=lexical_top_k,
    )

    fused = {}

    # ----------------------------------------------
    # Semantic contribution
    # ----------------------------------------------

    for rank, result in enumerate(
        semantic_results,
        start=1
    ):

        key = get_chunk_key(
            result
        )

        if key not in fused:

            fused[key] = result.copy()

            fused[key][
                "hybrid_score"
            ] = 0.0

            fused[key][
                "retrieval_sources"
            ] = []

        fused[key][
            "hybrid_score"
        ] += (
            semantic_weight
            / (
                rrf_k + rank
            )
        )

        fused[key][
            "semantic_rank"
        ] = rank

        if (
            "semantic"
            not in fused[key][
                "retrieval_sources"
            ]
        ):

            fused[key][
                "retrieval_sources"
            ].append(
                "semantic"
            )

    # ----------------------------------------------
    # Lexical contribution
    # ----------------------------------------------

    for rank, result in enumerate(
        lexical_results,
        start=1
    ):

        key = get_chunk_key(
            result
        )

        if key not in fused:

            fused[key] = result.copy()

            # Lexical-only results do not have semantic similarity.
            fused[key][
                "similarity"
            ] = None

            fused[key][
                "hybrid_score"
            ] = 0.0

            fused[key][
                "retrieval_sources"
            ] = []

        fused[key][
            "hybrid_score"
        ] += (
            lexical_weight
            / (
                rrf_k + rank
            )
        )

        fused[key][
            "lexical_rank"
        ] = rank

        fused[key][
            "lexical_score"
        ] = result.get(
            "lexical_score"
        )

        if (
            "lexical"
            not in fused[key][
                "retrieval_sources"
            ]
        ):

            fused[key][
                "retrieval_sources"
            ].append(
                "lexical"
            )

    fused_results = sorted(
        fused.values(),
        key=lambda item: item.get(
            "hybrid_score",
            0.0,
        ),
        reverse=True,
    )

    return fused_results[
        :top_k
    ]


# --------------------------------------------------
# Neighbor expansion
# --------------------------------------------------

def expand_with_neighbors(
    results,
    neighbor_window=1
):
    """
    Expand retrieved chunks by physical document order.

    Retrieved chunks keep their retrieval metadata.
    Neighbor-only chunks receive similarity=None and
    retrieval_sources=["neighbor"].
    """

    expanded_results = []

    seen = set()

    retrieved = {
        get_chunk_key(result): result
        for result in results
    }

    for result in results:

        result_key = get_chunk_key(
            result
        )

        position = chunk_positions.get(
            result_key
        )

        if position is None:
            continue

        offsets = [0]

        for distance in range(
            1,
            neighbor_window + 1
        ):

            offsets.extend([
                -distance,
                distance,
            ])

        for offset in offsets:

            candidate_position = (
                position + offset
            )

            if not (
                0
                <= candidate_position
                < len(chunks)
            ):
                continue

            candidate = chunks[
                candidate_position
            ]

            # Never cross document boundaries.
            if (
                candidate["source"]
                != result["source"]
            ):
                continue

            candidate_key = get_chunk_key(
                candidate
            )

            if candidate_key in seen:
                continue

            if candidate_key in retrieved:

                expanded_chunk = (
                    retrieved[
                        candidate_key
                    ].copy()
                )

            else:

                expanded_chunk = (
                    candidate.copy()
                )

                expanded_chunk[
                    "similarity"
                ] = None

                expanded_chunk[
                    "hybrid_score"
                ] = None

                expanded_chunk[
                    "retrieval_sources"
                ] = [
                    "neighbor"
                ]

            expanded_results.append(
                expanded_chunk
            )

            seen.add(
                candidate_key
            )

    return expanded_results
