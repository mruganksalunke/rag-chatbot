from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from dotenv import load_dotenv


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_BATCH_SIZE = 100


def get_client():
    from openai import OpenAI

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY was not found in .env")
    return OpenAI(api_key=api_key)


def embed_chunks(
    chunks: Sequence[Dict],
    model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)

    client = get_client()
    vectors: List[List[float]] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk["text"] for chunk in batch]
        response = client.embeddings.create(model=model, input=texts)
        vectors.extend(item.embedding for item in response.data)

    return np.asarray(vectors, dtype=np.float32)


def save_embedding_cache(
    npy_path: Path,
    ids_path: Path,
    embeddings: np.ndarray,
    chunk_ids: Sequence[str],
) -> None:
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=npy_path.parent,
        prefix=npy_path.stem + ".",
        suffix=".npy",
        delete=False,
    ) as handle:
        temp_npy = Path(handle.name)
    try:
        np.save(temp_npy, embeddings)
        temp_npy.replace(npy_path)
    finally:
        if temp_npy.exists():
            temp_npy.unlink()

    _atomic_write_json(ids_path, list(chunk_ids))


def load_embedding_cache(
    npy_path: Path,
    ids_path: Path,
) -> Tuple[np.ndarray, List[str]]:
    if not npy_path.exists() or not ids_path.exists():
        raise FileNotFoundError(
            f"Embedding cache is incomplete: {npy_path}, {ids_path}"
        )

    embeddings = np.load(npy_path)
    with ids_path.open("r", encoding="utf-8") as handle:
        chunk_ids = json.load(handle)

    if not isinstance(chunk_ids, list):
        raise ValueError(f"Invalid chunk ID cache: {ids_path}")
    if len(embeddings) != len(chunk_ids):
        raise ValueError(
            f"Embedding row count ({len(embeddings)}) does not match "
            f"chunk ID count ({len(chunk_ids)}) for {npy_path}."
        )

    return embeddings.astype(np.float32, copy=False), chunk_ids


def _atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        temp_path = Path(handle.name)
    temp_path.replace(path)
