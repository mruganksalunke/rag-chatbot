import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


# Load environment variables from .env
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in .env")

client = OpenAI(api_key=api_key)


# Load our processed CNB chunks
with open("processed_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks.")


# Extract only the text that we want to embed
texts = [chunk["text"] for chunk in chunks]


print("Creating embeddings...")

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts
)


# Extract vectors from the API response
embeddings = np.array(
    [item.embedding for item in response.data],
    dtype=np.float32
)


print(f"Embedding matrix shape: {embeddings.shape}")


# Save embeddings locally
np.save("embeddings.npy", embeddings)

print("Saved embeddings to embeddings.npy")