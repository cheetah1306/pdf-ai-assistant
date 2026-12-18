import os
import json
import math
from google import genai
from google.genai import types

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    print("API key not found.")
    raise SystemExit

client = genai.Client(api_key=api_key)

with open("documents/embedded_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

question = input("Ask a question about your PDF: ")

query_result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=question,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY"
    )
)

query_embedding = query_result.embeddings[0].values


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0

    return dot_product / (magnitude_a * magnitude_b)


ranked_chunks = []

for chunk in chunks:
    score = cosine_similarity(query_embedding, chunk["embedding"])

    ranked_chunks.append({
        "score": score,
        "text": chunk["text"]
    })

ranked_chunks.sort(key=lambda item: item["score"], reverse=True)

print("\nMost relevant sections:\n")

for number, chunk in enumerate(ranked_chunks[:3], start=1):
    print(f"--- Result {number} | Similarity: {chunk['score']:.4f} ---")
    print(chunk["text"])
    print()