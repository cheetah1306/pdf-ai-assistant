import os
import json
import math
import time
from google import genai
from google.genai import types
from google.genai import errors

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

top_chunks = ranked_chunks[:3]

context = "\n\n".join(
    f"Document section {number}:\n{chunk['text']}"
    for number, chunk in enumerate(top_chunks, start=1)
)

prompt = f"""
You answer questions using only the document sections provided below.

If the answer is not present in the sections, say:
"I could not find that information in the document."

Do not invent facts.

Document sections:
{context}

Question:
{question}

Answer clearly and simply:
"""

models = [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash"
]

for model in models:
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt
            )

            print("\nAnswer:\n")
            print(response.text)
            raise SystemExit

        except errors.ServerError:
            print(f"{model} is temporarily busy. Retrying...")
            time.sleep(5)

print("\nAll Gemini models are temporarily unavailable.")
print("Please wait a few minutes and try again.")