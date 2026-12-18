import os
import json
from google import genai
from google.genai import types

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    print("API key not found.")
    raise SystemExit

client = genai.Client(api_key=api_key)

with open("documents/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [chunk["text"] for chunk in chunks]

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=texts,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_DOCUMENT"
    )
)

embedded_chunks = []

for chunk, embedding in zip(chunks, result.embeddings):
    embedded_chunks.append({
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "embedding": embedding.values
    })

with open("documents/embedded_chunks.json", "w", encoding="utf-8") as file:
    json.dump(embedded_chunks, file)

print(f"Created embeddings for {len(embedded_chunks)} chunks.")
print("Saved to documents/embedded_chunks.json")