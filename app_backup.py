import os
import json
import math
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="My PDF AI Assistant",
    page_icon="📘"
)

st.title("📘 My PDF AI Assistant")
st.write("Ask questions about your uploaded study document.")

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error("API key not found. Set GEMINI_API_KEY in the terminal first.")
    st.stop()

client = genai.Client(api_key=api_key)

with open("documents/embedded_chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0

    return dot_product / (magnitude_a * magnitude_b)


question = st.text_input(
    "Ask a question:",
    placeholder="What is the main topic of this document?"
)

if st.button("Ask AI") and question:

    with st.spinner("Searching the document and generating an answer..."):

        query_result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=question,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY"
            )
        )

        query_embedding = query_result.embeddings[0].values

        ranked_chunks = []

        for chunk in chunks:
            score = cosine_similarity(
                query_embedding,
                chunk["embedding"]
            )

            ranked_chunks.append({
                "score": score,
                "text": chunk["text"]
            })

        ranked_chunks.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        top_chunks = ranked_chunks[:3]

        context = "\n\n".join(
            chunk["text"] for chunk in top_chunks
        )

        prompt = f"""
Answer the question using only the document context below.

If the answer is not present, say:
"I could not find that information in the document."

Do not invent facts.

Document context:
{context}

Question:
{question}

Answer clearly and simply:
"""

        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )

        st.subheader("Answer")
        st.write(response.text)

        with st.expander("View retrieved document sections"):
            for number, chunk in enumerate(top_chunks, start=1):
                st.write(f"Section {number}")
                st.write(chunk["text"])