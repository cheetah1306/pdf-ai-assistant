import os
import io
import math
import time

import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types, errors


st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📘"
)

st.title("📘 PDF AI Assistant")
st.write("Upload a PDF and ask questions about its contents.")

api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")

if not api_key:
    st.error("API key not found. Set GEMINI_API_KEY in the terminal first.")
    st.stop()

client = genai.Client(api_key=api_key)

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0

    return dot_product / (magnitude_a * magnitude_b)


def read_and_chunk_pdf(pdf_bytes, filename):
    reader = PdfReader(io.BytesIO(pdf_bytes))

    chunk_size = 1000
    overlap = 200
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        start = 0

        while start < len(page_text):
            end = start + chunk_size
            text = page_text[start:end].strip()

            if text:
                chunks.append({
                    "filename": filename,
                    "page": page_number,
                    "text": text
                })

            start += chunk_size - overlap

    return chunks


if uploaded_files:

    st.success(f"Uploaded {len(uploaded_files)} PDF(s): {', '.join(f.name for f in uploaded_files)}")

    if st.button("Process PDFs", width="stretch"):

        with st.spinner("Reading and processing the PDFs..."):

            document_chunks = []
            for uploaded_file in uploaded_files:
                pdf_bytes = uploaded_file.getvalue()
                document_chunks.extend(read_and_chunk_pdf(pdf_bytes, uploaded_file.name))

            embedding_result = client.models.embed_content(
                model="gemini-embedding-001",
                contents=[chunk["text"] for chunk in document_chunks],
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"
                )
            )

            st.session_state.document_chunks = document_chunks
            st.session_state.embeddings = [
                embedding.values
                for embedding in embedding_result.embeddings
            ]

            st.session_state.document_name = ", ".join(f.name for f in uploaded_files)

        st.success(
            f"PDFs processed successfully: {len(document_chunks)} sections found across {len(uploaded_files)} file(s)."
        )


if "document_chunks" in st.session_state:

    st.divider()

    col1, col2 = st.columns([4, 1])
    with col1:
        st.subheader(
            f"Ask questions about {st.session_state.document_name}"
        )
    with col2:
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("sources"):
                with st.expander("Sources used"):
                    for number, source in enumerate(message["sources"], start=1):
                        st.write(f"Source {number} ({source['filename']}, Page {source['page']})")
                        st.write(source["text"])

    if question := st.chat_input("What is the main topic of this document?"):
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the PDF and generating an answer..."):

                query_result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=question,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_QUERY"
                    )
                )

                query_embedding = query_result.embeddings[0].values

                ranked_chunks = []

                for chunk, embedding in zip(
                    st.session_state.document_chunks,
                    st.session_state.embeddings
                ):
                    score = cosine_similarity(
                        query_embedding,
                        embedding
                    )

                    ranked_chunks.append({
                        "score": score,
                        "filename": chunk["filename"],
                        "page": chunk["page"],
                        "text": chunk["text"]
                    })

                ranked_chunks.sort(
                    key=lambda item: item["score"],
                    reverse=True
                )

                top_chunks = ranked_chunks[:3]

                context = "\n\n".join(
                    f"[File: {chunk['filename']}, Page {chunk['page']}] {chunk['text']}"
                    for chunk in top_chunks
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

                models = [
                    "gemini-3.6-flash",
                    "gemini-3.5-flash-lite",
                    "gemini-3.8-flash"
                ]

                response = None

                for model in models:
                    try:
                        response = client.models.generate_content(
                            model=model,
                            contents=prompt
                        )
                        break

                    except errors.ServerError:
                        time.sleep(3)

                if response is None:
                    st.error(
                        "The AI service is temporarily busy. Please try again."
                    )
                else:
                    st.write(response.text)

                    sources = [
                        {
                            "filename": chunk["filename"],
                            "page": chunk["page"],
                            "text": chunk["text"]
                        }
                        for chunk in top_chunks
                    ]
                    with st.expander("Sources used"):
                        for number, source in enumerate(sources, start=1):
                            st.write(f"Source {number} ({source['filename']}, Page {source['page']})")
                            st.write(source["text"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.text,
                        "sources": sources
                    })