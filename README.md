# PDF AI Assistant (RAG with Gemini & Streamlit)

An interactive Retrieval-Augmented Generation (RAG) web application that lets you upload multiple PDF documents, ask questions in a chat interface, and receive grounded answers with page-level source citations.

## Features

- **Multi-PDF Upload**: Upload and process multiple PDF files at once.
- **Semantic Search**: Embeds document chunks and retrieves the top 3 most relevant sections per question using cosine similarity.
- **Grounded Answers**: Instructs Gemini to answer strictly from the retrieved context and clearly state when information is not in the documents.
- **Source Citations**: Displays an expandable **Sources used** section under each answer with the source filename, page number, and extracted text.
- **Chat History & Clear Chat**: Preserves conversation history in `st.session_state` with a **Clear chat** button that keeps uploaded PDFs and embeddings intact.

## Technologies Used

- **Streamlit** — Interactive chat UI and session state management
- **Google GenAI (`google-genai`)** — `gemini-embedding-001` for embeddings and Gemini Flash models for answer generation
- **pypdf** — Page-by-page PDF text extraction

## How the RAG Pipeline Works

1. **Extract & Chunk**: Each uploaded PDF is read page by page, splitting text into overlapping 1,000-character chunks (200-character overlap) tagged with the filename and page number.
2. **Embed**: All chunks are embedded together using `gemini-embedding-001` (`RETRIEVAL_DOCUMENT`).
3. **Retrieve**: Each user question is embedded (`RETRIEVAL_QUERY`) and compared against all stored chunk embeddings via cosine similarity to select the top 3 chunks.
4. **Generate**: The top 3 chunks are passed as context to Gemini, which generates an answer and displays the exact sources used.

## Installation

1. Clone the repository and navigate to the project folder:
   ```bash
   git clone <your-repo-url>
   cd llm-project
   ```
2. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuring `GEMINI_API_KEY` Safely

Never commit your API key to GitHub. Choose one of the following methods:

- **Option 1 — Streamlit Secrets (recommended for local dev)**:
  Create `.streamlit/secrets.toml` (already listed in `.gitignore`) with:
  ```toml
  GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
  ```
- **Option 2 — Environment Variable**:
  ```powershell
  $env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
  ```

## Running the App

```bash
streamlit run app.py
```

## Example Questions

- *"What is the main topic of these documents?"*
- *"Summarize the key findings on page 3."*
- *"What recommendations are mentioned in the report?"*

## Future Improvements

- Persistent vector store (e.g., Chroma or FAISS) to avoid re-embedding on restart
- Support for additional file formats (DOCX, TXT, Markdown)
- Configurable chunk size, overlap, and top-k retrieval count in the sidebar

## Deploy a Public Online Version

You can deploy this app publicly using **Streamlit Community Cloud**:

1. Push your repository to GitHub (making sure `.streamlit/secrets.toml` is **not** committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select `cheetah1306/pdf-ai-assistant`, branch `master`, and main file path `app.py`.
4. Open **Advanced settings** → **Secrets** (or **App settings** → **Secrets** after deploying) and add your key privately:
   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   ```
5. Click **Deploy**—anyone with the app URL can now use it without your API key being exposed in GitHub.

## License

This project is licensed under the [MIT License](LICENSE).
