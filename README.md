# Context-Aware RAG Chatbot

A conversational chatbot that answers questions from your own documents using
Retrieval-Augmented Generation (RAG). Remembers conversation history so
follow-up questions work, and runs on Google's free-tier Gemini API.

## Setup

1. Get a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```
4. Paste your API key into the sidebar.

## Usage

1. Upload documents (`.txt`, `.md`, `.pdf`, `.docx`) in the sidebar.
2. Click **Build / rebuild vector store**.
3. Ask questions in the chat. Follow-up questions ("what about it?") work —
   past questions get rewritten into standalone ones before searching.
4. Adjust **k** (chunks retrieved per question) or toggle **Show retrieved
   sources** in the sidebar as needed.
5. Rebuilding the vector store with new documents automatically clears the
   conversation, since old context no longer applies.

## How it works

```
upload docs → split into chunks → embed (Gemini) → FAISS vector store
                                                          │
question → rewrite using history → similarity search (top-k chunks)
                                                          │
                              chunks + question → Gemini → answer
```

- **Embeddings**: `models/gemini-embedding-001`
- **Chat model**: `gemini-2.5-flash`
- **Vector store**: FAISS, persisted to `vectorstore/` on disk
- **Memory**: a plain list in `st.session_state`

## Notes

- Each question makes **two** Gemini API calls (one to rewrite the question
  using history, one to generate the answer) — relevant if you hit the free
  tier's rate limit.
- The API key is entered per-session in the sidebar, not stored anywhere —
  anyone running this project uses their own free quota.
- `vectorstore/` is created automatically on first build; delete it to start
  over from scratch.
