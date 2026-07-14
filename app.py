import os
import tempfile
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader

STORE_DIR = "vectorstore"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"

st.set_page_config(page_title="RAG Chatbot (Gemini)", page_icon="💬", layout="wide")

# -------------------------------------------
# Sidebar: API key, corpus upload, settings
# -------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")

    if st.session_state.get("show_build_success"):
        st.success("Vector store rebuilt. Conversation cleared for the new documents.")
        st.session_state.show_build_success = False

    api_key = st.text_input(
        "API key (Gemini)",
        type="password",
        help="Get a free key at https://aistudio.google.com/apikey.",
    )

    st.divider()
    st.subheader("🎓 Knowledge base")

    uploaded_files = st.file_uploader(
        "Upload documents to add to the knowledge base",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True
    )

    build_clicked = st.button("Build / rebuild vector store", use_container_width=True)

    st.divider()
    k = st.slider("Chunks to retrieve per question (k)", 1, 8, 4)
    show_sources = st.checkbox("Show retrieved sources", value=True)

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


LOADERS = {".txt": TextLoader, ".md": TextLoader, ".pdf": PyPDFLoader, ".docx": Docx2txtLoader}


def load_uploaded_file(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    loader_cls = LOADERS.get(suffix)
    if loader_cls is None:
        return []
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        docs = loader_cls(tmp_path).load()
    finally:
        os.remove(tmp_path)
    return docs


def build_vectorstore(files, api_key):
    all_docs = []
    for f in files:
        all_docs.extend(load_uploaded_file(f))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(STORE_DIR)
    return vectorstore


@st.cache_resource(show_spinner=False)
def load_vectorstore(_api_key):   # (leading underscore = "don't hash this arg").
    if not os.path.exists(STORE_DIR):
        return None
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, api_key=_api_key)
    return FAISS.load_local(STORE_DIR, embeddings, allow_dangerous_deserialization=True)


if build_clicked:
    if not api_key:
        st.sidebar.error("Add your Gemini API key first.")
    elif not uploaded_files:
        st.sidebar.error("Upload at least one document first.")
    else:
        with st.spinner("Embedding documents and building the vector store..."):
            build_vectorstore(uploaded_files, api_key)
        st.cache_resource.clear()
        st.session_state.chat_history = []
        st.session_state.show_build_success = True
        st.rerun()


# --------------------
# Manual RAG + memory 
# --------------------
def rewrite_question(llm, question, history):  
    if not history:
        return question

    history_text = "\n".join(f"Q: {h['question']}\nA: {h['answer']}" for h in history)

    prompt = f"""Given this conversation history:
    {history_text}

    Rewrite the new question so it can be understood WITHOUT the history.
    Only output the rewritten question, nothing else.

    New question: {question}
    Standalone question:"""

    return llm.invoke(prompt).content.strip()

def answer_question(llm, vectorstore, question, history, k):
    standalone_question = rewrite_question(llm, question, history)
    relevant_chunks = vectorstore.similarity_search(standalone_question, k=k)
    context_text = "\n\n".join(chunk.page_content for chunk in relevant_chunks)

    prompt = f"""You are answering a question using the context below, which was
    retrieved from the user's own documents.

    - Base your answer on the context.
    - You may summarize, describe patterns, or make reasonable inferences from
    what's in the context (for example, if the context is a list of titles,
    you can describe what kind of list it appears to be).
    - Only say you don't know if the context is genuinely unrelated to the
    question -- don't refuse just because no single sentence states the
    answer word-for-word.

    Context:
    {context_text}

    Question: {standalone_question}

    Answer:"""

    answer = llm.invoke(prompt).content
    return answer, relevant_chunks

# ---------------
# Main chat area
# ---------------
st.caption(
    "Ask questions about your documents. Powered by Google's free-tier Gemini models — no paid API required.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # for display: list of {"question","answer","sources"}

if not api_key:
    st.info(
        '''Enter your Gemini API key in the sidebar to get started. 
        It's free — grab one at https://aistudio.google.com/apikey'''
    )
    st.stop()

vectorstore = load_vectorstore(api_key)

if vectorstore is None:
    st.warning(
        "No vector store found yet. Upload documents in the sidebar and click **Build / rebuild vector store**."
    )
    st.stop()

llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2, api_key=api_key)

# Render prior turns
for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        if show_sources and turn.get("sources"):
            with st.expander("Sources used"):
                for i, doc in enumerate(turn["sources"], start=1):
                    src = doc.metadata.get("source", "unknown")
                    st.markdown(f"**Source {i}** — `{src}`")
                    st.text(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))

# New user input
user_input = st.chat_input("Ask something about your documents...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, sources = answer_question(llm, vectorstore, user_input, st.session_state.chat_history, k)
            except Exception as e:
                answer = ("Something went wrong calling Gemini. Double-check your API key and quota."
                        f"Details: {e}")
                
                sources = []
            st.markdown(answer)
            if show_sources and sources:
                with st.expander("Sources used"):
                    for i, doc in enumerate(sources, start=1):
                        src = doc.metadata.get("source", "unknown")
                        st.markdown(f"**Source {i}** — `{src}`")
                        st.text(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))

    st.session_state.chat_history.append({"question": user_input, "answer": answer, "sources": sources}) 
