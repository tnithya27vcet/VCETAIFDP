import os
import streamlit as st

from rag.config import DOCS_DIR, INDEX_DIR, LLM_PROVIDER, TOP_K
from rag.generator import answer
from rag.indexer import build_index
from rag.retriever import HybridRetriever

st.set_page_config(page_title="DocMate", page_icon="📚")
st.title("DocMate — Course PDF Assistant")


@st.cache_resource
def get_retriever() -> HybridRetriever:
    """Cache the HybridRetriever across Streamlit reruns."""
    return HybridRetriever(INDEX_DIR)


def index_exists() -> bool:
    return (
        os.path.exists(os.path.join(INDEX_DIR, "faiss.index"))
        and os.path.exists(os.path.join(INDEX_DIR, "chunks.json"))
    )


# --- Sidebar ---
with st.sidebar:
    st.header("Course PDFs")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Build index"):
        if uploaded_files:
            os.makedirs(DOCS_DIR, exist_ok=True)
            for uf in uploaded_files:
                dest = os.path.join(DOCS_DIR, uf.name)
                with open(dest, "wb") as f:
                    f.write(uf.getbuffer())

        try:
            with st.spinner("Indexing PDFs..."):
                num_chunks, _ = build_index(DOCS_DIR, INDEX_DIR)
            get_retriever.clear()
            st.success(f"Indexed {num_chunks} chunks.")
        except Exception as exc:
            st.error(f"Could not build index: {exc}")

    st.subheader("PDFs in docs/")
    if os.path.isdir(DOCS_DIR):
        pdfs = sorted(f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf"))
        if pdfs:
            for pdf in pdfs:
                st.write(f"- {pdf}")
        else:
            st.caption("No PDFs found.")
    else:
        st.caption("No docs/ folder yet.")

    st.divider()
    top_k = st.slider("Number of chunks (k)", min_value=2, max_value=8, value=TOP_K)

    default_idx = 1 if LLM_PROVIDER.lower() == "groq" else 0
    provider_label = st.radio("LLM Provider", ["Ollama", "Groq"], index=default_idx)
    provider = provider_label.lower()


# --- Main Chat Area ---
if not index_exists():
    st.info("No index exists yet. Please upload PDFs in the sidebar and click **Build index**.")
    st.stop()

# Ensure retriever is cached and ready
try:
    _ = get_retriever()
except Exception as exc:
    st.error(f"Failed to load index: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for i, s in enumerate(msg["sources"], start=1):
                    st.markdown(f"**[{i}] {s['source']} (page {s['page']})**")
                    st.caption(s.get("text", "")[:300])

if prompt := st.chat_input("Ask a question about your course PDFs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and generating answer..."):
                ans, srcs = answer(prompt, k=top_k, provider=provider)
            st.markdown(ans)
            if srcs:
                with st.expander("Sources"):
                    for i, s in enumerate(srcs, start=1):
                        st.markdown(f"**[{i}] {s['source']} (page {s['page']})**")
                        st.caption(s.get("text", "")[:300])
            st.session_state.messages.append(
                {"role": "assistant", "content": ans, "sources": srcs}
            )
        except Exception as exc:
            st.error(f"Error: {exc}")
