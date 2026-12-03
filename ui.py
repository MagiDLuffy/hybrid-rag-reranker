import os
import json
import time
import subprocess
import sys
import streamlit as st
from openai import RateLimitError
import config

st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding & cross-encoder models...")
def load_rag_pipeline():
    from app import generate_answer, MODEL_NAME
    return generate_answer, MODEL_NAME


generate_answer, MODEL_NAME = load_rag_pipeline()

embed_label = getattr(
    config,
    "EMBEDDING_MODEL",
    getattr(config, "EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5"),
)
rerank_label = getattr(
    config,
    "RERANKER_MODEL",
    getattr(config, "RERANK_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
)

st.title("📚 Hybrid RAG Knowledge Assistant")
st.caption(
    f"Dense Embeddings (`{embed_label}`) + BM25 RRF + Cross-Encoder Reranking (`{rerank_label}`) • Generator: `{MODEL_NAME}`"
)

# --- Sidebar: Document Management & Benchmark Snapshot ---
with st.sidebar:
    st.header("📂 Knowledge Base")

    data_dir = getattr(config, "DATA_DIR", "data")
    os.makedirs(data_dir, exist_ok=True)

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Save & Re-Index PDFs", use_container_width=True):
        for uf in uploaded_files:
            save_path = os.path.join(data_dir, uf.name)
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())

        with st.spinner("Chunking PDFs and rebuilding Vector + BM25 indexes..."):
            result = subprocess.run(
                [sys.executable, "ingest.py"],
                capture_output=True,
                text=True,
            )
        if result.returncode == 0:
            st.success("Indexes updated! Reloading retriever...")
            st.cache_resource.clear()
            st.rerun()
        else:
            st.error(f"Ingestion failed:\n{result.stderr}")

    indexed_pdfs = sorted([f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")])
    st.subheader(f"Indexed PDFs ({len(indexed_pdfs)})")
    if indexed_pdfs:
        for pdf in indexed_pdfs:
            st.markdown(f"- `{pdf}`")
    else:
        st.info("No PDFs found in `data/`. Upload one above.")

    # Display benchmark metrics if benchmark_results.json exists
    if os.path.exists("benchmark_results.json"):
        st.divider()
        st.subheader("📊 Benchmark Metrics")
        try:
            with open("benchmark_results.json", "r", encoding="utf-8") as f:
                bench = json.load(f)
            rerank_stats = bench.get("3. Hybrid + Cross-Encoder Rerank", {})
            c1, c2 = st.columns(2)
            c1.metric("Recall@5", f"{rerank_stats.get('Recall@5', 0):.3f}")
            c2.metric("MRR", f"{rerank_stats.get('MRR', 0):.3f}")
            c3, c4 = st.columns(2)
            c3.metric("Faithfulness", f"{rerank_stats.get('Faithfulness', 0):.3f}")
            c4.metric("Relevancy", f"{rerank_stats.get('Answer_Relevancy', 0):.3f}")
        except Exception:
            pass

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"View Retrieved Evidence ({len(msg['sources'])} chunks • {msg.get('latency', 0):.2f}s)"):
                for idx, chunk in enumerate(msg["sources"], start=1):
                    src = chunk.get("metadata", {}).get("source", "Unknown")
                    page = chunk.get("metadata", {}).get("page", "?")
                    score = chunk.get("rerank_score", chunk.get("score", None))
                    score_str = f" | Score: `{score:.3f}`" if isinstance(score, (int, float)) else ""
                    st.markdown(f"**#{idx} — `{src}` (Page {page}){score_str}**")
                    st.caption(chunk.get("text", ""))
                    if idx < len(msg["sources"]):
                        st.divider()

user_prompt = st.chat_input("Ask a question about your documents...")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, reranking, and verifying sources..."):
            t0 = time.perf_counter()
            try:
                answer, top_chunks = generate_answer(user_prompt)
                elapsed = time.perf_counter() - t0
                st.markdown(answer)

                if top_chunks:
                    with st.expander(f"View Retrieved Evidence ({len(top_chunks)} chunks • {elapsed:.2f}s)"):
                        for idx, chunk in enumerate(top_chunks, start=1):
                            src = chunk.get("metadata", {}).get("source", "Unknown")
                            page = chunk.get("metadata", {}).get("page", "?")
                            score = chunk.get("rerank_score", chunk.get("score", None))
                            score_str = f" | Score: `{score:.3f}`" if isinstance(score, (int, float)) else ""
                            st.markdown(f"**#{idx} — `{src}` (Page {page}){score_str}**")
                            st.caption(chunk.get("text", ""))
                            if idx < len(top_chunks):
                                st.divider()

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": top_chunks,
                        "latency": elapsed,
                    }
                )
            except RateLimitError:
                err_msg = "⚠️ Gemini Free Tier rate limit reached. Please wait ~60 seconds and ask again."
                st.warning(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})
            except Exception as e:
                err_msg = f"❌ Error: {e}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})