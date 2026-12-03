# Hybrid RAG Knowledge Assistant with Cross-Encoder Reranking & Automated Evaluation

A modular Retrieval-Augmented Generation (RAG) system combining dense semantic embeddings, sparse BM25 lexical search via Reciprocal Rank Fusion (RRF), second-stage cross-encoder reranking, LLM query decomposition, and an interactive Streamlit UI.

## Architecture
- **Ingestion (`ingest.py`):** Chunks PDF documents (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`) with page-level metadata and persists both dense vector embeddings (`BAAI/bge-small-en-v1.5`) and a serialized BM25 lexical index (`bm25_index.pkl`) to disk.
- **Hybrid Retrieval + Reranking (`retriever.py`):** Retrieves top-20 candidates from both dense and sparse indexes, fuses rankings via Reciprocal Rank Fusion (RRF), and reranks the merged candidates down to the top-5 passages using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Grounded Generation (`app.py`):** Decomposes multi-part comparative questions into sub-queries, enforces strict context-only answering with `[source, Page X]` citations, flags conflicting sources across files, and includes exponential backoff for API rate limits.
- **Interactive UI (`ui.py`):** Streamlit web application supporting multi-PDF uploads, one-click index rebuilding, live benchmark metrics, and expandable retrieved-evidence drawers.
- **Evaluation Suite (`generate_eval.py`, `benchmark.py`):** Synthetic QA dataset generator and 2-phase ablation benchmark measuring `Recall@5`, `MRR`, latency, `Faithfulness`, and `Answer Relevancy`.

## Benchmark Results
Evaluated across 12 synthetic QA pairs on a multi-document technical knowledge base:

| Pipeline Variant | Recall@5 | MRR | Faithfulness | Answer Relevancy |
| :--- | :---: | :---: | :---: | :---: |
| **1. Vector Only (Baseline)** | 1.000 | 1.000 | 1.000 | 0.917 |
| **2. Hybrid RRF (Dense + BM25)** | 1.000 | 0.958 | 1.000 | 0.917 |
| **3. Hybrid + Cross-Encoder Rerank** | **1.000** | **1.000** | **1.000** | **0.917** |

## Quickstart
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt