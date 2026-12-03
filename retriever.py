import re
import pickle
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
import config

# Load models, ChromaDB, and BM25 index once at startup
embed_model = SentenceTransformer(config.EMBED_MODEL_NAME)
reranker = CrossEncoder(config.RERANK_MODEL_NAME)
chroma_client = chromadb.PersistentClient(path=config.DB_PATH)
collection = chroma_client.get_collection(name=config.COLLECTION_NAME)

with open(config.BM25_PATH, "rb") as f:
    bm25_data = pickle.load(f)

bm25_index = bm25_data["bm25"]
corpus_ids = bm25_data["ids"]
corpus_texts = bm25_data["texts"]
corpus_metadatas = bm25_data["metadatas"]
id_to_doc = {
    corpus_ids[i]: {"text": corpus_texts[i], "metadata": corpus_metadatas[i]}
    for i in range(len(corpus_ids))
}


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(ranked_lists, k=config.RRF_K):
    rrf_scores = {}
    for doc_list in ranked_lists:
        for rank, doc_id in enumerate(doc_list):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in sorted_ids]


def retrieve_and_rerank(
    query: str,
    initial_k: int = config.INITIAL_K,
    top_n: int = config.TOP_N,
    mode: str = "hybrid",
    use_reranker: bool = True
):
    # Stage 1A: Dense Vector Search
    vector_ids = []
    if mode in ("hybrid", "vector"):
        query_vec = embed_model.encode([query], normalize_embeddings=True).tolist()
        n_res = min(initial_k, len(corpus_ids))
        vec_results = collection.query(query_embeddings=query_vec, n_results=n_res)
        vector_ids = vec_results["ids"][0]

    # Stage 1B: Sparse BM25 Keyword Search
    bm25_ids = []
    if mode in ("hybrid", "bm25"):
        tokenized_query = tokenize(query)
        bm25_scores = bm25_index.get_scores(tokenized_query)
        top_bm25_idx = np.argsort(bm25_scores)[::-1][:initial_k]
        bm25_ids = [corpus_ids[i] for i in top_bm25_idx if bm25_scores[i] > 0]

    # Fuse rankings via RRF
    if mode == "hybrid":
        fused_ids = reciprocal_rank_fusion([vector_ids, bm25_ids])[:initial_k]
    elif mode == "vector":
        fused_ids = vector_ids[:initial_k]
    else:
        fused_ids = bm25_ids[:initial_k]

    if not fused_ids:
        return []

    candidates = [id_to_doc[doc_id]["text"] for doc_id in fused_ids]
    candidate_meta = [id_to_doc[doc_id]["metadata"] for doc_id in fused_ids]

    # Stage 2: Cross-Encoder Reranking
    if not use_reranker:
        return [
            {"text": candidates[i], "metadata": candidate_meta[i], "score": 0.0}
            for i in range(min(top_n, len(candidates)))
        ]

    pairs = [(query, doc) for doc in candidates]
    scores = reranker.predict(pairs)
    ranked_indices = np.argsort(scores)[::-1][:top_n]

    return [
        {
            "text": candidates[i],
            "metadata": candidate_meta[i],
            "score": float(scores[i])
        }
        for i in ranked_indices
    ]