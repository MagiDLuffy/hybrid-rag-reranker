import os
import re
import json
import time
import pickle
import numpy as np
import httpx
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, RateLimitError, APIStatusError
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

load_dotenv()

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EVAL_PATH = DATA_DIR / "eval_dataset.json"
BM25_PKL_PATH = BASE_DIR / "bm25_index.pkl"

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = None  # Auto-detected from your API key on first call

INITIAL_K = 20
TOP_N = 5

# Fresh TCP connection per request prevents RemoteProtocolError after backoff sleeps
llm_client = OpenAI(
    api_key=os.environ.get("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    http_client=httpx.Client(
        limits=httpx.Limits(max_keepalive_connections=0),
        timeout=60.0,
    ),
)


def get_working_gemini_model() -> str:
    """Selects the fastest high-throughput Gemini model available on your API key."""
    global GEMINI_MODEL
    if GEMINI_MODEL:
        return GEMINI_MODEL

    preferred = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]
    try:
        available = [m.id.replace("models/", "") for m in llm_client.models.list().data]
        for candidate in preferred:
            if candidate in available:
                GEMINI_MODEL = candidate
                print(f"Using Gemini model: {GEMINI_MODEL}")
                return GEMINI_MODEL

        for m_id in available:
            if any(tag in m_id for tag in ("flash", "hydrogen")) and not any(
                skip in m_id for skip in ("tts", "live", "image", "omni")
            ):
                GEMINI_MODEL = m_id
                print(f"Using Gemini model: {GEMINI_MODEL}")
                return GEMINI_MODEL
    except Exception as e:
        print(f"Model list lookup failed ({e}), falling back to gemini-3.5-flash-lite")

    GEMINI_MODEL = "gemini-3.5-flash-lite"
    return GEMINI_MODEL


def call_gemini_safe(prompt: str, max_retries: int = 6) -> str:
    """Paced Gemini call with clean connection & rate-limit retry handling."""
    model_name = get_working_gemini_model()
    time.sleep(4.5)  # Proactive pacing to stay within Free Tier RPM

    # Omit reasoning_effort so each model uses its valid default without 400 errors
    kwargs = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }

    for attempt in range(1, max_retries + 1):
        try:
            res = llm_client.chat.completions.create(**kwargs)
            return (res.choices[0].message.content or "").strip()

        except (APIConnectionError, RateLimitError):
            wait = 15 * attempt
            print(f"    [Connection / Rate limit] Waiting {wait}s before retry ({attempt}/{max_retries})...")
            time.sleep(wait)

        except APIStatusError as e:
            if e.status_code in (429, 503):
                wait = 15 * attempt
                print(f"    [HTTP {e.status_code}] Waiting {wait}s before retry ({attempt}/{max_retries})...")
                time.sleep(wait)
            else:
                body = getattr(e, "body", None) or e.message
                print(f"    [Fatal HTTP {e.status_code}]: {body}")
                raise

    raise RuntimeError("Max retries exceeded in call_gemini_safe")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_chunks_and_bm25():
    """Loads persisted chunks & BM25 index from bm25_index.pkl (or builds from data/*.pdf)."""
    if BM25_PKL_PATH.exists():
        with open(BM25_PKL_PATH, "rb") as f:
            obj = pickle.load(f)

        if isinstance(obj, dict):
            chunks = obj.get("chunks") or obj.get("documents") or obj.get("texts")
            bm25 = obj.get("bm25") or obj.get("index")
        elif isinstance(obj, tuple) and len(obj) == 2:
            bm25, chunks = obj
        else:
            raise ValueError(f"Unsupported bm25_index.pkl structure: {type(obj)}")

        if chunks and isinstance(chunks[0], dict):
            chunks = [c.get("text") or c.get("page_content") or str(c) for c in chunks]

        if bm25 is None:
            bm25 = BM25Okapi([tokenize(c) for c in chunks])

        return chunks, bm25

    from pypdf import PdfReader

    chunks = []
    for pdf_file in sorted(DATA_DIR.glob("*.pdf")):
        reader = PdfReader(str(pdf_file))
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        start = 0
        while start < len(full_text):
            chunk = full_text[start : start + 1000].strip()
            if chunk:
                chunks.append(chunk)
            start += 850  # 1000 chunk size - 150 overlap

    bm25 = BM25Okapi([tokenize(c) for c in chunks])
    return chunks, bm25


def rrf_fuse(vec_indices: list[int], bm25_indices: list[int], k: int = 60, top_n: int = 20) -> list[int]:
    """Reciprocal Rank Fusion combining dense and sparse rankings."""
    scores: dict[int, float] = {}
    for rank, idx in enumerate(vec_indices):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(bm25_indices):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return [idx for idx, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]]


def compute_retrieval_metrics(retrieved_chunks: list[str], ground_truth: str, context_hint: str = "") -> tuple[int, float]:
    """Computes Recall@5 and MRR using key-term overlap against ground truth / source context."""
    target = (context_hint or ground_truth).lower()
    target_tokens = {w for w in re.findall(r"\w+", target) if len(w) > 3}
    if not target_tokens:
        target_tokens = set(re.findall(r"\w+", target))

    for rank, chunk in enumerate(retrieved_chunks[:TOP_N], start=1):
        chunk_tokens = set(re.findall(r"\w+", chunk.lower()))
        overlap = len(target_tokens & chunk_tokens) / max(len(target_tokens), 1)
        if overlap >= 0.35:
            return 1, round(1.0 / rank, 4)

    return 0, 0.0


def generate_grounded_answer(question: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(f"[Chunk {i+1}]\n{c}" for i, c in enumerate(contexts))
    prompt = f"""Answer the question strictly using ONLY the provided context.
If the context does not contain the answer, respond exactly with: "I cannot answer this based on the provided documents."

Context:
{context_block}

Question: {question}
Answer:"""
    return call_gemini_safe(prompt)


def judge_faithfulness_and_relevancy(question: str, answer: str, contexts: list[str]) -> tuple[float, float]:
    context_block = "\n\n---\n\n".join(contexts)
    prompt = f"""You are an impartial RAG evaluator. Score the generated answer on two metrics from 0.0 to 1.0:
1. faithfulness: Are all claims in the answer strictly supported by the context? (If the answer abstains because info is missing, score 1.0)
2. answer_relevancy: Does the answer directly and completely address the user's question?

Return ONLY valid JSON in this exact format, with no markdown fences:
{{"faithfulness": 0.0, "answer_relevancy": 0.0}}

Question: {question}
Context:
{context_block}
Answer: {answer}"""

    raw = call_gemini_safe(prompt)
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
        return float(data.get("faithfulness", 0.0)), float(data.get("answer_relevancy", 0.0))
    except Exception:
        return 0.0, 0.0


def run_benchmark():
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at: {EVAL_PATH}")

    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    chunks, bm25 = load_chunks_and_bm25()
    print(f"Loaded {len(chunks)} chunks and {len(eval_data)} evaluation questions.")

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    reranker = CrossEncoder(RERANK_MODEL_NAME)

    chunk_embeddings = embedder.encode(chunks, normalize_embeddings=True, show_progress_bar=False)

    def retrieve_vector(query: str, top_k: int = TOP_N) -> list[int]:
        q_emb = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = np.dot(chunk_embeddings, q_emb)
        return np.argsort(sims)[::-1][:top_k].tolist()

    def retrieve_bm25(query: str, top_k: int = INITIAL_K) -> list[int]:
        scores = bm25.get_scores(tokenize(query))
        return np.argsort(scores)[::-1][:top_k].tolist()

    def retrieve_hybrid(query: str) -> list[int]:
        vec_ids = retrieve_vector(query, top_k=INITIAL_K)
        bm25_ids = retrieve_bm25(query, top_k=INITIAL_K)
        return rrf_fuse(vec_ids, bm25_ids, top_n=TOP_N)

    def retrieve_hybrid_rerank(query: str) -> list[int]:
        vec_ids = retrieve_vector(query, top_k=INITIAL_K)
        bm25_ids = retrieve_bm25(query, top_k=INITIAL_K)
        candidates = rrf_fuse(vec_ids, bm25_ids, top_n=INITIAL_K)
        pairs = [(query, chunks[idx]) for idx in candidates]
        scores = reranker.predict(pairs)
        ranked = [idx for idx, _ in sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)]
        return ranked[:TOP_N]

    pipelines = [
        ("1. Vector Only (Baseline)", retrieve_vector),
        ("2. Hybrid (Vector + BM25 RRF)", retrieve_hybrid),
        ("3. Hybrid + Cross-Encoder Rerank", retrieve_hybrid_rerank),
    ]

    summary = {}

    # PHASE 1: Fast Retrieval Benchmark (0 LLM API calls)
    for name, fn in pipelines:
        print(f"\n=== Retrieval Eval: {name} ===")
        recalls, mrrs, latencies = [], [], []

        for idx, item in enumerate(eval_data, start=1):
            q = item.get("question") or item.get("query")
            gt = item.get("ground_truth") or item.get("answer") or ""
            ctx_hint = item.get("context") or (item.get("contexts")[0] if item.get("contexts") else "")

            t0 = time.perf_counter()
            top_ids = fn(q)
            dt_ms = (time.perf_counter() - t0) * 1000

            retrieved_texts = [chunks[i] for i in top_ids]
            r5, mrr = compute_retrieval_metrics(retrieved_texts, gt, ctx_hint)
            recalls.append(r5)
            mrrs.append(mrr)
            latencies.append(dt_ms)

        summary[name] = {
            "Recall@5": round(float(np.mean(recalls)), 3),
            "MRR": round(float(np.mean(mrrs)), 3),
            "Avg_Latency_ms": round(float(np.mean(latencies)), 1),
        }
        print(
            f"  Avg Recall@5 = {summary[name]['Recall@5']:.3f} | "
            f"Avg MRR = {summary[name]['MRR']:.3f} | "
            f"Avg Latency = {summary[name]['Avg_Latency_ms']}ms"
        )

    # PHASE 2: End-to-End Generation & Judge on Final Pipeline
    final_name = "3. Hybrid + Cross-Encoder Rerank"
    print(f"\n=== Generation & Judge Eval: {final_name} ===")
    faith_scores, rel_scores = [], []

    for idx, item in enumerate(eval_data, start=1):
        q = item.get("question") or item.get("query")
        top_ids = retrieve_hybrid_rerank(q)
        retrieved_texts = [chunks[i] for i in top_ids]

        ans = generate_grounded_answer(q, retrieved_texts)
        faith, rel = judge_faithfulness_and_relevancy(q, ans, retrieved_texts)
        faith_scores.append(faith)
        rel_scores.append(rel)

        print(f"  [{idx}/{len(eval_data)}] Faith={faith:.2f} | Relevancy={rel:.2f}")

    summary[final_name]["Faithfulness"] = round(float(np.mean(faith_scores)), 3)
    summary[final_name]["Answer_Relevancy"] = round(float(np.mean(rel_scores)), 3)

    # Save & Print Final Report
    report_path = BASE_DIR / "benchmark_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL BENCHMARK SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nSaved full results to: {report_path}")


if __name__ == "__main__":
    run_benchmark()