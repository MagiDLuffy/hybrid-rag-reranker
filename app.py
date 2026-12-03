import os
import json
import time
import httpx
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, RateLimitError, APIStatusError
import config
from retriever import retrieve_and_rerank

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    http_client=httpx.Client(
        limits=httpx.Limits(max_keepalive_connections=0),
        timeout=60.0,
    ),
)


def call_llm_safe(prompt: str, max_retries: int = 3) -> str:
    """Calls Gemini with backoff for transient 429/503 or connection errors."""
    for attempt in range(1, max_retries + 1):
        try:
            res = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return (res.choices[0].message.content or "").strip()

        except (APIConnectionError, RateLimitError):
            if attempt == max_retries:
                raise
            wait = 10 * attempt
            print(f"[Rate limit / connection drop] Waiting {wait}s before retry ({attempt}/{max_retries})...")
            time.sleep(wait)

        except APIStatusError as e:
            if e.status_code in (429, 503) and attempt < max_retries:
                wait = 10 * attempt
                print(f"[HTTP {e.status_code}] Waiting {wait}s before retry ({attempt}/{max_retries})...")
                time.sleep(wait)
            else:
                raise

    return ""


def needs_decomposition(query: str) -> bool:
    """Only decompose multi-part or comparative questions to save 50% of LLM calls."""
    q_lower = query.lower()
    comparative_markers = (" vs ", "versus", "compare", "difference between", " and ", " both ")
    return len(query.split()) > 10 and any(m in q_lower for m in comparative_markers)


def decompose_query(query: str) -> list[str]:
    """Breaks complex/comparative questions into focused sub-queries."""
    if not needs_decomposition(query):
        return [query]

    prompt = f"""Break the following user question into 1 to 3 concise, standalone search queries to retrieve all necessary facts from a technical knowledge base.
Return ONLY a valid JSON list of strings, nothing else.

Question: {query}"""

    try:
        raw = call_llm_safe(prompt)
        raw = raw.replace("```json", "").replace("```", "").strip()
        sub_queries = json.loads(raw)
        if isinstance(sub_queries, list) and sub_queries:
            return sub_queries[:3]
    except RateLimitError:
        raise
    except Exception:
        pass
    return [query]


def generate_answer(query: str):
    sub_queries = decompose_query(query)

    seen_texts = set()
    top_chunks = []
    per_query_k = 3 if len(sub_queries) > 1 else config.TOP_N

    for sq in sub_queries:
        results = retrieve_and_rerank(sq, top_n=per_query_k)
        for chunk in results:
            if chunk["text"] not in seen_texts:
                seen_texts.add(chunk["text"])
                top_chunks.append(chunk)

    context_block = "\n\n".join(
        [
            f"[{c['metadata']['source']}, Page {c['metadata']['page']}]\n{c['text']}"
            for c in top_chunks
        ]
    )

    prompt = f"""Answer the user's question using ONLY the context provided below.
If the answer is not contained in the context, state that you do not have enough information.
If two sources provide conflicting information, explicitly present both versions with their citations instead of choosing only one.
Cite the source filename and page number when referencing facts.

Context:
{context_block}

Question: {query}"""

    answer = call_llm_safe(prompt)
    return answer, top_chunks


if __name__ == "__main__":
    print(f"RAG Assistant ready (Model: {MODEL_NAME})")
    while True:
        user_query = input("\nAsk a question (or type 'exit'): ")
        if user_query.strip().lower() == "exit":
            break
        if not user_query.strip():
            continue
        try:
            answer, _ = generate_answer(user_query)
            print(f"\nAnswer:\n{answer}")
        except RateLimitError as e:
            print(f"\n[Quota Exceeded] {e.message}\nWait 60 seconds and try again.")