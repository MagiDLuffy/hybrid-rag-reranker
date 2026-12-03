import os
import json
import pickle
import random
from collections import defaultdict
from dotenv import load_dotenv
from openai import OpenAI
import config

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)


def build_eval_dataset(target_count: int = 12):
    with open(config.BM25_PATH, "rb") as f:
        data = pickle.load(f)

    # Group chunks by PDF filename so every PDF is represented
    by_source = defaultdict(list)
    for text, meta in zip(data["texts"], data["metadatas"]):
        if len(text.strip()) > 200:
            by_source[meta["source"]].append((text, meta))

    selected_chunks = []
    sources = list(by_source.keys())
    idx = 0
    while len(selected_chunks) < target_count and sources:
        src = sources[idx % len(sources)]
        if by_source[src]:
            chunk = random.choice(by_source[src])
            by_source[src].remove(chunk)
            selected_chunks.append(chunk)
        else:
            sources.remove(src)
            continue
        idx += 1

    eval_dataset = []
    print(f"Generating {len(selected_chunks)} grounded Q&A pairs across your PDFs...")

    for i, (text, meta) in enumerate(selected_chunks, 1):
        prompt = f"""Based ONLY on the technical excerpt below, generate 1 specific, technical evaluation question and its concise, factual ground-truth answer.
Preserve exact acronyms, register names, opcodes, or hardware terms (e.g., 8051, DPTR, MOVX, FPGA, CLB, RISC, CISC, SFR) in both the question and answer so keyword retrieval can be tested.

Return ONLY valid JSON in this exact format:
{{"question": "...", "ground_truth": "..."}}

Excerpt (Source: {meta['source']}, Page {meta['page']}):
{text}"""

        try:
            res = client.chat.completions.create(
                model=config.LLM_MODEL_NAME,
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = res.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            qa = json.loads(raw)
            if "question" in qa and "ground_truth" in qa:
                eval_dataset.append(qa)
                print(f"[{i}/{len(selected_chunks)}] Added Q from {meta['source']} (p.{meta['page']})")
        except Exception as e:
            print(f"[{i}] Skipped due to parse/API error: {e}")

    with open(config.EVAL_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_dataset, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(eval_dataset)} Q&A pairs to {config.EVAL_DATA_PATH}!")


if __name__ == "__main__":
    build_eval_dataset(target_count=12)