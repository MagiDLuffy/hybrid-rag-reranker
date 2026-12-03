import os
import re
import glob
import pickle
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import config


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def run_ingestion():
    pdf_files = glob.glob(os.path.join(config.DATA_DIR, "*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {config.DATA_DIR}/")
        return

    raw_docs = []
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"Reading {filename}...")
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                raw_docs.append({
                    "text": text,
                    "metadata": {"source": filename, "page": page_num + 1}
                })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )

    chunks = []
    for doc in raw_docs:
        for chunk_text in splitter.split_text(doc["text"]):
            chunks.append({"text": chunk_text, "metadata": doc["metadata"]})

    print(f"Created {len(chunks)} chunks across {len(pdf_files)} PDF(s).")

    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    # 1. Build Dense Vector Index (ChromaDB)
    print("Generating dense embeddings...")
    embed_model = SentenceTransformer(config.EMBED_MODEL_NAME)
    embeddings = embed_model.encode(texts, normalize_embeddings=True).tolist()

    chroma_client = chromadb.PersistentClient(path=config.DB_PATH)
    try:
        chroma_client.delete_collection(name=config.COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas
    )

    # 2. Build Sparse Keyword Index (BM25)
    print("Building BM25 keyword index...")
    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    os.makedirs(config.DB_PATH, exist_ok=True)
    with open(config.BM25_PATH, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "ids": ids,
            "texts": texts,
            "metadatas": metadatas
        }, f)

    print(f"Successfully indexed {len(chunks)} chunks into ChromaDB + BM25!")


if __name__ == "__main__":
    run_ingestion()