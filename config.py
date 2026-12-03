DB_PATH = "./rag_db"
BM25_PATH = "./rag_db/bm25_index.pkl"
COLLECTION_NAME = "docs_collection"
DATA_DIR = "./data"
EVAL_DATA_PATH = "./data/eval_dataset.json"

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "gemini-3.5-flash-lite"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
INITIAL_K = 20
TOP_N = 5
RRF_K = 60