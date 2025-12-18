import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pickle
import faiss
import subprocess

from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL, FAISS_INDEX_PATH
from app.prompt import RAG_PROMPT


index = faiss.read_index(f"{FAISS_INDEX_PATH}/index.faiss")

with open(f"{FAISS_INDEX_PATH}/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

model = SentenceTransformer(EMBEDDING_MODEL)


def retrieve_context(question: str, top_k: int = 3) -> str:
    query_embedding = model.encode([question])
    faiss.normalize_L2(query_embedding)

    _, indices = index.search(query_embedding, top_k)
    retrieved = [chunks[i] for i in indices[0]]

    return "\n\n".join(retrieved)


def generate_answer(question: str) -> str:
    context = retrieve_context(question)

    prompt = RAG_PROMPT.format(
        context=context,
        question=question
    )

    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True
    )

    return result.stdout.strip()