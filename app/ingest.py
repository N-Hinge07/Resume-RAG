print("🔥 INGEST.PY FILE IS EXECUTING 🔥")

import os
import pickle
import faiss
import pdfplumber

from sentence_transformers import SentenceTransformer
from app.config import (
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    FAISS_INDEX_PATH,
)


def load_pdf_text(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def chunk_text(text: str, chunk_size: int, overlap: int):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks


def create_faiss_index(chunks):
    print("Creating embeddings...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(chunks, show_progress_bar=True)

    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs(FAISS_INDEX_PATH, exist_ok=True)

    faiss.write_index(index, f"{FAISS_INDEX_PATH}/index.faiss")

    with open(f"{FAISS_INDEX_PATH}/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"✅ Stored {len(chunks)} chunks in FAISS index")


if __name__ == "__main__":
    print("=== INGESTION STARTED ===")

    pdf_path = "data/resume.pdf"
    raw_text = load_pdf_text(pdf_path)
    print("RAW TEXT LENGTH:", len(raw_text))

    if len(raw_text) == 0:
        print("❌ NO TEXT EXTRACTED FROM PDF")
        exit(1)

    chunks = chunk_text(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
    print("NUMBER OF CHUNKS:", len(chunks))

    create_faiss_index(chunks)

    print("=== INGESTION COMPLETED ===")