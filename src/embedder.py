
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# Resolve project directories
BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"

# MiniLM embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks():
    """Load transcript chunks from the JSONL file."""

    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def generate_embeddings():
    """Generate one 384-dimensional embedding per transcript chunk."""

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No transcript chunks found.")

    texts = [chunk["text"] for chunk in chunks]

    print(f"Loaded {len(texts)} transcript chunks.")

    # Load pretrained MiniLM model
    print("\nLoading MiniLM model...")
    model = SentenceTransformer(MODEL_NAME)

    # Convert text into numerical vectors
    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Save vectors to disk
    np.save(EMBEDDINGS_FILE, embeddings)

    print("\n========== EMBEDDING SUMMARY ==========")
    print(f"Total chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print(f"Saved embeddings to: {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    generate_embeddings()
