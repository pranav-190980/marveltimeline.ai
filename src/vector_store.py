
import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"

# Persistent local Qdrant database
QDRANT_DIR = BASE_DIR / "data" / "qdrant_db"

# Collection configuration
COLLECTION_NAME = "doomsday_transcripts"
VECTOR_SIZE = 384
BATCH_SIZE = 32


def load_chunks():
    """Load all transcript chunks from JSONL."""

    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def create_collection(client):
    """Create the Qdrant collection if it doesn't exist."""

    if not client.collection_exists(COLLECTION_NAME):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print(f"Created collection: {COLLECTION_NAME}")

    else:
        print(f"Collection already exists: {COLLECTION_NAME}")


def upload_vectors(client, chunks, embeddings):
    """Upload embeddings and corresponding metadata to Qdrant."""

    total_chunks = len(chunks)

    for start_index in range(0, total_chunks, BATCH_SIZE):

        end_index = min(start_index + BATCH_SIZE, total_chunks)

        points = []

        for index in range(start_index, end_index):

            chunk = chunks[index]
            vector = embeddings[index].tolist()

            # Store metadata needed for retrieval and citations.
            payload = {
                "video_id": chunk["video_id"],
                "source_url": chunk["source_url"],
                "chunk_index": chunk["chunk_index"],
                "start": chunk["start"],
                "end": chunk["end"],
                "text": chunk["text"]
            }

            point = models.PointStruct(
                id=index,
                vector=vector,
                payload=payload
            )

            points.append(point)

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        print(f"Uploaded {end_index}/{total_chunks} vectors")


def main():

    # Check required input files
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"Missing chunks file: {CHUNKS_FILE}")

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"Missing embeddings file: {EMBEDDINGS_FILE}"
        )

    # Load chunks and embeddings
    chunks = load_chunks()
    embeddings = np.load(EMBEDDINGS_FILE)

    # Validate alignment
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks but "
            f"{len(embeddings)} embeddings."
        )

    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_SIZE:
        raise ValueError(
            f"Expected embeddings with shape (N, {VECTOR_SIZE}), "
            f"received {embeddings.shape}"
        )

    print(f"Loaded {len(chunks)} chunks.")
    print(f"Embedding shape: {embeddings.shape}")

    # Connect to persistent local Qdrant
    QDRANT_DIR.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(QDRANT_DIR))

    try:
        create_collection(client)

        upload_vectors(client, chunks, embeddings)

        # Verify uploaded records
        result = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        )

        print("\n========== QDRANT SUMMARY ==========")
        print(f"Collection: {COLLECTION_NAME}")
        print(f"Points stored: {result.count}")
        print(f"Expected points: {len(chunks)}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
