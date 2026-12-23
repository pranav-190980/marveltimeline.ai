
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent

QDRANT_DIR = BASE_DIR / "data" / "qdrant_db"

COLLECTION_NAME = "doomsday_transcripts"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


# Load embedding model once
print("Loading MiniLM model...")
model = SentenceTransformer(MODEL_NAME)


def search_transcripts(query: str, top_k: int = TOP_K):
    """
    Convert user query into an embedding
    and retrieve the most relevant transcript chunks.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 1: Generate query embedding
    query_vector = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).tolist()

    # Step 2: Connect to local Qdrant database
    client = QdrantClient(path=str(QDRANT_DIR))

    try:
        # Step 3: Search for similar vectors
        search_results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True
        )

        # Step 4: Extract relevant information
        retrieved_chunks = []

        for point in search_results.points:

            payload = point.payload

            retrieved_chunks.append({
                "score": point.score,
                "video_id": payload["video_id"],
                "source_url": payload["source_url"],
                "chunk_index": payload["chunk_index"],
                "start": payload["start"],
                "end": payload["end"],
                "text": payload["text"]
            })

        return retrieved_chunks

    finally:
        client.close()


def main():

    print("\n========== MARVEL TIMELINE RAG ASSISTANT ==========")

    query = input("\nAsk a question about the videos: ")

    results = search_transcripts(query)

    print(f"\nRetrieved {len(results)} relevant chunks.")

    for index, result in enumerate(results, start=1):

        timestamp = int(result["start"])

        youtube_url = (
            f'{result["source_url"]}&t={timestamp}s'
        )

        print("\n" + "=" * 60)

        print(f"Result: {index}")
        print(f"Similarity score: {result['score']:.4f}")
        print(f"Video ID: {result['video_id']}")
        print(f"Timestamp: {result['start']:.2f}s")
        print(f"Video link: {youtube_url}")

        print("\nTranscript:")
        print(result["text"])


if __name__ == "__main__":
    main()
