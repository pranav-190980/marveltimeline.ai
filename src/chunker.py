
import json
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent

TRANSCRIPT_DIR = BASE_DIR / "data" / "transcripts"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHUNK_DURATION = 60


def load_transcript(file_path):
    """Load one video's Whisper transcript."""

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def create_chunks(transcript):
    """
    Group Whisper segments into 60-second time windows.
    Preserve original timestamps and video metadata.
    """

    video_id = transcript["video_id"]
    source_url = transcript["source_url"]

    grouped_segments = defaultdict(list)

    for segment in transcript["segments"]:

        start_time = segment["start"]

        # Determine which 60-second window contains this segment.
        chunk_index = int(start_time // CHUNK_DURATION)

        grouped_segments[chunk_index].append(segment)

    chunks = []

    for chunk_index, segments in sorted(grouped_segments.items()):

        chunk = {
            "video_id": video_id,
            "source_url": source_url,
            "chunk_index": chunk_index,
            "window_start": chunk_index * CHUNK_DURATION,
            "window_end": (chunk_index + 1) * CHUNK_DURATION,
            "start": segments[0]["start"],
            "end": segments[-1]["end"],
            "text": " ".join(
                segment["text"] for segment in segments
            ),
            "segments": segments
        }

        chunks.append(chunk)

    return chunks


def save_chunks(all_chunks):
    """Save all video chunks into a JSONL file."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "chunks.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:

        for chunk in all_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print(f"\nSaved {len(all_chunks)} chunks.")
    print(f"Output: {output_path}")


def main():

    transcript_files = sorted(TRANSCRIPT_DIR.glob("*.json"))

    if not transcript_files:
        print("No transcript files found!")
        return

    all_chunks = []

    for transcript_file in transcript_files:

        print(f"\nProcessing: {transcript_file.name}")

        transcript = load_transcript(transcript_file)

        chunks = create_chunks(transcript)

        print(f"Created {len(chunks)} chunks.")

        all_chunks.extend(chunks)

    save_chunks(all_chunks)

    print("\nChunking completed successfully!")


if __name__ == "__main__":
    main()
