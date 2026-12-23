
import json
from pathlib import Path

import whisper

BASE_DIR = Path(__file__).resolve().parent.parent

AUDIO_DIR = BASE_DIR / "data" / "raw_audio"
TRANSCRIPT_DIR = BASE_DIR / "data" / "transcripts"

MODEL_NAME = "small"
DEVICE = "cpu"


def load_model():
    print("Loading Whisper model...")
    model = whisper.load_model(MODEL_NAME, device=DEVICE)
    print("Model loaded successfully!")
    return model


def transcribe_audio(model, audio_path):

    print(f"\nTranscribing: {audio_path.name}")

    result = model.transcribe(
        str(audio_path),
        language="en",
        fp16=False,
        verbose=False
    )

    segments = []

    for segment in result["segments"]:
        segments.append({
            "start": round(segment["start"], 2),
            "end": round(segment["end"], 2),
            "text": segment["text"].strip()
        })

    return {
        "language": result["language"],
        "segments": segments
    }


def save_transcript(video_id, transcript):

    output_path = TRANSCRIPT_DIR / f"{video_id}.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(transcript, file, indent=2, ensure_ascii=False)

    print(f"Saved transcript: {output_path.name}")


def main():

    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(AUDIO_DIR.glob("*.mp3"))

    if not audio_files:
        print("No audio files found!")
        return

    model = load_model()

    for audio_path in audio_files:

        video_id = audio_path.stem

        try:
            transcript = transcribe_audio(model, audio_path)

            transcript["video_id"] = video_id
            transcript["source_url"] = (
                f"https://www.youtube.com/watch?v={video_id}"
            )

            save_transcript(video_id, transcript)

        except Exception as error:
            print(f"Error processing {video_id}: {error}")

    print("\nAll transcription tasks finished!")


if __name__ == "__main__":
    main()
