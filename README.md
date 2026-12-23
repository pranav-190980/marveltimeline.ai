# Marvel Timeline AI

An AI-powered Retrieval-Augmented Generation (RAG) assistant that answers natural-language questions using information extracted from YouTube videos covering the Marvel Cinematic Universe timeline.

The system combines speech transcription, semantic embeddings, vector search and Large Language Models to generate context-grounded answers with source video timestamps.

## Architecture

```text
YouTube Videos
      |
      v
Audio Extraction (yt-dlp)
      |
      v
Speech-to-Text (OpenAI Whisper)
      |
      v
Timestamp-Aware Chunking
      |
      v
MiniLM Embeddings (384 dimensions)
      |
      v
Qdrant Vector Database
      |
      v
Semantic Retrieval
      |
      v
Groq LLM
      |
      v
Context-Grounded Answers
with YouTube Citations
```

## Tech Stack

- **Language:** Python
- **Audio Extraction:** yt-dlp, FFmpeg
- **Speech Recognition:** OpenAI Whisper
- **Embeddings:** Sentence Transformers, all-MiniLM-L6-v2
- **Vector Database:** Qdrant
- **LLM Integration:** Groq API
- **Environment Management:** uv

## Key Features

- Automated audio extraction from YouTube videos.
- Audio transcription using Whisper.
- Timestamp-aware transcript chunking.
- 384-dimensional semantic embeddings using MiniLM.
- Persistent vector storage using Qdrant.
- Semantic similarity-based retrieval.
- LLM-powered answers using retrieved transcript context.
- Source video and timestamp references for traceability.

## Project Structure

```text
marveltimeline.ai/
├── config/
│   └── videos.py
├── data/
│   ├── raw_audio/
│   ├── transcripts/
│   ├── processed/
│   └── qdrant_db/
├── src/
│   ├── downloader.py
│   ├── transcriber.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── generator.py
│   └── test_groq.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd marveltimeline.ai
```

### 2. Install dependencies

Install [uv](https://docs.astral.sh/uv/) if it is not already installed.

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

### 4. Install FFmpeg

Install FFmpeg and ensure `ffmpeg` and `ffprobe` are available in your system PATH.

### 5. Run the ingestion pipeline

```bash
uv run python -m src.downloader
uv run python -m src.transcriber
uv run python -m src.chunker
uv run python -m src.embedder
uv run python -m src.vector_store
```

### 6. Start the RAG assistant

```bash
uv run python -m src.generator
```

Ask questions about the content of the configured Marvel timeline videos.

## Environment Variables

| Variable | Description |
|---|---|
| GROQ_API_KEY | API key used for LLM inference |

## Current Implementation

- Three YouTube video sources configured.
- Whisper-based transcription.
- 60-second timestamp-aware transcript chunking.
- 125 transcript chunks embedded using MiniLM.
- Qdrant collection with 125 stored vectors.
- Groq-powered answer generation with source references.

## Future Improvements

- Improve retrieval relevance and ranking.
- Implement systematic RAG evaluation using precision@k, recall@k and MRR.
- Add similarity thresholding and relevance filtering.
- Build a Streamlit or React-based chatbot interface.
- Add conversation history and multi-turn question answering.
- Improve citation validation and answer faithfulness.

## Author

**Pranav Patil**

AI Engineering | Generative AI | RAG | Machine Learning