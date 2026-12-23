
import os
import re

from dotenv import load_dotenv
from groq import Groq

from src.retriever import search_transcripts


# Load environment variables
load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")


# Initialize Groq client
client = Groq(api_key=API_KEY)

MODEL_NAME = "openai/gpt-oss-20b"


def build_context(retrieved_chunks):
    """
    Prepare retrieved transcript chunks
    and assign source reference numbers.
    """

    context_parts = []
    source_map = {}

    for index, chunk in enumerate(retrieved_chunks, start=1):

        source_id = f"S{index}"

        context_parts.append(
            f"""
[{source_id}]
Video ID: {chunk['video_id']}
Start timestamp: {chunk['start']:.2f} seconds
End timestamp: {chunk['end']:.2f} seconds
Similarity score: {chunk['score']:.4f}

Transcript:
{chunk['text']}
"""
        )

        source_map[source_id] = {
            "video_id": chunk["video_id"],
            "source_url": chunk["source_url"],
            "start": chunk["start"],
            "end": chunk["end"]
        }

    return "\n".join(context_parts), source_map


def generate_answer(question, retrieved_chunks):
    """
    Generate an answer using only retrieved transcript context.
    """

    if not retrieved_chunks:
        return "I couldn't find relevant information in the videos.", {}

    context, source_map = build_context(retrieved_chunks)

    system_prompt = """
You are Marvel Timeline AI, an assistant that answers
questions about Marvel movies and events using supplied
YouTube video transcripts.

STRICT RULES:

1. Answer using ONLY the supplied transcript context.
2. Do not use your general Marvel knowledge.
3. Do not invent events, characters, explanations or facts.
4. If the context does not contain enough information,
   clearly say that the videos do not provide enough
   information to answer.
5. Keep the answer clear, informative and concise.
6. Cite factual claims using source references such as [S1].
7. Only cite sources that actually support your claims.
8. Never invent source references or timestamps.
9. Remember that the transcripts may contain speech
   recognition errors. Do not confidently invent corrections.

Return a natural-language answer with source references.
"""

    user_prompt = f"""
QUESTION:
{question}

RETRIEVED VIDEO TRANSCRIPT CONTEXT:
{context}

Answer the question using the instructions provided.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_tokens=1000
    )

    answer = response.choices[0].message.content

    return answer, source_map


def display_sources(answer, source_map):
    """
    Display clickable YouTube citations referenced by the LLM.
    """

    cited_ids = set(
        re.findall(r"\[S(\d+)\]", answer)
    )

    print("\n========== SOURCES ==========")

    if not cited_ids:
        print("No source references were returned.")
        return

    for number in sorted(cited_ids, key=int):

        source_id = f"S{number}"

        if source_id not in source_map:
            continue

        source = source_map[source_id]

        timestamp = int(source["start"])

        youtube_url = (
            f"{source['source_url']}&t={timestamp}s"
        )

        print(f"\n[{source_id}]")
        print(f"Video ID: {source['video_id']}")
        print(f"Timestamp: {timestamp}s")
        print(f"Watch: {youtube_url}")


def main():

    print("\n========== MARVEL TIMELINE AI ==========")

    question = input("\nAsk a Marvel question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    print("\nSearching transcript database...")

    retrieved_chunks = search_transcripts(
        query=question,
        top_k=5
    )

    print(f"Retrieved {len(retrieved_chunks)} chunks.")

    print("\nGenerating answer with Groq...")

    answer, source_map = generate_answer(
        question,
        retrieved_chunks
    )

    print("\n========== MARVEL TIMELINE AI ANSWER ==========")
    print(answer)

    display_sources(answer, source_map)


if __name__ == "__main__":
    main()
