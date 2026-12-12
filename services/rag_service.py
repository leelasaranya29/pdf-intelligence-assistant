"""RAG question-answering and document summarization service using Gemini."""

import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from backend.services.vector_store import search_document

# Load environment variables from .env (such as GEMINI_API_KEY).
load_dotenv()

# Initialize the Gemini API client once so it can be reused across requests.
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash"
INDEX_BASE_DIR = "faiss_indexes"
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document."

# Structured JSON schema for grounded Q&A responses.
ANSWER_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "answer": types.Schema(type=types.Type.STRING),
        "citations": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "page_number": types.Schema(type=types.Type.INTEGER),
                    "chunk_id": types.Schema(type=types.Type.STRING),
                    "snippet": types.Schema(type=types.Type.STRING),
                },
                required=["page_number", "chunk_id", "snippet"],
            ),
        ),
        "follow_up_questions": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
        ),
    },
    required=["answer", "citations", "follow_up_questions"],
)

# Structured JSON schema for document summary responses.
SUMMARY_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "doc_id": types.Schema(type=types.Type.STRING),
        "summary": types.Schema(type=types.Type.STRING),
        "key_takeaways": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
        ),
    },
    required=["doc_id", "summary", "key_takeaways"],
)


def _generate_json(prompt: str, schema: types.Schema) -> dict:
    """Call Gemini with structured JSON output, falling back to a secondary model if needed."""
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
    )

    try:
        response = client.models.generate_content(
            model=PRIMARY_MODEL,
            contents=prompt,
            config=config,
        )
    except Exception:
        # Retry once with the fallback model if the primary model call fails.
        response = client.models.generate_content(
            model=FALLBACK_MODEL,
            contents=prompt,
            config=config,
        )

    if not response.text:
        raise ValueError("Gemini API returned an empty response")

    return json.loads(response.text)


def _format_chat_history(chat_history: list[dict] | None, max_turns: int = 4) -> str:
    """Format the most recent conversation turns into readable prompt text."""
    if not chat_history:
        return "None"

    recent_turns = chat_history[-max_turns:]
    lines = []
    for turn in recent_turns:
        role = str(turn.get("role", "user")).capitalize()
        content = str(turn.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "None"


def _select_evenly_spaced_chunks(chunks: list[dict], max_chunks: int) -> list[dict]:
    """Select up to max_chunks evenly spaced chunks across the whole document."""
    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than 0")
    if len(chunks) <= max_chunks:
        return chunks
    if max_chunks == 1:
        return [chunks[0]]

    # Spread sample indices from the first chunk (0) to the last chunk (len - 1).
    step = (len(chunks) - 1) / (max_chunks - 1)
    indices = [round(i * step) for i in range(max_chunks)]
    return [chunks[idx] for idx in indices]


def answer_question(
    doc_id: str,
    question: str,
    chat_history: list[dict] | None = None,
    top_k: int = 4,
) -> dict:
    """Retrieve relevant chunks for a question and generate a grounded JSON answer."""
    chunks = search_document(doc_id, question, top_k=top_k)

    # Return immediately when no relevant chunks were retrieved.
    if not chunks:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "citations": [],
            "follow_up_questions": [],
        }

    # Format retrieved chunks with page and chunk identifiers for clear citations.
    excerpts_text = "\n\n".join(
        f"[Page {chunk['page_number']} | Chunk {chunk['chunk_id']}]\n{chunk['text']}"
        for chunk in chunks
    )
    history_text = _format_chat_history(chat_history, max_turns=4)

    prompt = (
        "You are a precise document assistant. Follow these rules strictly:\n"
        "1. Answer the user's question ONLY using the provided document excerpts.\n"
        f"2. If the answer is not present in the excerpts, set \"answer\" to "
        f"\"{NOT_FOUND_MESSAGE}\", return an empty citations list, and do not guess.\n"
        "3. For every claim supported by the excerpts, include a citation with the exact "
        "page_number, chunk_id, and a short exact snippet copied from that chunk.\n"
        "4. Include up to 3 helpful follow_up_questions grounded in the document excerpts.\n\n"
        f"Recent Conversation History:\n{history_text}\n\n"
        f"Document Excerpts:\n{excerpts_text}\n\n"
        f"User Question: {question}"
    )

    result = _generate_json(prompt, ANSWER_SCHEMA)

    return {
        "answer": result.get("answer", NOT_FOUND_MESSAGE),
        "citations": result.get("citations", []),
        "follow_up_questions": result.get("follow_up_questions", []),
    }


def summarize_document(doc_id: str, max_chunks: int = 12) -> dict:
    """Summarize a stored document using evenly spaced chunks across its pages."""
    chunks_path = os.path.join(INDEX_BASE_DIR, doc_id, "chunks.json")
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(
            f"chunks.json not found for doc_id='{doc_id}' at '{chunks_path}'"
        )

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks: list[dict] = json.load(f)

    if not chunks:
        return {
            "doc_id": doc_id,
            "summary": "The uploaded document does not contain any text chunks.",
            "key_takeaways": [],
        }

    sampled_chunks = _select_evenly_spaced_chunks(chunks, max_chunks=max_chunks)
    excerpts_text = "\n\n".join(
        f"[Page {chunk['page_number']}]\n{chunk['text']}"
        for chunk in sampled_chunks
    )

    prompt = (
        "Summarize the following document excerpts from across the document.\n"
        f"Document ID: {doc_id}\n"
        "Provide:\n"
        "1. A concise 1-paragraph overview in \"summary\".\n"
        "2. A list of clear \"key_takeaways\" citing the page number at the end like "
        "\"Takeaway description (Page X)\".\n"
        "Base your summary strictly on the provided excerpts.\n\n"
        f"Document Excerpts:\n{excerpts_text}"
    )

    result = _generate_json(prompt, SUMMARY_SCHEMA)

    return {
        "doc_id": doc_id,
        "summary": result.get("summary", ""),
        "key_takeaways": result.get("key_takeaways", []),
    }
