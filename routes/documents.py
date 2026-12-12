"""FastAPI routes for PDF upload, summarization, and grounded Q&A."""

import re
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.services.chunker import chunk_pages
from backend.services.pdf_extractor import extract_pages_from_pdf
from backend.services.rag_service import (
    NOT_FOUND_MESSAGE,
    answer_question,
    summarize_document,
)
from backend.services.vector_store import save_document_index

router = APIRouter(prefix="/api", tags=["documents"])

_DOC_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class ChatMessage(BaseModel):
    role: str
    content: str


class SummarizeRequest(BaseModel):
    document_id: str


class SummarizeResponse(BaseModel):
    document_id: str
    summary: str
    key_takeaways: list[str] = Field(default_factory=list)


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    total_pages: int
    message: str


class AskRequest(BaseModel):
    document_id: str
    question: str
    chat_history: list[ChatMessage] = Field(default_factory=list)


class CitationResponse(BaseModel):
    page: int
    passage: str
    chunk_id: str = ""


class AskResponse(BaseModel):
    answer: str
    found_in_document: bool
    citations: list[CitationResponse] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


def _validate_document_id(document_id: str) -> str:
    """Validate and normalize a document ID before accessing disk indexes."""
    cleaned = document_id.strip()
    if not cleaned or not _DOC_ID_PATTERN.fullmatch(cleaned):
        raise HTTPException(status_code=400, detail="Invalid document_id.")
    return cleaned


def _derive_found_in_document(answer: str, citations: list[dict]) -> bool:
    """Derive whether the answer was grounded in the uploaded document."""
    normalized_answer = answer.strip().rstrip(".").lower()
    not_found_norm = NOT_FOUND_MESSAGE.rstrip(".").lower()
    if normalized_answer == not_found_norm:
        return False
    if not citations and "could not find" in normalized_answer:
        return False
    return True


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    """Extract text from an uploaded PDF, chunk pages, and persist a FAISS index."""
    filename = file.filename or "document.pdf"
    is_pdf = (
        filename.lower().endswith(".pdf")
        or file.content_type == "application/pdf"
    )
    if not is_pdf:
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    pdf_bytes = await file.read()
    try:
        extracted = extract_pages_from_pdf(pdf_bytes)
        chunks = chunk_pages(extracted["pages"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No extractable text was found in the uploaded PDF.",
        )

    document_id = f"doc_{uuid.uuid4().hex[:12]}"
    try:
        save_document_index(doc_id=document_id, chunks=chunks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to index PDF: {exc}",
        ) from exc

    return UploadResponse(
        document_id=document_id,
        filename=filename,
        total_pages=extracted["total_pages"],
        message="PDF processed and indexed successfully.",
    )


@router.post("/summarize", response_model=SummarizeResponse)
def summarize_pdf(payload: SummarizeRequest) -> SummarizeResponse:
    """Generate a summary for an indexed PDF document."""
    doc_id = _validate_document_id(payload.document_id)

    try:
        result = summarize_document(doc_id=doc_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' was not found.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to summarize document: {exc}",
        ) from exc

    return SummarizeResponse(
        document_id=result.get("doc_id", doc_id),
        summary=result.get("summary", ""),
        key_takeaways=result.get("key_takeaways", []),
    )


@router.post("/ask", response_model=AskResponse)
def ask_pdf_question(payload: AskRequest) -> AskResponse:
    """Answer a question against an indexed PDF and map citations to frontend keys."""
    doc_id = _validate_document_id(payload.document_id)
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question must not be empty.",
        )

    history = [
        {"role": item.role, "content": item.content}
        for item in payload.chat_history
    ]

    try:
        result = answer_question(
            doc_id=doc_id,
            question=question,
            chat_history=history,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' was not found.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to answer question: {exc}",
        ) from exc

    answer = result.get("answer", NOT_FOUND_MESSAGE)
    raw_citations = result.get("citations", [])
    citations = [
        CitationResponse(
            page=citation["page_number"],
            passage=citation["snippet"],
            chunk_id=citation.get("chunk_id", ""),
        )
        for citation in raw_citations
    ]

    return AskResponse(
        answer=answer,
        found_in_document=_derive_found_in_document(answer, raw_citations),
        citations=citations,
        follow_up_questions=result.get("follow_up_questions", []),
    )
