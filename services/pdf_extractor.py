"""PDF text-extraction utilities using pypdf."""

import io

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_pages_from_pdf(pdf_bytes: bytes) -> dict:
    """Extract 1-indexed page text dictionaries and total page count from PDF bytes.

    Args:
        pdf_bytes: Raw bytes of an uploaded PDF file.

    Returns:
        Dict with ``total_pages`` (int) and ``pages`` (list of
        ``{"page_number": int, "text": str}`` dicts).
    """
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except (PdfReadError, Exception) as exc:
        raise ValueError("Invalid or unreadable PDF file.") from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise ValueError("Password-protected PDFs are not supported.") from exc
        if decrypted == 0:
            raise ValueError("Password-protected PDFs are not supported.")

    pages = [
        {
            "page_number": page_number,
            "text": (page.extract_text() or "").strip(),
        }
        for page_number, page in enumerate(reader.pages, start=1)
    ]

    return {
        "total_pages": len(reader.pages),
        "pages": pages,
    }
