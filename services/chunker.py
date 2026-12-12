"""Utilities for splitting extracted PDF page text into overlapping chunks."""


def _find_clean_end(text: str, start: int, max_end: int) -> int:
    """Return an end index <= max_end that avoids cutting a word in half when possible."""
    if max_end >= len(text):
        return len(text)

    # Already at a word boundary if the character right at max_end is whitespace.
    if text[max_end].isspace():
        return max_end

    # Search backward for the last space or newline inside [start, max_end).
    last_space = text.rfind(" ", start, max_end)
    last_newline = text.rfind("\n", start, max_end)
    split_pos = max(last_space, last_newline)

    if split_pos > start:
        return split_pos

    # No whitespace found in range (e.g., one very long word); fall back to hard split.
    return max_end


def _find_clean_next_start(text: str, prev_start: int, end: int, overlap: int) -> int:
    """Compute the next chunk start with overlap, avoiding a partial leading word when possible."""
    next_start = end - overlap
    if next_start <= prev_start:
        next_start = end

    # If overlap lands inside a word, advance to the next space or newline if one exists before end.
    if overlap > 0 and prev_start < next_start < end and not text[next_start - 1].isspace():
        next_space = text.find(" ", next_start, end)
        next_newline = text.find("\n", next_start, end)
        candidates = [pos for pos in (next_space, next_newline) if pos != -1]
        if candidates:
            next_start = min(candidates) + 1

    # Skip any leading spaces or newlines so the next chunk starts on real content.
    while next_start < len(text) and text[next_start] in (" ", "\n"):
        next_start += 1

    return next_start


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict]:
    """Split page dictionaries into overlapping character chunks.

    Args:
        pages: List of dicts like [{"page_number": 1, "text": "..."}, ...].
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of characters to overlap between consecutive chunks on a page.

    Returns:
        List of chunk dicts: [{"chunk_id": "p1_c0", "page_number": 1, "text": "..."}, ...].
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size")

    chunks: list[dict] = []

    for page in pages:
        page_number = page["page_number"]
        text = (page.get("text") or "").strip()

        # Skip blank or whitespace-only pages.
        if not text:
            continue

        start = 0
        chunk_index = 0
        text_length = len(text)

        while start < text_length:
            max_end = min(start + chunk_size, text_length)
            end = _find_clean_end(text, start, max_end)

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": f"p{page_number}_c{chunk_index}",
                        "page_number": page_number,
                        "text": chunk_text,
                    }
                )
                chunk_index += 1

            if end >= text_length:
                break

            start = _find_clean_next_start(text, start, end, overlap)

    return chunks
