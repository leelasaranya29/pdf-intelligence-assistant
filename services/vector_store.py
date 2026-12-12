"""Vector store service for indexing and searching PDF chunks with Gemini embeddings."""

import json
import os

from dotenv import load_dotenv
from google import genai
import numpy as np

try:
    import faiss
except (ImportError, OSError):
    # Fall back to the pure-NumPy index if FAISS is unavailable or blocked by policy.
    faiss = None

# Load environment variables from .env (such as GEMINI_API_KEY).
load_dotenv()

# Initialize the Gemini API client once so it can be reused across calls.
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Root folder where each document's FAISS index and chunk metadata are stored.
INDEX_BASE_DIR = "faiss_indexes"
EMBEDDING_MODEL = "gemini-embedding-001"


class _NumpyIndexFlatIP:
    """Pure-NumPy drop-in replacement for faiss.IndexFlatIP on normalized vectors."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        """Append float32 vectors of shape (n, dimension) to the index."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dimension:
            raise ValueError(
                f"Expected shape (n, {self.dimension}), got {arr.shape}"
            )
        if self.vectors.shape[0] == 0:
            self.vectors = arr.copy()
        else:
            self.vectors = np.vstack((self.vectors, arr))

    def search(self, query_vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return top-k (scores, indices) by inner-product similarity."""
        queries = np.ascontiguousarray(query_vectors, dtype=np.float32)
        n_queries = queries.shape[0]
        if k <= 0:
            return (
                np.empty((n_queries, 0), dtype=np.float32),
                np.empty((n_queries, 0), dtype=np.int64),
            )

        n_docs = self.vectors.shape[0]
        if n_docs == 0:
            return (
                np.full((n_queries, k), -np.inf, dtype=np.float32),
                np.full((n_queries, k), -1, dtype=np.int64),
            )

        sims = queries @ self.vectors.T
        actual_k = min(k, n_docs)
        top_indices = np.argsort(-sims, axis=1, kind="stable")[:, :actual_k]
        top_scores = np.take_along_axis(sims, top_indices, axis=1)

        if k > actual_k:
            pad_width = k - actual_k
            top_scores = np.pad(
                top_scores,
                ((0, 0), (0, pad_width)),
                constant_values=-np.inf,
            )
            top_indices = np.pad(
                top_indices,
                ((0, 0), (0, pad_width)),
                constant_values=-1,
            )

        return top_scores.astype(np.float32), top_indices.astype(np.int64)


def _normalize_l2(vectors: np.ndarray) -> None:
    """L2-normalize rows of a float32 2D array in-place."""
    if faiss is not None:
        faiss.normalize_L2(vectors)
        return

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    vectors[nonzero] /= norms[nonzero]


def _create_index(dimension: int):
    """Create a FAISS or NumPy inner-product index."""
    if faiss is not None:
        return faiss.IndexFlatIP(dimension)
    return _NumpyIndexFlatIP(dimension)


def _write_index(index, index_path: str) -> None:
    """Persist a FAISS or NumPy index to index_path."""
    if faiss is not None:
        faiss.write_index(index, index_path)
        return

    # Open as a binary stream so NumPy writes directly to index_path without appending .npy.
    with open(index_path, "wb") as f:
        np.save(f, index.vectors, allow_pickle=False)


def _read_index(index_path: str):
    """Load a FAISS or NumPy index from index_path."""
    if faiss is not None:
        return faiss.read_index(index_path)

    with open(index_path, "rb") as f:
        vectors = np.load(f, allow_pickle=False)
    index = _NumpyIndexFlatIP(vectors.shape[1])
    if vectors.shape[0] > 0:
        index.add(vectors)
    return index


def _get_doc_paths(doc_id: str) -> tuple[str, str, str]:
    """Return (doc_dir, index_path, chunks_path) for a given document ID."""
    doc_dir = os.path.join(INDEX_BASE_DIR, doc_id)
    index_path = os.path.join(doc_dir, "index.faiss")
    chunks_path = os.path.join(doc_dir, "chunks.json")
    return doc_dir, index_path, chunks_path


def embed_texts(texts: list[str]) -> np.ndarray:
    """Generate L2-normalized float32 embeddings for a list of strings."""
    if not texts:
        raise ValueError("texts must not be empty")

    # Request embeddings for all texts in the list from Gemini.
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
    )

    if not response.embeddings:
        raise ValueError("Gemini API returned no embeddings")

    # Convert the list of embedding vectors into a contiguous float32 NumPy array.
    vectors = np.array(
        [embedding.values for embedding in response.embeddings],
        dtype=np.float32,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    # Normalize each vector to unit length so inner product equals cosine similarity.
    _normalize_l2(vectors)
    return vectors


def save_document_index(doc_id: str, chunks: list[dict]) -> dict:
    """Embed document chunks and persist the vector index and chunk metadata to disk."""
    if not chunks:
        raise ValueError("chunks must not be empty")

    # Extract only the text field from each chunk to generate embeddings.
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts)

    # Build an exact inner-product index matching the embedding dimensionality.
    dimension = vectors.shape[1]
    index = _create_index(dimension)
    index.add(vectors)

    # Ensure faiss_indexes/<doc_id>/ exists, then save both index.faiss and chunks.json.
    doc_dir, index_path, chunks_path = _get_doc_paths(doc_id)
    os.makedirs(doc_dir, exist_ok=True)

    _write_index(index, index_path)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return {
        "doc_id": doc_id,
        "status": "indexed",
        "total_chunks": len(chunks),
    }


def search_document(doc_id: str, query: str, top_k: int = 4) -> list[dict]:
    """Search a stored document index for the top_k most relevant chunks."""
    _, index_path, chunks_path = _get_doc_paths(doc_id)

    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        raise FileNotFoundError(
            f"Index files not found for doc_id='{doc_id}' in '{os.path.dirname(index_path)}'"
        )

    # Load the saved vector index and the corresponding ordered chunk list.
    index = _read_index(index_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks: list[dict] = json.load(f)

    if not chunks or top_k <= 0:
        return []

    # Embed the search query and search the index for up to min(top_k, len(chunks)) matches.
    query_vector = embed_texts([query])
    k = min(top_k, len(chunks))
    scores, indices = index.search(query_vector, k)

    # Pair each matched chunk with its similarity score (skipping invalid -1 indices).
    results: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or idx >= len(chunks):
            continue
        chunk = chunks[idx]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "text": chunk["text"],
                "score": float(score),
            }
        )

    return results
