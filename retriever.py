"""Semantic retrieval layer over the persistent ChromaDB vector store."""

from dataclasses import dataclass
from langchain_chroma import Chroma
from langchain_core.documents import Document

from vector_store import build_or_load_vector_store

DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.25


@dataclass
class RetrievedChunk:
    """Represents a retrieved PDF chunk along with its cosine similarity score."""

    document: Document
    score: float

    @property
    def page(self) -> int:
        return int(self.document.metadata.get("page", 0))

    @property
    def chunk_id(self) -> str:
        return str(self.document.metadata.get("chunk_id", ""))


def retrieve_relevant_chunks(
    question: str,
    vector_store: Chroma | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> list[RetrievedChunk]:
    """Retrieve the top-k semantically similar PDF chunks above a minimum threshold."""
    if not question or not question.strip():
        return []

    if vector_store is None:
        vector_store, _ = build_or_load_vector_store()

    # Chroma cosine distance = 1 - cosine_similarity, so similarity = 1 - distance.
    results_with_distance = vector_store.similarity_search_with_score(
        question.strip(), k=top_k
    )

    retrieved: list[RetrievedChunk] = []
    for doc, distance in results_with_distance:
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        if similarity >= min_similarity:
            retrieved.append(RetrievedChunk(document=doc, score=round(similarity, 4)))

    return retrieved
