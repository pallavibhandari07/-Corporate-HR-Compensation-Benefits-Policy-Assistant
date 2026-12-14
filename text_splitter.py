"""Text chunking utilities with overlap and deterministic chunk metadata."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 120


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split page-level documents into overlapping chunks with page and chunk IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    raw_chunks = splitter.split_documents(documents)
    page_chunk_counts: dict[int, int] = {}
    enriched_chunks: list[Document] = []

    for chunk in raw_chunks:
        page_num = int(chunk.metadata.get("page", 0))
        chunk_idx = page_chunk_counts.get(page_num, 0)
        page_chunk_counts[page_num] = chunk_idx + 1

        metadata = dict(chunk.metadata)
        metadata["chunk_index"] = chunk_idx
        metadata["chunk_id"] = f"page_{page_num}_chunk_{chunk_idx}"
        enriched_chunks.append(
            Document(page_content=chunk.page_content, metadata=metadata)
        )

    return enriched_chunks
