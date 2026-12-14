"""Persistent ChromaDB vector store management."""

from pathlib import Path
from langchain_chroma import Chroma

from embeddings import get_embedding_model
from pdf_loader import DEFAULT_PDF_PATH, load_pdf_documents
from text_splitter import split_documents

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PERSIST_DIR = BASE_DIR / "chroma_db"
DEFAULT_COLLECTION_NAME = "novapay_hr_policy"


def _existing_document_count(
    persist_directory: Path,
    collection_name: str,
    embedding_function,
) -> int:
    """Return the number of vectors already stored in the persistent collection."""
    if not persist_directory.exists():
        return 0
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=str(persist_directory),
    )
    return store._collection.count()


def build_or_load_vector_store(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    force_rebuild: bool = False,
) -> tuple[Chroma, bool]:
    """Load an existing persistent ChromaDB or build it once from the PDF.

    Returns:
        Tuple of (Chroma vector store instance, loaded_from_disk flag).
    """
    persist_path = Path(persist_directory)
    embedding_model = get_embedding_model()

    if not force_rebuild:
        count = _existing_document_count(persist_path, collection_name, embedding_model)
        if count > 0:
            vector_store = Chroma(
                collection_name=collection_name,
                embedding_function=embedding_model,
                persist_directory=str(persist_path),
            )
            return vector_store, True

    persist_path.mkdir(parents=True, exist_ok=True)
    documents = load_pdf_documents(pdf_path)
    chunks = split_documents(documents)

    if force_rebuild:
        existing_store = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=str(persist_path),
        )
        if existing_store._collection.count() > 0:
            existing_store.delete_collection()

    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        ids=chunk_ids,
        collection_name=collection_name,
        persist_directory=str(persist_path),
        collection_metadata={"hnsw:space": "cosine"},
    )
    return vector_store, False


def get_vector_store_stats(
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict:
    """Inspect persistent ChromaDB metadata without re-embedding."""
    persist_path = Path(persist_directory)
    embedding_model = get_embedding_model()
    count = _existing_document_count(persist_path, collection_name, embedding_model)
    return {
        "persist_directory": str(persist_path),
        "collection_name": collection_name,
        "chunk_count": count,
        "persisted": count > 0,
    }
