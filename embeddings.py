"""Embedding model loader for semantic vector search."""

from functools import lru_cache
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """Return a cached, normalized SentenceTransformer embedding model via LangChain."""
    selected_model = (
        model_name
        or os.getenv("EMBEDDING_MODEL")
        or DEFAULT_EMBEDDING_MODEL
    )
    return HuggingFaceEmbeddings(
        model_name=selected_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
