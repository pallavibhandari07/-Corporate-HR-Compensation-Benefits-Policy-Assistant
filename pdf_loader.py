"""PDF loading and text cleaning utilities for the NovaPay HR Policy Assistant."""

from pathlib import Path
import re
import pymupdf
from langchain_core.documents import Document

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = BASE_DIR / "data" / "novapay_global_hr_manual_50p.pdf"


def clean_pdf_text(raw_text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph breaks."""
    if not raw_text:
        return ""

    # Normalize line endings and replace non-breaking / replacement hyphen artifacts.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\ufffd", "-")

    # Trim trailing whitespace on each line and collapse excessive blank lines.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_pdf_documents(pdf_path: str | Path = DEFAULT_PDF_PATH) -> list[Document]:
    """Extract and clean text from every page of the PDF, preserving page metadata."""
    resolved_path = Path(pdf_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"PDF knowledge source not found: {resolved_path}")

    documents: list[Document] = []
    with pymupdf.open(resolved_path) as pdf_doc:
        total_pages = len(pdf_doc)
        for page_index in range(total_pages):
            page_number = page_index + 1
            raw_text = pdf_doc[page_index].get_text("text")
            cleaned_text = clean_pdf_text(raw_text)

            if not cleaned_text:
                continue

            documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata={
                        "source": resolved_path.name,
                        "page": page_number,
                        "total_pages": total_pages,
                    },
                )
            )

    return documents
