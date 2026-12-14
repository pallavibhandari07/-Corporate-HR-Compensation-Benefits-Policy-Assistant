"""Strictly PDF-grounded RAG chatbot powered by ChromaDB and Gemini."""

import json
import os
import re
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from retriever import DEFAULT_MIN_SIMILARITY, DEFAULT_TOP_K, RetrievedChunk, retrieve_relevant_chunks
from vector_store import build_or_load_vector_store

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
NOT_FOUND_RESPONSE = "[not found]"

SYSTEM_PROMPT = """You are a strict Corporate HR Policy Assistant for NovaPay.
Your ONLY knowledge source is the PDF context excerpts provided in the user prompt.

STRICT GROUNDING RULES:
1. Answer ONLY using facts explicitly stated in the provided PDF context excerpts.
2. NEVER use outside knowledge, general assumptions, or speculation.
3. If the provided context does not directly and explicitly contain the answer to the question, set "supported" to false, set "answer" to "[not found]", and set "supporting_chunk_ids" to [].
4. Do NOT fabricate numbers, dates, menus, interest rates, or policy details.
5. Keep supported answers concise, accurate, and directly grounded in the text.
6. Only include chunk IDs in "supporting_chunk_ids" that directly support your answer.

Respond ONLY with a valid JSON object matching this schema:
{
  "supported": true or false,
  "answer": "concise grounded answer or [not found]",
  "supporting_chunk_ids": ["page_X_chunk_Y"]
}"""


def _get_llm() -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model instance using environment configuration."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env file or environment variables."
        )
    model_name = os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
    )


def _extract_response_text(content: object) -> str:
    """Extract plain text from string or structured LangChain message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit page and chunk ID markers."""
    blocks = []
    for item in chunks:
        blocks.append(
            f"--- SOURCE: Page {item.page} | chunk_id: {item.chunk_id} | similarity: {item.score} ---\n"
            f"{item.document.page_content}"
        )
    return "\n\n".join(blocks)


def _parse_llm_json(raw_content: str) -> dict:
    """Parse JSON returned by Gemini, stripping optional markdown code fences."""
    text = raw_content.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    if NOT_FOUND_RESPONSE in text.lower():
        return {"supported": False, "answer": NOT_FOUND_RESPONSE, "supporting_chunk_ids": []}
    return {"supported": False, "answer": NOT_FOUND_RESPONSE, "supporting_chunk_ids": []}


def answer_with_context(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> dict:
    """Run semantic retrieval and strictly grounded Gemini generation with full context."""
    if not question or not question.strip():
        return {
            "answer": NOT_FOUND_RESPONSE,
            "sources": [],
            "pages": [],
            "chunk_ids": [],
            "retrieved_chunks": [],
        }

    vector_store, _ = build_or_load_vector_store()
    retrieved = retrieve_relevant_chunks(
        question=question,
        vector_store=vector_store,
        top_k=top_k,
        min_similarity=min_similarity,
    )

    retrieved_payload = [
        {
            "page": item.page,
            "chunk_id": item.chunk_id,
            "score": item.score,
            "content": item.document.page_content,
        }
        for item in retrieved
    ]

    if not retrieved:
        return {
            "answer": NOT_FOUND_RESPONSE,
            "sources": [],
            "pages": [],
            "chunk_ids": [],
            "retrieved_chunks": retrieved_payload,
        }

    llm = _get_llm()
    context_text = _format_context(retrieved)
    user_prompt = (
        f"PDF CONTEXT EXCERPTS:\n{context_text}\n\n"
        f"EMPLOYEE QUESTION:\n{question.strip()}\n\n"
        "Return ONLY the JSON response."
    )

    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    raw_text = _extract_response_text(response.content)
    parsed = _parse_llm_json(raw_text)

    supported = bool(parsed.get("supported", False))
    answer_text = str(parsed.get("answer", NOT_FOUND_RESPONSE)).strip()
    if not supported or not answer_text or NOT_FOUND_RESPONSE in answer_text.lower():
        return {
            "answer": NOT_FOUND_RESPONSE,
            "sources": [],
            "pages": [],
            "chunk_ids": [],
            "retrieved_chunks": retrieved_payload,
        }

    chunk_map = {item.chunk_id: item for item in retrieved}
    raw_ids = parsed.get("supporting_chunk_ids", [])
    valid_ids = [cid for cid in raw_ids if isinstance(cid, str) and cid in chunk_map]

    if not valid_ids:
        return {
            "answer": NOT_FOUND_RESPONSE,
            "sources": [],
            "pages": [],
            "chunk_ids": [],
            "retrieved_chunks": retrieved_payload,
        }

    pages: list[int] = []
    sources: list[str] = []
    for cid in valid_ids:
        page_num = chunk_map[cid].page
        if page_num not in pages:
            pages.append(page_num)
        label = f"Page {page_num} ({cid})"
        if label not in sources:
            sources.append(label)

    return {
        "answer": answer_text,
        "sources": sources,
        "pages": pages,
        "chunk_ids": valid_ids,
        "retrieved_chunks": retrieved_payload,
    }


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    result = answer_with_context(question)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
    }
