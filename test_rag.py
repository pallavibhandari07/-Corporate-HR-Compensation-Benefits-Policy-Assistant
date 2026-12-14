"""End-to-end verification script for the NovaPay HR Policy RAG Assistant."""

from pathlib import Path

from chatbot import NOT_FOUND_RESPONSE, answer, answer_with_context
from pdf_loader import load_pdf_documents
from retriever import retrieve_relevant_chunks
from text_splitter import split_documents
from vector_store import build_or_load_vector_store, get_vector_store_stats

ASSESSMENT_QUESTIONS = [
    (
        "Q1",
        "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    ),
    (
        "Q2",
        "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    ),
    (
        "Q3",
        "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    ),
    (
        "Q4",
        "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    ),
    (
        "Q5",
        "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
    ),
]

EXTRA_UNAVAILABLE_QUESTION = (
    "What is the Wi-Fi password for the Singapore office guest network?"
)


def run_verification() -> None:
    print("=== 1. PDF Ingestion Verification ===")
    docs = load_pdf_documents()
    assert len(docs) == 50, f"Expected 50 pages, got {len(docs)}"
    assert docs[0].metadata["page"] == 1
    assert docs[-1].metadata["page"] == 50
    print(f"Verified all {len(docs)} PDF pages extracted with page metadata.")

    print("\n=== 2. Text Chunking & Metadata Verification ===")
    chunks = split_documents(docs)
    assert len(chunks) > 50
    assert all("page" in c.metadata and "chunk_id" in c.metadata for c in chunks)
    print(f"Created {len(chunks)} overlapping chunks. Sample metadata: {chunks[0].metadata}")

    print("\n=== 3. Persistent ChromaDB Reload Verification ===")
    vs, loaded = build_or_load_vector_store()
    stats = get_vector_store_stats()
    print(f"ChromaDB loaded_from_disk={loaded}, stats={stats}")
    assert stats["chunk_count"] == len(chunks)

    print("\n=== 4. Semantic Retrieval Verification ===")
    q1_chunks = retrieve_relevant_chunks(ASSESSMENT_QUESTIONS[0][1], vector_store=vs)
    assert any(c.page == 11 for c in q1_chunks), "Expected Page 11 for Q1"
    print(f"Q1 top chunk: page={q1_chunks[0].page}, chunk_id={q1_chunks[0].chunk_id}, score={q1_chunks[0].score}")

    print("\n=== 5. Five Mandatory Assessment Questions ===")
    for label, question in ASSESSMENT_QUESTIONS:
        res = answer(question)
        detail = answer_with_context(question)
        print(f"\n[{label}] {question}")
        print(f"Answer : {res['answer']}")
        print(f"Sources: {res['sources']}")
        if detail["retrieved_chunks"]:
            top = detail["retrieved_chunks"][0]
            print(f"Top Hit: Page {top['page']} ({top['chunk_id']}) | score={top['score']}")

    print("\n=== 6. Extra Unavailable-Information Verification ===")
    extra_res = answer(EXTRA_UNAVAILABLE_QUESTION)
    print(f"Question: {EXTRA_UNAVAILABLE_QUESTION}")
    print(f"Answer  : {extra_res['answer']}")
    print(f"Sources : {extra_res['sources']}")
    assert extra_res["answer"] == NOT_FOUND_RESPONSE
    assert extra_res["sources"] == []
    print("\nAll verification checks passed!")


if __name__ == "__main__":
    run_verification()
