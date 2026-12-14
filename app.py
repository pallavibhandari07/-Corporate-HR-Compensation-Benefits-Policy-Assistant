"""Streamlit web interface for the Corporate HR, Compensation & Benefits Policy Assistant."""

import os
from dotenv import load_dotenv
import streamlit as st

from chatbot import DEFAULT_GEMINI_MODEL, NOT_FOUND_RESPONSE, answer_with_context
from pdf_loader import DEFAULT_PDF_PATH
from vector_store import build_or_load_vector_store, get_vector_store_stats

load_dotenv()

ASSESSMENT_QUESTIONS = [
    "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
]


@st.cache_resource(show_spinner="Loading persistent HR policy vector database...")
def initialize_vector_store():
    """Load persistent ChromaDB once per Streamlit session without re-embedding."""
    _, loaded_from_disk = build_or_load_vector_store()
    stats = get_vector_store_stats()
    stats["loaded_from_disk"] = loaded_from_disk
    return stats


def main() -> None:
    st.set_page_config(
        page_title="NovaPay HR Policy Assistant",
        page_icon="📘",
        layout="wide",
    )

    st.title("Corporate HR, Compensation & Benefits Policy Assistant")
    st.markdown(
        "Strictly grounded RAG assistant powered by **NovaPay Global Human Resources, "
        "Compensation & Benefits Manual** (`novapay_global_hr_manual_50p.pdf`). "
        "Every answer is derived exclusively from retrieved PDF pages with source references, "
        "or returns `[not found]` when evidence is absent."
    )

    stats = initialize_vector_store()

    with st.sidebar:
        st.header("Knowledge Base Info")
        st.markdown(f"**PDF Source:** `{DEFAULT_PDF_PATH.name}`")
        st.markdown("**Total Pages:** 50")
        st.markdown(f"**Indexed Chunks:** {stats['chunk_count']}")
        st.markdown(
            f"**DB Mode:** {'Reloaded from disk' if stats['loaded_from_disk'] else 'Newly built & persisted'}"
        )
        st.markdown(f"**Collection:** `{stats['collection_name']}`")
        st.markdown(
            f"**LLM Model:** `{os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)}`"
        )
        st.markdown(
            f"**Embedding Model:** `{os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')}`"
        )

        st.divider()
        st.subheader("Assessment Quick Questions")
        for idx, sample_q in enumerate(ASSESSMENT_QUESTIONS, 1):
            if st.button(f"Load Q{idx}", key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["question_input"] = sample_q

    if "question_input" not in st.session_state:
        st.session_state["question_input"] = ASSESSMENT_QUESTIONS[0]

    with st.form("hr_query_form"):
        question = st.text_area(
            "Ask an HR, Compensation, ESOP, Travel, or Benefits Policy Question:",
            key="question_input",
            height=100,
            placeholder="Type your HR policy question here...",
        )
        submitted = st.form_submit_button("Ask HR Assistant", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Please enter a policy question before submitting.")
            return

        try:
            with st.spinner("Retrieving relevant PDF sections and generating grounded answer..."):
                result = answer_with_context(question)
        except EnvironmentError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Error querying the RAG pipeline: {exc}")
            return

        st.subheader("Generated Answer")
        if result["answer"] == NOT_FOUND_RESPONSE:
            st.warning(f"`{NOT_FOUND_RESPONSE}` — This information is not present in the assigned PDF manual.")
        else:
            st.success(result["answer"])

        st.subheader("Source Page References")
        if result["sources"]:
            for src in result["sources"]:
                st.markdown(f"- **{src}**")
        else:
            st.markdown("_No supporting PDF sources (`[]`)._")

        with st.expander("Retrieved Context for Verification", expanded=True):
            chunks = result.get("retrieved_chunks", [])
            if not chunks:
                st.info("No chunks met the similarity threshold.")
            else:
                for chunk in chunks:
                    st.markdown(
                        f"**Page {chunk['page']}** | `{chunk['chunk_id']}` | "
                        f"Cosine Similarity: `{chunk['score']}`"
                    )
                    st.code(chunk["content"], language="text")


if __name__ == "__main__":
    main()
