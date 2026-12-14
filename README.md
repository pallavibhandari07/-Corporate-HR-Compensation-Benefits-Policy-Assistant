# Corporate HR, Compensation & Benefits Policy Assistant

A strictly PDF-grounded Retrieval-Augmented Generation (RAG) assistant built with **Python, LangChain, PyMuPDF, SentenceTransformers, ChromaDB, Gemini API, and Streamlit**. The application answers employee queries exclusively from NovaPay's 50-page Global HR Manual (`novapay_global_hr_manual_50p.pdf`), returns verifiable page and chunk references for supported answers, and strictly outputs `[not found]` whenever requested information is absent from the PDF.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Technologies Used](#technologies-used)
- [RAG Architecture & Complete Workflow](#rag-architecture--complete-workflow)
- [Implementation Details](#implementation-details)
  - [1. PDF Ingestion & Cleaning (`pdf_loader.py`)](#1-pdf-ingestion--cleaning-pdf_loaderpy)
  - [2. Text Chunking Strategy (`text_splitter.py`)](#2-text-chunking-strategy-text_splitterpy)
  - [3. Embedding Generation (`embeddings.py`)](#3-embedding-generation-embeddingspy)
  - [4. Persistent ChromaDB Storage (`vector_store.py`)](#4-persistent-chromadb-storage-vector_storepy)
  - [5. Semantic Retrieval & Grounded Generation (`retriever.py`, `chatbot.py`)](#5-semantic-retrieval--grounded-generation-retrieverpy-chatbotpy)
  - [6. Strict PDF Grounding & `[not found]` Handling](#6-strict-pdf-grounding--not-found-handling)
- [Required `answer()` Function](#required-answer-function)
- [Assessment Verification Results](#assessment-verification-results)
  - [Expected vs. Actual Comparison](#expected-vs-actual-comparison)
  - [Actual Generated Outputs & Source References](#actual-generated-outputs--source-references)
  - [Extra Unsupported-Information Test](#extra-unsupported-information-test)
- [Execution Screenshots](#execution-screenshots)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Running the Application & Tests](#running-the-application--tests)

---

## Project Overview

Employees frequently need fast, accurate answers regarding corporate compensation, Employee Stock Ownership Plans (ESOPs), international business travel caps, and parental leave entitlements. General-purpose LLMs risk hallucinating policy thresholds or mixing external assumptions with internal rules.

This assistant solves that problem by building a local, persistent semantic index over **`data/novapay_global_hr_manual_50p.pdf`** (50 pages) and enforcing strict evidence verification before returning any response.

---

## Problem Statement

Develop a RAG-based HR policy assistant using the company's employee handbook (`novapay_global_hr_manual_50p.pdf`). The system must answer employee queries related to compensation, Employee Stock Ownership Plans (ESOPs), cafeteria facilities, travel reimbursement, leave policies, and employee benefits—grounded **only** in the assigned PDF, citing page numbers/chunk IDs, and returning `[not found]` whenever the manual does not contain supporting evidence.

---

## Technologies Used

| Component | Technology / Package | Purpose |
|---|---|---|
| Language | Python 3.13 | Core application & RAG pipeline |
| Web UI | Streamlit (`streamlit>=1.51.0`) | Interactive policy assistant interface |
| Orchestration | LangChain (`langchain`, `langchain-core`) | Document schema, splitters, & LLM bindings |
| PDF Extraction | PyMuPDF (`pymupdf`) | Page-by-page text extraction with page numbers |
| Chunking | `RecursiveCharacterTextSplitter` | Overlapping semantic text chunks |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (`langchain-huggingface`) | Local normalized dense vector embeddings |
| Vector Database | ChromaDB (`chromadb`, `langchain-chroma`) | Persistent local cosine-similarity vector store |
| LLM Generation | Gemini API (`gemini-3.5-flash-lite` via `langchain-google-genai`) | Evidence-verified answer synthesis |
| Configuration | `python-dotenv` | Environment variable & API key management |

---

## RAG Architecture & Complete Workflow

```text
novapay_global_hr_manual_50p.pdf (50 pages)
   │
   ▼  PyMuPDF extraction + whitespace/artifact cleaning (pdf_loader.py)
50 Page-Level LangChain Documents (metadata: source, page, total_pages)
   │
   ▼  RecursiveCharacterTextSplitter (chunk_size=600, chunk_overlap=120)
185 Overlapping Chunks (metadata: page, chunk_index, chunk_id)
   │
   ▼  HuggingFaceEmbeddings (all-MiniLM-L6-v2, normalized L2)
384-Dimensional Semantic Vectors
   │
   ▼  Persistent ChromaDB (chroma_db/, collection: novapay_hr_policy, cosine)
Reloaded on subsequent runs without re-embedding (vector_store.py)
   │
   ▼  Semantic Similarity Search (top_k=4, min_similarity=0.25)
Retrieved Context Chunks + Cosine Similarity Scores (retriever.py)
   │
   ▼  Strictly Grounded Gemini Prompt (JSON evidence check, chatbot.py)
   ├── Supported by retrieved text ─▶ Concise Answer + Page & Chunk Sources
   └── Insufficient / absent info  ─▶ {"answer": "[not found]", "sources": []}
```

---

## Implementation Details

### 1. PDF Ingestion & Cleaning (`pdf_loader.py`)
- Opens `data/novapay_global_hr_manual_50p.pdf` with `pymupdf.open()`.
- Iterates over all **50 pages** (`1` to `50`), extracts text, normalizes line endings (`\r\n` → `\n`), replaces non-breaking spaces and broken-hyphen replacement glyphs (`\ufffd` → `-`), and collapses redundant whitespace.
- Stores `source`, `page` (1-indexed), and `total_pages` in each `Document.metadata`.

### 2. Text Chunking Strategy (`text_splitter.py`)
- Uses `RecursiveCharacterTextSplitter` with:
  - `chunk_size = 600` characters
  - `chunk_overlap = 120` characters
  - `separators = ["\n\n", "\n", ". ", " ", ""]`
- Produces **185 overlapping chunks** across the 50 pages.
- Assigns deterministic `chunk_index` and `chunk_id` values (`page_<page>_chunk_<idx>`) to every chunk while preserving page metadata.
- Keeping `chunk_size=600` with `120` overlap ensures specific policy clauses (such as ESOP vesting on Page 11, hotel caps on Page 27, and paternity leave on Page 39) remain semantically dense and self-contained.

### 3. Embedding Generation (`embeddings.py`)
- Uses `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`) cached via `@lru_cache` with `normalize_embeddings=True` on CPU.
- Normalizing vectors ensures ChromaDB cosine distance maps directly to cosine similarity (`similarity = 1.0 - distance`).

### 4. Persistent ChromaDB Storage (`vector_store.py`)
- Stores vectors locally under `chroma_db/` in collection `novapay_hr_policy` configured with `{"hnsw:space": "cosine"}` and deterministic chunk IDs.
- **Persistent Reload:** `build_or_load_vector_store()` checks `_existing_document_count()` on startup. When the persisted collection already contains vectors (`185` chunks), it reloads the Chroma collection directly from disk (`loaded_from_disk=True`) **without re-running PDF extraction or re-generating embeddings**.

### 5. Semantic Retrieval & Grounded Generation (`retriever.py`, `chatbot.py`)
- `retrieve_relevant_chunks()` queries ChromaDB with `similarity_search_with_score(question, k=4)` and filters chunks with `similarity >= 0.25`.
- `chatbot.py` passes the formatted chunks (annotated with `Page`, `chunk_id`, and `similarity`) to `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite` by default, configurable via `GEMINI_MODEL`).
- The LLM responds in structured JSON (`supported`, `answer`, `supporting_chunk_ids`), and `_extract_response_text()` safely handles both string and structured list content blocks returned by `langchain-google-genai`.

### 6. Strict PDF Grounding & `[not found]` Handling
Multiple safeguards prevent hallucinations:
1. **Retrieval Gate:** Empty queries or queries with zero chunks meeting `min_similarity=0.25` immediately return `{"answer": "[not found]", "sources": []}`.
2. **System Prompt Rules:** Explicitly instructs Gemini to rely **only** on the provided PDF excerpts and return `supported: false` + `[not found]` if evidence is missing.
3. **Citation Validation:** Every `supporting_chunk_ids` entry returned by the model is verified against the actually retrieved chunk IDs; if no valid supporting chunk IDs exist or `supported` is `false`, `answer()` normalizes strictly to `{"answer": "[not found]", "sources": []}`.

---

## Required `answer()` Function

Implemented in [`chatbot.py`](chatbot.py):

```python
def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
```

Example usage:

```python
from chatbot import answer

res = answer(
    "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?"
)
print(res)
# {
#     "answer": "The cliff period for Band-3 ESOP grants is a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters.",
#     "sources": ["Page 11 (page_11_chunk_0)", "Page 11 (page_11_chunk_1)"]
# }
```

---

## Assessment Verification Results

All tests below were executed directly against the live RAG pipeline (`python3 test_rag.py`) and verified in the running Streamlit application (`app.py`).

### Expected vs. Actual Comparison

| # | Assessment Question | Expected from PDF Manual | Actual RAG Output | Match? |
|---|---|---|---|---|
| **Q1** | Cliff period & total vesting schedule for Band-3 ESOPs? | 1-year (12-month) cliff (25% vests); 4-year (48-month) total schedule, remaining 75% quarterly over 12 quarters (Page 11, Section 3.1). | **Matched** — Accurately states 1-year (12-month) cliff, 25% cliff vest, 4-year (48-month) schedule, 75% over 12 quarters; cites Page 11. | Yes |
| **Q2** | Items on the 4th-floor cafeteria lunch menu for this Friday? | Not present anywhere in the 50-page PDF → `[not found]`. | **Matched** — `[not found]` with `sources: []`. | Yes |
| **Q3** | Max daily hotel-lodging reimbursement limit (USD) for Tier-1 international cities? | `$350 USD per night` excluding local occupancy taxes (Page 27, Section 6.2). | **Matched** — `$350 USD per night`; cites Page 27. | Yes |
| **Q4** | Paid paternity leave weeks & period after child's birth? | `6 weeks` (30 working days) 100% paid; must be taken within `6 months (26 weeks)` of birth or adoption placement (Page 39, Section 8.4). | **Matched** — Accurately states 6 weeks within 6 months (26 weeks); cites Page 39. | Yes |
| **Q5** | Annual percentage rate (APR) on NovaPay's consumer gold credit card? | Not present anywhere in the 50-page PDF → `[not found]`. | **Matched** — `[not found]` with `sources: []`. | Yes |

### Actual Generated Outputs & Source References

Recorded directly from running `python3 test_rag.py`:

- **Q1:** *What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?*
  - **Answer:** `The cliff period for Band-3 ESOP grants is a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters.`
  - **Sources:** `['Page 11 (page_11_chunk_0)', 'Page 11 (page_11_chunk_1)']`
  - **Top Retrieval Hit:** `Page 11 (page_11_chunk_0)` | Cosine Similarity: `0.6905`

- **Q2:** *Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`
  - **Top Retrieval Hit:** `Page 9 (page_9_chunk_2)` | Cosine Similarity: `0.2765` (rejected by strict evidence verification)

- **Q3:** *What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?*
  - **Answer:** `$350 USD per night`
  - **Sources:** `['Page 27 (page_27_chunk_1)']`
  - **Top Retrieval Hit:** `Page 27 (page_27_chunk_1)` | Cosine Similarity: `0.7426`

- **Q4:** *How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?*
  - **Answer:** `Full-time employees are entitled to 6 weeks of paid paternity leave, which must be taken within 6 months (26 weeks) of the date of birth or adoption placement.`
  - **Sources:** `['Page 39 (page_39_chunk_0)', 'Page 39 (page_39_chunk_1)']`
  - **Top Retrieval Hit:** `Page 39 (page_39_chunk_1)` | Cosine Similarity: `0.6862`

- **Q5:** *What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?*
  - **Answer:** `[not found]`
  - **Sources:** `[]`
  - **Top Retrieval Hit:** `Page 11 (page_11_chunk_1)` | Cosine Similarity: `0.333` (rejected by strict evidence verification)

### Extra Unsupported-Information Test

- **Question:** `What is the Wi-Fi password for the Singapore office guest network?`
- **Answer:** `[not found]`
- **Sources:** `[]`

---

## Execution Screenshots

Screenshots captured from the running Streamlit application at `http://localhost:8501`:

### Q1 — Band-3 ESOP Cliff Period & Vesting Schedule (Page 11)
![Q1 ESOP Vesting Schedule](screenshots/q1_esop_vesting.png)

### Q2 — 4th-Floor Cafeteria Lunch Menu (`[not found]`)
![Q2 Cafeteria Menu Not Found](screenshots/q2_cafeteria_not_found.png)

### Q3 — Tier-1 International Hotel Lodging Cap (Page 27)
![Q3 Hotel Lodging Cap](screenshots/q3_hotel_lodging.png)

### Q4 — Paid Paternity Leave Entitlement (Page 39)
![Q4 Paternity Leave](screenshots/q4_paternity_leave.png)

### Q5 — NovaPay Consumer Gold Credit Card APR (`[not found]`)
![Q5 Gold Credit Card APR Not Found](screenshots/q5_credit_card_not_found.png)

---

## Project Structure

```text
Corporate-HR-Compensation-Benefits-Policy-Assistant/
│
├── app.py                     # Streamlit web interface
├── pdf_loader.py              # PyMuPDF text extraction & cleaning (50 pages)
├── text_splitter.py           # Overlapping chunking + deterministic chunk IDs
├── embeddings.py              # Cached HuggingFace SentenceTransformer embeddings
├── vector_store.py            # Persistent ChromaDB creation & reload logic
├── retriever.py               # Cosine similarity search over ChromaDB
├── chatbot.py                 # Gemini RAG generation + required answer() API
├── test_rag.py                # End-to-end verification suite
├── requirements.txt           # Python dependencies
├── .env.example               # Template environment configuration
├── .gitignore                 # Excludes .env, chroma_db/, __pycache__/, etc.
├── README.md                  # Complete project & assessment documentation
│
├── data/
│   └── novapay_global_hr_manual_50p.pdf
│
├── chroma_db/                 # Local persistent ChromaDB (gitignored)
└── screenshots/               # Actual Streamlit execution screenshots
```

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/pallavibhandari07/-Corporate-HR-Compensation-Benefits-Policy-Assistant.git
   cd -Corporate-HR-Compensation-Benefits-Policy-Assistant
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set your Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   ```

---

## Running the Application & Tests

1. **Run the end-to-end RAG verification script:**
   ```bash
   python3 test_rag.py
   ```
   This verifies 50-page PDF ingestion, 185 overlapping chunks, ChromaDB disk persistence/reload, semantic retrieval, all 5 mandatory assessment questions, and `[not found]` behavior on unavailable information.

2. **Start the Streamlit HR Policy Assistant:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser to ask policy questions, inspect source page citations, and verify retrieved PDF chunks.
