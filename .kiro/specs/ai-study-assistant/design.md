# Design Document

## Overview

The AI Study Assistant Chatbot is a single-page Streamlit application that lets students upload PDF documents and interact with their content through a conversational RAG interface. All responses are grounded exclusively in the uploaded documents, and additional study tools (summaries, MCQs, flashcards, revision notes, exam questions) are generated from the same indexed corpus.

### Key Design Decisions

- **Streamlit** is chosen as the frontend because it enables rapid Python-native UI development with built-in session state, file upload widgets, and download buttons — removing the need for a separate frontend framework.
- **Google Gemini 2.5 Flash** is the LLM because it offers a large context window (1 M tokens), low latency, and native integration with `langchain-google-genai`.
- **FAISS** is used as the in-process vector store because it runs entirely in memory without a separate server, is well-supported by LangChain, and is well-suited to single-session workloads.
- **LangChain** provides the orchestration layer (retrieval chains, prompt templates, memory wrappers) so that the application does not need to implement these primitives from scratch.
- **PyPDF** is the PDF extraction library because it is pure-Python, well-maintained, and sufficient for text-layer PDFs.
- **ConversationBufferWindowMemory** (configurable window N, default 5) is used to maintain multi-turn context without unbounded prompt growth.

---

## Architecture

The system follows a layered architecture with a clear boundary between the Streamlit UI layer and the Python backend modules.

```mermaid
flowchart TD
    subgraph UI["Streamlit UI (app.py)"]
        direction TB
        Sidebar["Sidebar\n(Upload · Nav · Session Controls)"]
        ChatView["Chat View"]
        SummaryView["Summary View"]
        StudyToolsView["Study Tools View"]
    end

    subgraph Backend["Backend (src/)"]
        direction TB
        PDF["pdf_processor.py\nPyPDF · Splitter · Metadata"]
        VS["vector_store.py\nFAISS · Merge · Persist"]
        Embed["(GoogleGenerativeAIEmbeddings\nvia vector_store.py)"]
        RAG["rag_engine.py\nRetriever · Prompt · Memory"]
        CB["chatbot.py\nSession History · Coordinator"]
        SG["summary_generator.py\nOverview · Chapters · Key Points"]
        MG["mcq_generator.py\nMCQ · SAQ · Exam · Flashcards · Notes"]
        PT["prompt_templates.py\nAll LLM prompt strings"]
        UT["utils.py\nLogging · Path validation · Download"]
    end

    Gemini["Google Gemini 2.5 Flash (LLM)"]
    EnvAPI[".env / GOOGLE_API_KEY"]

    Sidebar -->|"validated PDF bytes"| PDF
    PDF -->|"chunks + metadata"| VS
    VS -->|"FAISS index"| RAG
    RAG -->|"prompt"| Gemini
    Gemini -->|"response"| RAG
    RAG -->|"answer + citations"| CB
    CB -->|"chat history"| ChatView
    VS --> SG
    VS --> MG
    SG --> SummaryView
    MG --> StudyToolsView
    EnvAPI -->|"GOOGLE_API_KEY"| Backend
    PT -->|"prompt strings"| RAG
    PT -->|"prompt strings"| SG
    PT -->|"prompt strings"| MG
```

### Request Flow — Chat Query

```mermaid
sequenceDiagram
    actor Student
    participant App as app.py
    participant CB as chatbot.py
    participant RAG as rag_engine.py
    participant VS as vector_store.py
    participant LLM as Gemini 2.5 Flash

    Student->>App: Submit question (≤ 2000 chars)
    App->>CB: ask(question)
    CB->>RAG: query(question, chat_history[-N:])
    RAG->>VS: similarity_search_with_score(question, k)
    VS-->>RAG: [(chunk, score), ...]
    alt score < threshold (0.7) OR no chunks
        RAG-->>CB: "I could not find this information..."
    else chunks found
        RAG->>LLM: prompt(context + history + question)
        LLM-->>RAG: answer text
        RAG-->>CB: answer + citations
    end
    CB-->>App: message + citations
    App->>Student: render conversation
```

---

## Components and Interfaces

### `app.py` — Entry Point and UI Coordinator

Responsibilities:
- Bootstrap Streamlit page config (title, layout, dark theme CSS injection).
- Load environment variables; halt with error message if `GOOGLE_API_KEY` is missing.
- Initialise `st.session_state` keys on first load.
- Render sidebar (upload widget, section selector, session controls, dark theme toggle).
- Dispatch to the active view (Chat / Summary / Study Tools).
- Inject custom CSS for dark theme support and chat bubble styling.

Key session state keys:

| Key | Type | Description |
|-----|------|-------------|
| `knowledge_base` | `FAISS \| None` | Current FAISS index |
| `chat_history` | `list[ChatMessage]` | Ordered message list |
| `generated_summary` | `str \| None` | Last generated summary text |
| `generated_study_materials` | `str \| None` | Last generated study materials text |
| `dark_theme` | `bool` | Current theme preference |
| `uploaded_filenames` | `list[str]` | Names of accepted PDFs |
| `app_version` | `str` | Application version string |

---

### `src/pdf_processor.py` — PDF Text Extraction and Chunking

```python
class PDFProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None: ...
    def extract_text_from_pdf(self, file_path: str) -> list[dict[str, Any]]: ...
    def process_pdfs(self, file_paths: list[str]) -> list[Document]: ...
    def _clean_text(self, text: str) -> str: ...
    def _validate_chunking_params(self) -> None: ...
```

- `extract_text_from_pdf` uses `pypdf.PdfReader` page by page; skips pages with empty text (logs WARNING).
- `_clean_text` strips leading/trailing whitespace and collapses `\n\n+` to `\n\n`.
- Returns `langchain.schema.Document` objects with `metadata = {"source": filename, "page": page_num}`.
- Raises `ValueError` for invalid chunk/overlap params before any I/O.
- Raises `RuntimeError` (caught and surfaced by `app.py`) for corrupted PDFs or fully empty documents.

---

### `src/vector_store.py` — FAISS Index Management

```python
class VectorStoreManager:
    def __init__(self, embedding_model: GoogleGenerativeAIEmbeddings) -> None: ...
    def create_or_merge_index(self, documents: list[Document]) -> bool: ...
    def similarity_search_with_score(
        self, query: str, k: int = 5
    ) -> list[tuple[Document, float]]: ...
    def has_index(self) -> bool: ...
    def clear(self) -> None: ...
    def _embed_with_retry(self, texts: list[str]) -> list[list[float]]: ...
```

- `create_or_merge_index`: if no index exists, calls `FAISS.from_documents`; otherwise calls `FAISS.merge_from` on a new temporary index.
- `_embed_with_retry`: implements exponential back-off (1 s, 2 s, 4 s) on `google.api_core.exceptions.GoogleAPIError`.
- Returns `True` on success, `False` (with logged reason) on save failure.
- `clear()` sets the internal `_index` to `None`.

---

### `src/rag_engine.py` — Retrieval and Generation

```python
class RAGEngine:
    def __init__(
        self,
        vector_store: VectorStoreManager,
        llm: ChatGoogleGenerativeAI,
        retrieval_k: int = 5,
        relevance_threshold: float = 0.7,
        history_window: int = 5,
    ) -> None: ...

    def query(
        self, question: str, chat_history: list[ChatMessage]
    ) -> RAGResponse: ...

    def _build_prompt(
        self, question: str, context_docs: list[Document], history_window: list[ChatMessage]
    ) -> str: ...

    def _extract_citations(self, docs: list[Document]) -> list[Citation]: ...
```

**`RAGResponse` dataclass:**
```python
@dataclass
class RAGResponse:
    answer: str
    citations: list[Citation]
    success: bool
```

**`Citation` dataclass:**
```python
@dataclass
class Citation:
    source: str          # PDF filename
    page: int | None     # page number, None if unavailable
```

- Uses `VectorStoreManager.similarity_search_with_score`; filters by `relevance_threshold`.
- Passes the last `history_window` turns of `chat_history` as formatted text in the prompt.
- Wraps the LLM call in a 30-second `asyncio.wait_for` timeout; returns error `RAGResponse` on timeout without touching history.
- Prompts loaded from `prompt_templates.py`.

---

### `src/chatbot.py` — Conversation Coordinator

```python
@dataclass
class ChatMessage:
    role: str          # "user" | "assistant"
    content: str
    citations: list[Citation] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)

class Chatbot:
    def __init__(self, rag_engine: RAGEngine) -> None: ...
    def ask(self, question: str) -> ChatMessage: ...
    def get_history(self) -> list[ChatMessage]: ...
    def clear_history(self) -> None: ...
    def export_history_txt(self) -> str: ...
```

- `ask` appends user message, calls `RAGEngine.query`, appends assistant message only on success.
- On `RAGEngine` error, appends an assistant error message but does not append the user message again.
- `export_history_txt` serialises to `"[ROLE] content\n---\n"` format.

---

### `src/summary_generator.py` — Document Summarisation

```python
class SummaryGenerator:
    def __init__(self, vector_store: VectorStoreManager, llm: ChatGoogleGenerativeAI) -> None: ...
    def generate(self) -> SummaryResult: ...
    def to_txt(self, result: SummaryResult) -> str: ...

@dataclass
class SummaryResult:
    overview: str
    chapter_summary: str | None   # None when no headings detected
    key_points: list[str]         # 5–10 items
    has_chapter_summary: bool
```

- Retrieves a broad sample of chunks (top-30 by diverse similarity) to cover the document.
- Uses separate LLM calls for each artefact type (overview, chapters, key points).
- Returns `SummaryResult` with `chapter_summary=None` and `has_chapter_summary=False` when no headings are found.

---

### `src/mcq_generator.py` — Study Material Generation

```python
class MCQGenerator:
    def __init__(self, vector_store: VectorStoreManager, llm: ChatGoogleGenerativeAI) -> None: ...
    def generate_mcqs(self, count: int = 10) -> str: ...
    def generate_short_answer_questions(self, count: int = 10) -> str: ...
    def generate_exam_questions(self, count: int = 10) -> str: ...
    def generate_revision_notes(self) -> str: ...
    def generate_flashcards(self, count: int = 10) -> str: ...
```

- All methods retrieve relevant chunks from `VectorStoreManager` and pass them with the appropriate prompt template to the LLM.
- `count` is clamped to `[1, 50]` before use.
- Each method returns a formatted plain-text string ready for display and download.

---

### `src/prompt_templates.py` — Prompt Library

Defines all prompt template strings as module-level constants (no classes needed):

```python
RAG_SYSTEM_PROMPT: str          # Instructs LLM to answer only from context
RAG_USER_PROMPT_TEMPLATE: str   # Slots: {context}, {history}, {question}
SUMMARY_OVERVIEW_PROMPT: str
SUMMARY_CHAPTER_PROMPT: str
SUMMARY_KEY_POINTS_PROMPT: str
MCQ_PROMPT_TEMPLATE: str        # Slot: {context}, {count}
SHORT_ANSWER_PROMPT_TEMPLATE: str
EXAM_QUESTIONS_PROMPT_TEMPLATE: str
REVISION_NOTES_PROMPT_TEMPLATE: str
FLASHCARD_PROMPT_TEMPLATE: str
```

The RAG system prompt contains the critical constraint:
> "Answer ONLY using the information in the context below. If the context does not contain sufficient information to answer the question, respond with exactly: 'I could not find this information in the uploaded document.' Do not use any external knowledge."

---

### `src/utils.py` — Cross-Cutting Utilities

```python
def setup_logging(app_version: str) -> logging.Logger: ...
def validate_upload_path(file_path: str, upload_dir: str = "data/uploads/") -> bool: ...
def validate_file_size(file_bytes: bytes, filename: str, max_bytes: int = 52_428_800) -> None: ...
def validate_pdf_extension(filename: str) -> bool: ...
def format_timestamp_utc() -> str: ...          # Returns YYYYMMDD_HHMMSS
def generate_download_filename(prefix: str) -> str: ...
```

- `validate_upload_path` resolves `os.path.realpath` and checks the prefix against the canonical upload directory.
- `validate_file_size` raises `ValueError` with filename and actual size if `len(file_bytes) > max_bytes`.
- `setup_logging` configures the root logger with both a stream handler (INFO+) and an optional rotating file handler.

---

## Data Models

### Document Chunk (LangChain `Document`)

```
Document
  page_content: str       # cleaned text chunk
  metadata:
    source: str           # original PDF filename
    page: int             # 0-indexed page number from PyPDF
```

### Chat Message

```
ChatMessage
  role: "user" | "assistant"
  content: str
  citations: list[Citation]
  timestamp: datetime (UTC)
```

### Citation

```
Citation
  source: str             # PDF filename
  page: int | None        # None when page metadata is missing
```

### RAG Response

```
RAGResponse
  answer: str
  citations: list[Citation]
  success: bool
```

### Summary Result

```
SummaryResult
  overview: str
  chapter_summary: str | None
  key_points: list[str]     # len in [5, 10]
  has_chapter_summary: bool
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: PDF validation rejects invalid files without halting valid ones

*For any* batch of uploaded files containing a mix of valid PDFs and invalid files (wrong extension or zero-byte), the system SHALL reject every invalid file with a per-file error message and still process all valid PDFs to completion, resulting in only valid files being represented in the Knowledge Base.

**Validates: Requirements 1.2, 1.3**

---

### Property 2: Chunking parameter bounds enforcement

*For any* chunk size outside [100, 2000] or any overlap value outside [0, 500] or any overlap ≥ chunk size, `PDFProcessor` SHALL raise a `ValueError` identifying the invalid parameter before any PDF I/O occurs.

**Validates: Requirements 2.4, 2.8**

---

### Property 3: Chunk metadata round-trip

*For any* PDF document, every `Document` chunk produced by `PDFProcessor.process_pdfs` SHALL carry a `metadata["source"]` equal to the input filename and a `metadata["page"]` that is a non-negative integer referencing the page from which the text was extracted.

**Validates: Requirements 2.5, 4.4**

---

### Property 4: RAG grounding constraint

*For any* user question and any Knowledge Base state where the relevance threshold is met, the LLM prompt constructed by `RAGEngine` SHALL contain the exact grounding instruction from `RAG_SYSTEM_PROMPT` prohibiting external knowledge.

**Validates: Requirements 4.2, 6.1, 6.3**

---

### Property 5: No-knowledge-base short-circuit

*For any* question submitted when no FAISS index exists in the current session, `RAGEngine.query` SHALL return a `RAGResponse` with `answer = "Please upload a PDF document before asking questions."` and `success = False`, without calling the LLM.

**Validates: Requirements 4.6**

---

### Property 6: Low-relevance short-circuit

*For any* question where all retrieved chunks have a relevance score below the configured threshold, `RAGEngine.query` SHALL return `answer = "I could not find this information in the uploaded document."` and `success = False`, without calling the LLM.

**Validates: Requirements 4.5, 6.2**

---

### Property 7: Chat history append invariant

*For any* successful chat interaction, the chat history length after `Chatbot.ask` SHALL be exactly two more than before (one user message appended, one assistant message appended), and the last two messages SHALL have roles `"user"` and `"assistant"` in that order.

**Validates: Requirements 5.3, 5.4**

---

### Property 8: Failed query preserves history

*For any* chat interaction where `RAGEngine.query` returns `success = False`, the chat history before and after the call SHALL contain the same number of user messages (no duplicate user message appended).

**Validates: Requirements 5.5**

---

### Property 9: MCQ count clamping

*For any* requested count value, `MCQGenerator` methods SHALL generate a number of items equal to `clamp(count, 1, 50)`, never fewer than 1 or more than 50.

**Validates: Requirements 8.7**

---

### Property 10: Download filename timestamp format

*For any* invocation of `generate_download_filename`, the returned string SHALL match the pattern `<prefix>_YYYYMMDD_HHMMSS.<ext>` where the timestamp component represents a valid UTC datetime.

**Validates: Requirements 10.3**

---

### Property 11: Path traversal prevention

*For any* file path string (including `../../` sequences, absolute paths, and symlinked paths), `validate_upload_path` SHALL return `False` for any path whose resolved absolute path does not begin with the canonical `data/uploads/` directory.

**Validates: Requirements 11.4**

---

### Property 12: File size enforcement

*For any* uploaded file whose byte length exceeds 52,428,800 (50 MiB), `validate_file_size` SHALL raise a `ValueError` containing the filename and actual size, and no bytes SHALL be written to disk.

**Validates: Requirements 11.5**

---

### Property 13: Embedding retry then fail-safe

*For any* sequence of embedding API calls where every attempt raises `GoogleAPIError`, `VectorStoreManager._embed_with_retry` SHALL attempt exactly 4 total calls (1 initial + 3 retries) before raising an exception, with delays of 1 s, 2 s, and 4 s between attempts, and the FAISS index SHALL NOT be updated with any partial result.

**Validates: Requirements 3.5, 3.6**

---

### Property 14: New session clears all state

*For any* session state (any combination of uploaded documents, chat history, and generated artefacts), activating the "New Session" control SHALL result in `knowledge_base = None`, `chat_history = []`, `generated_summary = None`, `generated_study_materials = None`, and `uploaded_filenames = []`.

**Validates: Requirements 10.2**

---

## Error Handling

| Error Condition | Detection Point | Handling Strategy | User Message |
|----------------|----------------|-------------------|--------------|
| Missing `GOOGLE_API_KEY` | `app.py` startup | Halt init, display error, no API calls | "Set `GOOGLE_API_KEY` in your `.env` file." |
| Invalid file extension / zero-byte | `utils.validate_pdf_extension` | Skip file, continue batch | "File `{name}` is not a valid PDF." |
| File exceeds 50 MB | `utils.validate_file_size` | Discard file, no disk write | "File `{name}` ({size} MB) exceeds the 50 MB limit." |
| Path traversal attempt | `utils.validate_upload_path` | Discard file, no disk write | "Invalid file path detected for `{name}`." |
| Corrupted PDF | `pdf_processor.extract_text_from_pdf` | Raise `RuntimeError`, caught by app | "Could not read `{name}`. The file may be corrupted." |
| Fully empty PDF | `pdf_processor.process_pdfs` | Raise `RuntimeError`, caught by app | "`{name}` contains no readable text." |
| Invalid chunk params | `pdf_processor._validate_chunking_params` | Raise `ValueError` before I/O | Internal; logged at ERROR |
| Embedding API failure after retries | `vector_store._embed_with_retry` | Raise exception, no partial index | "Embedding failed after retries. Please try again." |
| No knowledge base on query | `rag_engine.query` | Return fixed message | "Please upload a PDF document before asking questions." |
| Below-threshold retrieval | `rag_engine.query` | Return fixed message, skip LLM | "I could not find this information in the uploaded document." |
| LLM timeout (30 s) | `rag_engine.query` | Return error response, preserve history | "The response could not be generated. Please try again." |
| LLM call failure (summary/study) | `summary_generator` / `mcq_generator` | Display error, show no partial content | "Generation failed. Please try again." |
| Unhandled exception | `app.py` top-level try/except | Log at ERROR, display generic message | "An unexpected error occurred. Please refresh the page." |

All exceptions are logged at ERROR level with full traceback via Python's `logging` module. Raw tracebacks and internal paths are never surfaced to the user.

---

## Testing Strategy

### Unit Tests

Focus on pure logic functions and class methods in isolation, using mocks for external APIs and I/O:

- **`PDFProcessor`**: text cleaning with various whitespace inputs; chunk param validation for boundary values; metadata attachment to chunks; empty-page skip behaviour.
- **`VectorStoreManager`**: retry logic with mocked `GoogleAPIError`; merge behaviour (index grows after second batch); path validation edge cases.
- **`RAGEngine`**: no-knowledge-base short-circuit; below-threshold short-circuit; citation extraction when page metadata is absent; LLM timeout path.
- **`Chatbot`**: history append on success; history preservation on failure; export format.
- **`utils`**: path traversal strings; file size boundary (50 MB - 1 byte passes, 50 MB + 1 byte fails); timestamp format regex.
- **`prompt_templates`**: presence of the required grounding instruction string in `RAG_SYSTEM_PROMPT`.

### Property-Based Tests

Use **Hypothesis** (Python PBT library) with a minimum of 100 iterations per property.

Each test is tagged with: `# Feature: ai-study-assistant, Property {N}: {property_text}`

Properties to implement as Hypothesis tests:

| Property | Strategy |
|----------|----------|
| P2: Chunking param bounds | `st.integers()` for chunk_size and overlap covering valid/invalid ranges |
| P3: Chunk metadata round-trip | `st.text()` + `st.just(filename)` generating synthetic PDFs via `pypdf` in-memory |
| P5: No-knowledge-base short-circuit | `st.text(min_size=1)` for question; assert exact return string |
| P6: Low-relevance short-circuit | `st.floats(max_value=0.69)` for mock scores; assert exact return string |
| P7: Chat history append invariant | `st.lists(st.text())` for prior history; assert length and role ordering |
| P8: Failed query preserves history | Mock `RAGEngine.query` to return `success=False`; assert user message count unchanged |
| P9: MCQ count clamping | `st.integers()` across full integer range; assert clamp behavior |
| P10: Download filename format | `st.just(datetime.utcnow())` + regex assertion |
| P11: Path traversal prevention | `st.text()` including `../`, absolute paths, null bytes |
| P12: File size enforcement | `st.integers(min_value=52_428_801)` for byte lengths |
| P13: Retry then fail-safe | `st.integers(min_value=1, max_value=10)` for chunk counts; mock always-failing API |
| P14: New session clears all state | `st.fixed_dictionaries(...)` for arbitrary prior state shapes |

### Integration Tests

- End-to-end PDF → chunk → embed → retrieve → answer with a real small PDF fixture and mocked Gemini API.
- FAISS merge: upload two PDF batches; verify combined index has chunks from both.
- Download button: verify generated `.txt` file content matches expected format for chat history and study materials.

### Manual / Smoke Tests

- Verify `GOOGLE_API_KEY` absence halts startup with correct message.
- Verify dark theme toggle persists within session.
- Verify horizontal scrollbar absent on 768 px viewport.
- Verify loading spinners appear for operations > 500 ms.
