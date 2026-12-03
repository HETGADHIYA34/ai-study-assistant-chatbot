# Implementation Plan: AI Study Assistant Chatbot

## Overview

Incremental implementation of the AI Study Assistant Chatbot in Python using Streamlit, LangChain, Google Gemini 2.5 Flash, FAISS, and Hypothesis for property-based testing. Each task builds on the previous, starting with cross-cutting utilities and ending with the Streamlit UI wiring everything together.

## Tasks

- [x] 1. Project scaffolding and environment setup
  - Create the directory structure: `src/`, `data/uploads/`, `data/vector_store/`, `assets/`
  - Populate `requirements.txt` with all pinned dependencies: `streamlit`, `langchain`, `langchain-google-genai`, `google-generativeai`, `faiss-cpu`, `pypdf`, `python-dotenv`, `hypothesis`, `pytest`, `flake8`
  - Create `.env` with a `GOOGLE_API_KEY=` placeholder (value left blank)
  - Write `README.md` with project overview, setup instructions, and how to run (`streamlit run app.py`)
  - Create empty `__init__.py` in `src/` to mark it as a package
  - _Requirements: 11.1, 11.2, 12.6_

- [x] 2. Implement `src/utils.py` — cross-cutting utilities
  - [x] 2.1 Implement `setup_logging`, `format_timestamp_utc`, and `generate_download_filename`
    - `setup_logging(app_version)` configures root logger with a stream handler at INFO and logs startup message including app version and Python version in `major.minor.patch` format
    - `format_timestamp_utc()` returns `YYYYMMDD_HHMMSS` string from `datetime.utcnow()`
    - `generate_download_filename(prefix, ext)` returns `"{prefix}_{timestamp}.{ext}"`
    - Add type hints and Google-style docstrings on all public functions
    - _Requirements: 12.4, 12.5, 10.3_

  - [x] 2.2 Implement `validate_pdf_extension`, `validate_file_size`, and `validate_upload_path`
    - `validate_pdf_extension(filename)` returns `True` iff the filename ends with `.pdf` (case-insensitive)
    - `validate_file_size(file_bytes, filename, max_bytes=52_428_800)` raises `ValueError` with filename and actual size if `len(file_bytes) > max_bytes`
    - `validate_upload_path(file_path, upload_dir="data/uploads/")` resolves `os.path.realpath` of both paths and returns `False` if the file path does not start with the canonical upload directory prefix
    - _Requirements: 1.2, 11.4, 11.5_

  - [x] 2.3 Write property test for `validate_upload_path` (Property 11)
    - **Property 11: Path traversal prevention**
    - **Validates: Requirements 11.4**
    - Use `hypothesis.strategies.text()` including `../`, absolute paths, and null-byte sequences; assert `validate_upload_path` returns `False` for any path whose real path does not start with the canonical upload dir

  - [x] 2.4 Write property test for `validate_file_size` (Property 12)
    - **Property 12: File size enforcement**
    - **Validates: Requirements 11.5**
    - Use `hypothesis.strategies.integers(min_value=52_428_801)` for oversized byte lengths and `hypothesis.strategies.integers(min_value=0, max_value=52_428_800)` for valid sizes; assert `ValueError` is raised iff `len(file_bytes) > 52_428_800`

  - [x] 2.5 Write property test for `generate_download_filename` (Property 10)
    - **Property 10: Download filename timestamp format**
    - **Validates: Requirements 10.3**
    - Generate arbitrary `prefix` strings; assert the returned filename matches regex `^.+_\d{8}_\d{6}\..+$` and the timestamp component represents a valid UTC datetime

- [x] 3. Implement `src/prompt_templates.py` — all LLM prompt constants
  - [x] 3.1 Define all module-level prompt string constants
    - `RAG_SYSTEM_PROMPT` — instructs LLM to answer ONLY from provided context, and to respond with exactly `"I could not find this information in the uploaded document."` when context is insufficient; must contain the grounding constraint verbatim
    - `RAG_USER_PROMPT_TEMPLATE` — slots: `{context}`, `{history}`, `{question}`
    - `SUMMARY_OVERVIEW_PROMPT`, `SUMMARY_CHAPTER_PROMPT`, `SUMMARY_KEY_POINTS_PROMPT`
    - `MCQ_PROMPT_TEMPLATE` — slots: `{context}`, `{count}`; instructs 4-option A–D format with correct answer identified
    - `SHORT_ANSWER_PROMPT_TEMPLATE`, `EXAM_QUESTIONS_PROMPT_TEMPLATE` — exam template includes difficulty (Easy/Medium/Hard) and question-type labels
    - `REVISION_NOTES_PROMPT_TEMPLATE` — instructs 5–20 bullet-point output
    - `FLASHCARD_PROMPT_TEMPLATE` — instructs question/answer pairs, answer ≤ 3 sentences
    - Add module-level docstring; no external dependencies
    - _Requirements: 4.2, 6.1, 6.3, 7.2, 8.1, 8.2, 8.3, 8.4, 8.5_

- [x] 4. Implement `src/pdf_processor.py` — PDF extraction and chunking
  - [x] 4.1 Implement `PDFProcessor.__init__` and `_validate_chunking_params`
    - Store `chunk_size` (default 1000) and `chunk_overlap` (default 200)
    - `_validate_chunking_params` raises `ValueError` identifying the invalid parameter if: `chunk_size` not in [100, 2000], `chunk_overlap` not in [0, 500], or `chunk_overlap >= chunk_size`
    - Validation runs at construction time, before any I/O
    - _Requirements: 2.4, 2.8_

  - [x] 4.2 Implement `_clean_text`, `extract_text_from_pdf`, and `process_pdfs`
    - `_clean_text(text)` strips leading/trailing whitespace and collapses `\n{2,}` to `\n\n`
    - `extract_text_from_pdf(file_path)` iterates pages via `pypdf.PdfReader`; logs WARNING and skips pages with empty text; raises `RuntimeError` (with filename) for corrupted files; raises `RuntimeError` when all pages yield no text
    - `process_pdfs(file_paths)` calls `extract_text_from_pdf` for each path, splits with `RecursiveCharacterTextSplitter`, and attaches `metadata = {"source": filename, "page": page_num}` to every `Document`
    - All public methods have type hints and Google-style docstrings
    - _Requirements: 2.1, 2.2, 2.3, 2.5, 2.6, 2.7_

  - [x] 4.3 Write property test for chunking parameter validation (Property 2)
    - **Property 2: Chunking parameter bounds enforcement**
    - **Validates: Requirements 2.4, 2.8**
    - Use `hypothesis.strategies.integers()` for `chunk_size` and `chunk_overlap` covering valid and invalid ranges; assert `ValueError` is raised for any out-of-range or overlap ≥ chunk_size combination, and no exception is raised for all valid combinations

  - [x] 4.4 Write property test for chunk metadata round-trip (Property 3)
    - **Property 3: Chunk metadata round-trip**
    - **Validates: Requirements 2.5, 4.4**
    - Synthesise in-memory PDF bytes with `hypothesis.strategies.text()` content; assert every `Document` returned by `process_pdfs` has `metadata["source"]` equal to the input filename and `metadata["page"]` as a non-negative integer

- [ ] 5. Implement `src/vector_store.py` — FAISS index management
  - [x] 5.1 Implement `VectorStoreManager.__init__`, `has_index`, and `clear`
    - Constructor accepts a `GoogleGenerativeAIEmbeddings` instance; initialises `_index: FAISS | None = None`
    - `has_index()` returns `True` iff `_index is not None`
    - `clear()` sets `_index = None` and logs INFO
    - _Requirements: 3.4, 10.2_

  - [x] 5.2 Implement `_embed_with_retry` with exponential back-off
    - Wraps embedding API call; on `google.api_core.exceptions.GoogleAPIError` retries after 1 s, 2 s, and 4 s delays (3 retries = 4 total attempts); logs WARNING on each retry
    - After all retries exhausted, raises the final exception without writing any partial result
    - _Requirements: 3.5, 3.6_

  - [x] 5.3 Implement `create_or_merge_index` and `similarity_search_with_score`
    - `create_or_merge_index(documents)` calls `FAISS.from_documents` when no index exists; otherwise creates a temporary new index and calls `self._index.merge_from(temp_index)` to merge without discarding existing chunks; returns `True` on success, `False` (with logged reason) on failure
    - `similarity_search_with_score(query, k=5)` delegates to `self._index.similarity_search_with_score(query, k=k)` and returns the list of `(Document, float)` tuples
    - _Requirements: 3.2, 3.3, 3.7_

  - [ ] 5.4 Write property test for retry-then-fail-safe (Property 13)
    - **Property 13: Embedding retry then fail-safe**
    - **Validates: Requirements 3.5, 3.6**
    - Use `hypothesis.strategies.integers(min_value=1, max_value=10)` for chunk counts; mock the embedding API to always raise `GoogleAPIError`; assert exactly 4 total call attempts were made and an exception is raised, and `has_index()` remains `False`

- [~] 6. Checkpoint — core data pipeline
  - Ensure all tests pass for tasks 2–5; run `pytest tests/` and `flake8 src/ --max-line-length=120` with zero errors
  - Ask the user if there are questions before proceeding to the RAG layer

- [ ] 7. Implement `src/rag_engine.py` — retrieval and generation
  - [~] 7.1 Implement `RAGResponse`, `Citation` dataclasses and `RAGEngine.__init__`
    - Define `Citation(source: str, page: int | None)` and `RAGResponse(answer: str, citations: list[Citation], success: bool)` as `@dataclass` classes
    - `RAGEngine.__init__` stores `vector_store`, `llm`, `retrieval_k` (default 5, range 1–20), `relevance_threshold` (default 0.7, range 0.0–1.0), `history_window` (default 5, range 1–10)
    - _Requirements: 4.1, 4.7_

  - [~] 7.2 Implement `_extract_citations` and `_build_prompt`
    - `_extract_citations(docs)` maps each `Document` to a `Citation`; uses `metadata.get("page")` and falls back to `None` when absent
    - `_build_prompt(question, context_docs, history_window)` formats context chunks as numbered passages, formats the last `history_window` chat turns as `[ROLE]: content`, and inserts them into `RAG_USER_PROMPT_TEMPLATE` from `prompt_templates.py`
    - _Requirements: 4.2, 4.4, 4.7_

  - [~] 7.3 Implement `RAGEngine.query` with all short-circuit paths and LLM timeout
    - Return `RAGResponse(answer="Please upload a PDF document before asking questions.", success=False, citations=[])` when `vector_store.has_index()` is `False`
    - Call `similarity_search_with_score`; filter chunks by `relevance_threshold`; return `RAGResponse(answer="I could not find this information in the uploaded document.", success=False, citations=[])` when no chunk passes the threshold
    - Wrap the LLM call in a 30-second `asyncio.wait_for` timeout; return an error `RAGResponse` on timeout or LLM failure without modifying chat history
    - On success, return `RAGResponse(answer=response_text, citations=citations, success=True)`
    - _Requirements: 4.3, 4.4, 4.5, 4.6, 4.8_

  - [~] 7.4 Write property test for no-knowledge-base short-circuit (Property 5)
    - **Property 5: No-knowledge-base short-circuit**
    - **Validates: Requirements 4.6**
    - Use `hypothesis.strategies.text(min_size=1)` for question strings; create `RAGEngine` with a `VectorStoreManager` where `has_index()` is `False`; assert `query` returns `RAGResponse` with exact answer string and `success=False`

  - [~] 7.5 Write property test for low-relevance short-circuit (Property 6)
    - **Property 6: Low-relevance short-circuit**
    - **Validates: Requirements 4.5, 6.2**
    - Use `hypothesis.strategies.floats(min_value=0.0, max_value=0.699)` for mock similarity scores; assert `query` returns exact `"I could not find this information in the uploaded document."` answer and `success=False`, and no LLM call is made

  - [~] 7.6 Write property test for RAG grounding constraint (Property 4)
    - **Property 4: RAG grounding constraint**
    - **Validates: Requirements 4.2, 6.1, 6.3**
    - Use `hypothesis.strategies.text()` for questions and context; assert the prompt string built by `_build_prompt` contains the exact grounding instruction from `RAG_SYSTEM_PROMPT`

- [ ] 8. Implement `src/chatbot.py` — conversation coordinator
  - [~] 8.1 Define `ChatMessage` dataclass and implement `Chatbot.__init__`, `get_history`, `clear_history`
    - `ChatMessage(role: str, content: str, citations: list[Citation], timestamp: datetime)` with `field(default_factory=...)` for citations and timestamp
    - `get_history()` returns a shallow copy of the internal list
    - `clear_history()` clears the list and logs INFO
    - _Requirements: 5.2, 5.6_

  - [~] 8.2 Implement `Chatbot.ask` and `export_history_txt`
    - `ask(question)` appends user `ChatMessage`, calls `rag_engine.query(question, history[-N:])`, appends assistant `ChatMessage` only when `success=True`; on failure appends an assistant error message without re-appending the user message
    - `export_history_txt()` serialises history to `"[ROLE] HH:MM:SS\n{content}\n---\n"` blocks; returns empty string when history is empty
    - _Requirements: 5.3, 5.4, 5.5, 10.3_

  - [~] 8.3 Write property test for chat history append invariant (Property 7)
    - **Property 7: Chat history append invariant**
    - **Validates: Requirements 5.3, 5.4**
    - Use `hypothesis.strategies.lists(hypothesis.strategies.text())` for prior history messages; mock `RAGEngine.query` to return `success=True`; assert history length increases by exactly 2 and the last two roles are `"user"` then `"assistant"`

  - [~] 8.4 Write property test for failed query preserves history (Property 8)
    - **Property 8: Failed query preserves history**
    - **Validates: Requirements 5.5**
    - Mock `RAGEngine.query` to return `success=False`; assert the count of messages with `role="user"` in history is the same before and after calling `ask`

- [ ] 9. Implement `src/summary_generator.py` — document summarisation
  - [~] 9.1 Define `SummaryResult` dataclass and implement `SummaryGenerator.__init__`
    - `SummaryResult(overview: str, chapter_summary: str | None, key_points: list[str], has_chapter_summary: bool)`
    - Constructor stores `vector_store` and `llm` references
    - _Requirements: 7.2_

  - [~] 9.2 Implement `SummaryGenerator.generate` and `to_txt`
    - `generate()` retrieves up to 30 diverse chunks from the vector store; raises (or returns sentinel) when no index exists; issues three separate LLM calls using `SUMMARY_OVERVIEW_PROMPT`, `SUMMARY_CHAPTER_PROMPT` (skipped and `has_chapter_summary=False` when no headings detected), and `SUMMARY_KEY_POINTS_PROMPT`; raises exception on LLM failure without returning partial artefacts
    - `to_txt(result)` concatenates all artefacts under headings `"Document Summary"`, `"Chapter Summary"` (omitted when `has_chapter_summary=False`), and `"Key Points"` into a single plain-text string
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_

- [ ] 10. Implement `src/mcq_generator.py` — study material generation
  - [~] 10.1 Implement `MCQGenerator.__init__` and `_get_context_chunks`
    - Constructor stores `vector_store` and `llm`
    - `_get_context_chunks(query, k=20)` retrieves chunks from the vector store for broad context coverage; raises when no index exists
    - _Requirements: 8.6_

  - [~] 10.2 Implement all five generation methods with count clamping
    - `generate_mcqs(count=10)`: clamp `count` to [1, 50]; retrieve chunks; call LLM with `MCQ_PROMPT_TEMPLATE`; return formatted string with A–D options and correct answer marked
    - `generate_short_answer_questions(count=10)`: clamp; use `SHORT_ANSWER_PROMPT_TEMPLATE`; return formatted string
    - `generate_exam_questions(count=10)`: clamp; use `EXAM_QUESTIONS_PROMPT_TEMPLATE`; label each with difficulty (Easy/Medium/Hard) and type (Conceptual/Application/Analysis)
    - `generate_revision_notes()`: use `REVISION_NOTES_PROMPT_TEMPLATE`; return 5–20 bullet-point string
    - `generate_flashcards(count=10)`: clamp; use `FLASHCARD_PROMPT_TEMPLATE`; return front/back pairs, answer ≤ 3 sentences
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.7_

  - [~] 10.3 Write property test for MCQ count clamping (Property 9)
    - **Property 9: MCQ count clamping**
    - **Validates: Requirements 8.7**
    - Use `hypothesis.strategies.integers()` across the full integer range; mock the LLM to return a response that includes `count` copies of a question marker; assert the clamped value equals `max(1, min(count, 50))` for all inputs

- [~] 11. Checkpoint — business logic layer
  - Ensure all tests pass for tasks 7–10; run `pytest tests/` and `flake8 src/ --max-line-length=120`
  - Ask the user if there are questions before building the UI

- [ ] 12. Implement `app.py` — Streamlit UI and session wiring
  - [~] 12.1 Bootstrap, environment loading, and session state initialisation
    - Call `load_dotenv()`; check `GOOGLE_API_KEY`; halt with error message `"Set GOOGLE_API_KEY in your .env file."` if absent or empty
    - Configure Streamlit page (`st.set_page_config`) with title, wide layout, and initial sidebar state
    - Initialise all session state keys on first load: `knowledge_base`, `chat_history`, `generated_summary`, `generated_study_materials`, `dark_theme`, `uploaded_filenames`, `app_version`
    - Call `setup_logging(app_version)` to emit the startup INFO log
    - _Requirements: 9.1, 10.1, 11.1, 11.3, 12.5_

  - [~] 12.2 Inject custom CSS for dark theme and chat bubble styling
    - Inject CSS via `st.markdown(..., unsafe_allow_html=True)` that: styles user messages left-aligned with one background colour, assistant messages right-aligned with a distinct background colour, and applies a dark palette (background, text, sidebar) when `dark_theme=True`
    - Ensure no horizontal scrollbar appears for viewport widths 768 px–1920 px
    - _Requirements: 5.1, 9.5, 9.6_

  - [~] 12.3 Render the sidebar: file upload, section selector, and session controls
    - File upload widget (`st.file_uploader`, `accept_multiple_files=True`, `type=["pdf"]`) inside the sidebar
    - For each uploaded file: call `validate_pdf_extension`, `validate_file_size`, `validate_upload_path`; display per-file error for invalid files without stopping processing of other files; accumulate valid files
    - After validation, save valid files to `data/uploads/`, call `PDFProcessor.process_pdfs`, call `VectorStoreManager.create_or_merge_index`; display accepted file names in sidebar; show success message with exact count of documents added
    - Show loading spinner (`st.spinner`) during PDF processing and embedding (> 500 ms operations)
    - Section selector with three options: Chat, Summary, Study Tools
    - "New Session" button: clear `knowledge_base`, `chat_history`, `generated_summary`, `generated_study_materials`, `uploaded_filenames`; reset to initial state
    - Dark theme toggle (`st.toggle` or `st.checkbox`)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 9.1, 9.2, 9.3, 9.4, 10.2_

  - [~] 12.4 Render the Chat view
    - Display all `chat_history` messages in chronological order with "You" / "Assistant" labels and role-distinct bubble styling
    - Text input field (max 2000 characters); clear field after submission
    - On submit: show loading spinner; call `Chatbot.ask(question)`; re-render conversation
    - Display `RAGResponse.citations` (file name + page) beneath each assistant message
    - "Clear Chat" button calls `Chatbot.clear_history()` and clears session state
    - Chat history download button: call `export_history_txt()`; if empty, display "no chat history to download" message; otherwise deliver as `chat_history_<timestamp>.txt`
    - On RAG error, display error notification and preserve existing history
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 6.4, 6.5, 10.3, 10.4, 10.5_

  - [~] 12.5 Render the Summary view
    - "Generate Summary" button triggers `SummaryGenerator.generate()` with loading spinner
    - Display `SummaryResult.overview` under "Document Summary" heading, `chapter_summary` under "Chapter Summary" (show notice when `has_chapter_summary=False`), `key_points` under "Key Points"
    - Download button delivers `to_txt(result)` as `summary_<timestamp>.txt`
    - When no knowledge base exists, display `"Please upload a PDF document to generate a summary."`
    - On LLM failure, display error; show no partial artefacts
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_

  - [~] 12.6 Render the Study Tools view
    - Tabs or radio selector for: MCQs, Short-Answer Questions, Exam Questions, Revision Notes, Flashcards
    - Count input (number widget, min=1, max=50, default=10) for MCQs and flashcards
    - "Generate" button for each tool with loading spinner; call corresponding `MCQGenerator` method
    - Display generated content; download button delivers content as `study_<tool_name>_<timestamp>.txt`
    - If download clicked before generation, display `"No content available to download."`
    - When no knowledge base exists, display `"Please upload a PDF document to generate study materials."`
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9_

- [ ] 13. Integration tests and README completion
  - [~] 13.1 Write integration test: PDF → chunk → embed → retrieve → answer
    - Use a small real PDF fixture file; mock the Gemini API responses
    - Assert the full pipeline returns a `RAGResponse` with `success=True` and at least one citation matching the fixture PDF filename
    - _Requirements: 2.1, 2.5, 3.1, 3.2, 4.1, 4.3, 4.4_

  - [~] 13.2 Write integration test: FAISS merge across two upload batches
    - Process two separate PDF batches; verify `VectorStoreManager.has_index()` is `True` after both and that `similarity_search_with_score` returns chunks from both batches
    - _Requirements: 3.3, 3.4_

  - [~] 13.3 Write property test for new session clears all state (Property 14)
    - **Property 14: New session clears all state**
    - **Validates: Requirements 10.2**
    - Use `hypothesis.strategies.fixed_dictionaries(...)` to generate arbitrary prior session state shapes (non-None `knowledge_base` mock, non-empty `chat_history`, non-None artefacts, non-empty filenames); simulate the "New Session" clear logic; assert all five keys equal their empty initial values

  - [~] 13.4 Complete README.md
    - Add sections: Features, Architecture, Setup (pip install, .env configuration), Usage (streamlit run app.py), Running Tests (pytest, flake8), and Project Structure
    - _Requirements: 12.6_

- [~] 14. Final checkpoint — full suite
  - Run `pytest tests/ -v` and confirm all tests pass
  - Run `flake8 src/ app.py --max-line-length=120` and confirm zero errors
  - Ask the user if there are questions or adjustments before delivery

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Checkpoints (tasks 6, 11, 14) ensure incremental validation at key milestones
- Property-based tests use Hypothesis with a minimum of 100 iterations per property (`@settings(max_examples=100)`)
- Unit tests and property tests are complementary — property tests cover universal invariants, unit tests cover specific examples and edge cases
- All 14 correctness properties from the design document are covered by property sub-tasks

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1", "2.2", "3.1"] },
    { "id": 2, "tasks": ["2.3", "2.4", "2.5", "4.1"] },
    { "id": 3, "tasks": ["4.2"] },
    { "id": 4, "tasks": ["4.3", "4.4", "5.1"] },
    { "id": 5, "tasks": ["5.2", "5.3"] },
    { "id": 6, "tasks": ["5.4", "7.1"] },
    { "id": 7, "tasks": ["7.2"] },
    { "id": 8, "tasks": ["7.3", "9.1", "10.1"] },
    { "id": 9, "tasks": ["7.4", "7.5", "7.6", "8.1", "9.2", "10.2"] },
    { "id": 10, "tasks": ["8.2", "10.3"] },
    { "id": 11, "tasks": ["8.3", "8.4", "12.1"] },
    { "id": 12, "tasks": ["12.2", "12.3"] },
    { "id": 13, "tasks": ["12.4", "12.5", "12.6"] },
    { "id": 14, "tasks": ["13.1", "13.2", "13.3", "13.4"] }
  ]
}
```
