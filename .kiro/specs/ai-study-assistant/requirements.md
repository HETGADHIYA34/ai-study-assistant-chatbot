# Requirements Document

## Introduction

The AI Study Assistant Chatbot is a web application that enables students to upload one or more PDF documents and interact with their content through a conversational interface. The system uses Retrieval-Augmented Generation (RAG) to answer questions exclusively from the uploaded documents, preventing hallucination by grounding all responses in the provided source material. Additional study tools — including summaries, MCQs, flashcards, and revision notes — are generated from the same document corpus. The application is built with Streamlit (frontend), Python 3.11+ (backend), LangChain (orchestration), Google Gemini 2.5 Flash (LLM), FAISS (vector store), and GoogleGenerativeAIEmbeddings (embeddings).

---

## Glossary

- **System**: The AI Study Assistant Chatbot application as a whole.
- **PDF_Processor**: The component responsible for ingesting PDF files, extracting text, cleaning it, and splitting it into chunks.
- **Vector_Store**: The FAISS-backed component that stores and retrieves document embeddings.
- **Embedding_Service**: The component that generates vector embeddings using GoogleGenerativeAIEmbeddings.
- **RAG_Engine**: The component that performs similarity search on the Vector_Store and constructs prompts for the LLM.
- **LLM**: The Google Gemini 2.5 Flash language model used to generate responses.
- **Chatbot**: The conversational interface component that manages session chat history and coordinates RAG_Engine calls.
- **Summary_Generator**: The component that produces document summaries, chapter summaries, and key points.
- **MCQ_Generator**: The component that produces multiple-choice questions, short-answer questions, exam questions, revision notes, and flashcards.
- **Session**: A single user browser session in which uploaded documents and chat history are retained in memory.
- **Knowledge_Base**: The combined set of all FAISS-indexed chunks derived from PDFs uploaded in the current Session.
- **Chunk**: A text segment produced by splitting extracted PDF text, used as the unit of retrieval.
- **Source_Citation**: A reference to the originating PDF file name and page number from which a retrieved Chunk was drawn.
- **Chat_History**: The ordered sequence of user and assistant messages accumulated during a Session.

---

## Requirements

### Requirement 1: PDF Upload

**User Story:** As a student, I want to upload one or more PDF files, so that the system can use their content to answer my questions.

#### Acceptance Criteria

1. THE System SHALL accept PDF file uploads through the Streamlit sidebar interface.
2. WHEN a user uploads one or more files, THE System SHALL validate that every uploaded file has a `.pdf` extension and a non-zero file size before processing.
3. IF a user uploads a file that is not a valid PDF (wrong extension or zero-byte file), THEN THE System SHALL display a descriptive error message identifying the invalid file by name and reject that file without halting processing of other valid files in the same upload batch.
4. WHEN all uploaded files pass validation, THE System SHALL display the name of each accepted file in the sidebar.
5. WHEN PDF processing completes successfully for a batch of uploads, THE System SHALL display a success message that states the exact number of documents added to the Knowledge_Base (e.g., "3 document(s) successfully added to the Knowledge Base").
6. THE System SHALL support uploading at least 10 PDF files simultaneously within a single Session without error.

---

### Requirement 2: PDF Text Extraction and Chunking

**User Story:** As a student, I want the system to extract and index all text from my PDFs, so that the content is searchable and retrievable.

#### Acceptance Criteria

1. WHEN a validated PDF is received, THE PDF_Processor SHALL extract text from every page of the document using PyPDF.
2. WHEN a PDF page contains no extractable text, THE PDF_Processor SHALL skip that page without raising an exception and continue processing remaining pages.
3. THE PDF_Processor SHALL strip leading and trailing whitespace and collapse two or more consecutive blank lines to a single blank line in all extracted text.
4. WHEN extracted text is available, THE PDF_Processor SHALL split it into Chunks using a recursive character text splitter with a configurable chunk size (valid range: 100–2000 characters) and a configurable overlap (valid range: 0–500 characters, must be strictly less than the chunk size).
5. THE PDF_Processor SHALL associate each Chunk with metadata containing the source PDF file name and the originating page number.
6. IF a PDF file is corrupted or unreadable by PyPDF, THEN THE PDF_Processor SHALL raise an exception whose message identifies the file name and states that the file could not be read, and THE System SHALL surface this message to the user as an error notification.
7. IF all pages of a PDF yield no extractable text, THEN THE PDF_Processor SHALL raise an exception stating that the document contained no readable text, and THE System SHALL display this message to the user without adding the document to the Knowledge_Base.
8. IF the configured chunk size or overlap value falls outside the valid ranges defined in criterion 4, THEN THE PDF_Processor SHALL raise a ValueError identifying the invalid parameter and its value before processing begins.

---

### Requirement 3: Embedding Generation and Vector Storage

**User Story:** As a student, I want the system to index document content efficiently, so that relevant passages can be retrieved quickly when I ask questions.

#### Acceptance Criteria

1. WHEN Chunks are available after PDF processing, THE Embedding_Service SHALL generate vector embeddings for all Chunks using the GoogleGenerativeAIEmbeddings model.
2. THE Vector_Store SHALL store all generated embeddings and their associated Chunk metadata (source file name and page number) in a FAISS index.
3. WHEN a new batch of PDFs is processed within the same Session, THE Vector_Store SHALL merge the new embeddings into the existing FAISS index without discarding previously indexed Chunks.
4. WHEN no FAISS index exists for the current Session, THE Vector_Store SHALL create a new FAISS index before storing the first batch of embeddings.
5. IF embedding generation fails for any Chunk due to an API error, THEN THE Embedding_Service SHALL retry the failed request with delays of 1 second, 2 seconds, and 4 seconds (exponential back-off) before raising an exception.
6. IF all retries are exhausted for one or more Chunks, THEN THE Embedding_Service SHALL raise an exception identifying the Chunk(s) that failed, and THE Vector_Store SHALL not persist any partial index for that batch.
7. WHEN the FAISS index is successfully saved, THE Vector_Store SHALL return a success indicator to the caller; IF the save operation fails, THE Vector_Store SHALL return a failure indicator and the reason to the caller.

---

### Requirement 4: Retrieval-Augmented Generation (RAG) Pipeline

**User Story:** As a student, I want the chatbot to answer my questions using only my uploaded documents, so that I receive accurate, grounded responses.

#### Acceptance Criteria

1. WHEN a user submits a question, THE RAG_Engine SHALL perform a similarity search against the Vector_Store to retrieve the top-k most relevant Chunks, where k is configurable with a default value of 5 and a valid range of 1–20.
2. WHEN retrieved Chunks are available, THE RAG_Engine SHALL construct a prompt that includes the retrieved Chunks as context and instructs the LLM to answer only from the provided context, without referencing knowledge outside the supplied Chunks.
3. WHEN the constructed prompt is ready, THE RAG_Engine SHALL send the prompt to the LLM and return the generated response to the Chatbot.
4. WHEN the LLM generates a response, THE RAG_Engine SHALL extract the Source_Citation (file name and page number) for each retrieved Chunk and include it alongside the answer; IF a Chunk lacks page number metadata, THE RAG_Engine SHALL cite only the file name for that Chunk.
5. IF the similarity search returns no Chunks with a relevance score above the configured threshold (default 0.7, valid range 0.0–1.0), THEN THE RAG_Engine SHALL return the exact message: "I could not find this information in the uploaded document." without calling the LLM.
6. IF no Knowledge_Base exists in the current Session, THEN THE RAG_Engine SHALL return the exact message: "Please upload a PDF document before asking questions." without calling the LLM.
7. WHEN a prompt is constructed, THE RAG_Engine SHALL incorporate the last N turns of Chat_History into the prompt to support multi-turn conversation, where N is configurable with a default value of 5 and a valid range of 1–10.
8. IF the LLM call fails or does not respond within 30 seconds, THEN THE RAG_Engine SHALL return an error message to the Chatbot indicating that the response could not be generated, without modifying Chat_History.

---

### Requirement 5: Chat Interface

**User Story:** As a student, I want a ChatGPT-style chat interface, so that I can have a natural conversation with the assistant about my documents.

#### Acceptance Criteria

1. THE System SHALL render user messages left-aligned and labeled "You" and assistant messages right-aligned and labeled "Assistant" within the main content area, using visually distinct background colors for each role.
2. THE System SHALL display the complete Chat_History in chronological order on every page render within the current Session.
3. WHEN a user submits a new message, THE System SHALL append the user message to Chat_History and invoke the RAG_Engine with that message.
4. WHEN the RAG_Engine returns a response, THE System SHALL append the assistant response to Chat_History and re-render the conversation.
5. IF the RAG_Engine returns an error, THEN THE System SHALL display an error message indicating the query could not be processed and preserve the existing Chat_History without modification.
6. WHEN a user activates the "Clear Chat" button, THE System SHALL remove all messages from Chat_History and reset the conversation state for the current Session.
7. WHILE the RAG_Engine is processing a query, THE System SHALL display a loading indicator to the user.
8. WHEN a user submits a new message, THE System SHALL clear the text input field after submission; the text input field SHALL accept a maximum of 2000 characters.

---

### Requirement 6: AI Response Constraints

**User Story:** As a student, I want the assistant to answer only from my uploaded documents, so that I can trust the information it provides.

#### Acceptance Criteria

1. THE LLM SHALL be instructed via system prompt to answer questions exclusively using the context provided by the RAG_Engine, with no reference to external knowledge.
2. WHEN the retrieved context does not contain sufficient information to answer a question, THE System SHALL respond with exactly: "I could not find this information in the uploaded document."
3. THE System SHALL include an explicit instruction in every LLM prompt prohibiting the model from generating information not present in the retrieved Chunks.
4. WHEN the LLM returns a response, THE System SHALL display Source_Citations (file name and page number) alongside the answer so the student can verify the source.
5. WHEN the LLM generates a response that does not include any reference to the provided Chunks, THE System SHALL still display any available Source_Citations from the retrieved Chunks.

---

### Requirement 7: Document Summary Feature

**User Story:** As a student, I want the system to generate summaries of my uploaded documents, so that I can quickly understand the content without reading everything.

#### Acceptance Criteria

1. WHEN a user requests a document summary, THE Summary_Generator SHALL retrieve representative Chunks from the Knowledge_Base and send them to the LLM with a summarisation prompt.
2. THE Summary_Generator SHALL produce three summary artefacts: (a) an overall document summary, (b) a chapter-level (section-level) summary, and (c) a list of key points containing between 5 and 10 items.
3. WHEN the LLM returns summary content, THE Summary_Generator SHALL present each of the three artefacts under a distinct heading (e.g., "Document Summary", "Chapter Summary", "Key Points") within the Streamlit UI.
4. IF no Knowledge_Base exists or the Knowledge_Base contains no indexed Chunks when a summary is requested, THEN THE Summary_Generator SHALL display the message: "Please upload a PDF document to generate a summary." without calling the LLM.
5. WHEN the summary has been generated, THE System SHALL provide a download button that delivers all three artefacts concatenated in a single plain-text `.txt` file via the Streamlit download widget.
6. IF the LLM call fails during summary generation, THEN THE Summary_Generator SHALL display an error message to the user and SHALL NOT display any partial artefacts.
7. IF no section headings are detectable in the Knowledge_Base content, THEN THE Summary_Generator SHALL omit the chapter-level summary artefact and display a notice to the user that section-level summary is unavailable for this document.

---

### Requirement 8: Study Tools — Question Generation

**User Story:** As a student, I want the system to generate practice questions and study materials from my documents, so that I can test my understanding and prepare for exams.

#### Acceptance Criteria

1. WHEN a user requests MCQs, THE MCQ_Generator SHALL retrieve relevant Chunks from the Knowledge_Base, send them to the LLM with an MCQ generation prompt, and return a set of multiple-choice questions each containing exactly four answer options labeled A–D with the correct answer explicitly identified.
2. WHEN a user requests short-answer questions, THE MCQ_Generator SHALL generate questions that require a written response of one to three sentences.
3. WHEN a user requests exam questions, THE MCQ_Generator SHALL generate questions each labeled with a difficulty indicator (Easy / Medium / Hard) and a question type (e.g., "Conceptual", "Application", "Analysis").
4. WHEN a user requests revision notes, THE MCQ_Generator SHALL generate structured notes containing between 5 and 20 bullet points that condense the key concepts from the Knowledge_Base.
5. WHEN a user requests flashcards, THE MCQ_Generator SHALL generate question-answer pairs where each pair has a distinct front (question) and back (answer of no more than 3 sentences).
6. IF no Knowledge_Base exists when any study tool is requested, THEN THE MCQ_Generator SHALL display the message: "Please upload a PDF document to generate study materials." without calling the LLM.
7. THE System SHALL allow the user to specify the number of MCQs or flashcards to generate, with a default of 10, a minimum of 1, and a maximum of 50.
8. WHEN study materials have been generated, THE System SHALL provide a download button that delivers the generated content as a plain-text `.txt` file via the Streamlit download widget.
9. IF a user activates the download button before any study materials have been generated in the current Session, THEN THE System SHALL display a message indicating there is no content available to download.

---

### Requirement 9: User Experience and UI

**User Story:** As a student, I want a polished, responsive interface with clear feedback, so that I can use the application without confusion.

#### Acceptance Criteria

1. THE System SHALL organise navigation into a sidebar containing: (a) file upload controls, (b) a section selector offering Chat, Summary, and Study Tools views, and (c) session management controls including a "New Session" button and a dark theme toggle.
2. THE System SHALL display a loading spinner or progress indicator for every operation that takes longer than 500 milliseconds, including PDF processing, embedding generation, LLM inference, and study tool generation.
3. WHEN an operation completes successfully, THE System SHALL display a non-blocking success notification that remains visible for between 3 and 5 seconds before automatically dismissing.
4. IF an unhandled exception occurs, THEN THE System SHALL catch the exception, log it at ERROR severity, and display a user-readable error message that does not include a raw stack trace or internal file paths.
5. WHEN a user activates the dark theme toggle in the sidebar, THE System SHALL switch the application colour scheme to a dark palette and persist this preference for the duration of the Session.
6. THE System SHALL render all content areas without horizontal scrolling on any viewport width between 768 px and 1920 px, verified by the absence of a horizontal scrollbar in the main content area.

---

### Requirement 10: Session Management and Data Download

**User Story:** As a student, I want to manage my session and export my work, so that I can continue studying later or share my notes.

#### Acceptance Criteria

1. THE System SHALL retain the Knowledge_Base, Chat_History, and all generated artefacts (summaries, study materials) within the same browser Session until the session ends or is explicitly cleared.
2. WHEN a user activates the "New Session" control, THE System SHALL clear the Knowledge_Base (removing all indexed Chunks), clear Chat_History, remove all generated artefacts, and render the application in its initial empty state with no files listed and no messages displayed.
3. THE System SHALL provide a download button that delivers the complete Chat_History as a plain-text `.txt` file named `chat_history_<timestamp>.txt` (where `<timestamp>` is the UTC date-time at the moment of download in `YYYYMMDD_HHMMSS` format) via the Streamlit download widget.
4. WHEN a download is triggered, THE System SHALL generate the file content in-memory and deliver it directly to the browser via the Streamlit download widget.
5. IF a user activates the Chat_History download button when Chat_History contains no messages, THEN THE System SHALL display a message indicating there is no chat history to download and SHALL NOT trigger a file download.

---

### Requirement 11: Configuration and Security

**User Story:** As a developer deploying this system, I want all credentials and configuration managed securely, so that the application is safe to run in production.

#### Acceptance Criteria

1. WHEN the application starts, THE System SHALL load the Google API key exclusively from the `GOOGLE_API_KEY` environment variable defined in a `.env` file using python-dotenv.
2. THE System SHALL never embed API keys, secrets, or credentials directly in source code.
3. IF the `GOOGLE_API_KEY` environment variable is absent or empty at startup, THEN THE System SHALL display an error message instructing the user to set the variable in the `.env` file and halt further initialisation without calling any external API.
4. WHEN an uploaded file path is received, THE System SHALL resolve the absolute path and verify it resides within the `data/uploads/` directory; IF the resolved path falls outside that directory, THEN THE System SHALL display an error message indicating a path violation and discard the file without writing it to disk.
5. WHEN a PDF file is uploaded, IF the file size exceeds 50 MB, THEN THE System SHALL display an error message that states the 50 MB size limit, the rejected file's name, and its actual size, and SHALL NOT save any portion of the file to disk.

---

### Requirement 12: Code Quality and Observability

**User Story:** As a developer maintaining this system, I want the codebase to follow professional standards with logging and type safety, so that it is maintainable and debuggable in production.

#### Acceptance Criteria

1. THE System SHALL use Python type hints on all public function and method signatures throughout the codebase.
2. THE System SHALL provide Google-style docstrings on all public classes and functions, including a description, Args, and Returns sections where applicable.
3. THE System SHALL comply with PEP 8 style guidelines with a maximum line length of 120 characters, producing zero linter errors when checked with `flake8 --max-line-length=120`.
4. THE System SHALL use Python's `logging` module for all operational output, with the following severity mappings: DEBUG for detailed internal state; INFO for normal lifecycle events (startup, file processed, index saved); WARNING for recoverable issues (empty page skipped, retry attempted); ERROR for failures that require user attention (file unreadable, API call failed after retries).
5. WHEN the application starts, THE System SHALL log a message at INFO level containing the application version string (as defined in the application configuration) and the Python version in `major.minor.patch` format.
6. THE System SHALL organise code into the specified module structure: `app.py`, `src/pdf_processor.py`, `src/vector_store.py`, `src/rag_engine.py`, `src/prompt_templates.py`, `src/chatbot.py`, `src/summary_generator.py`, `src/mcq_generator.py`, and `src/utils.py`.
