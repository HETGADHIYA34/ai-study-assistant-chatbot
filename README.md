# AI Study Assistant Chatbot

A Streamlit-based web application that lets students upload PDF documents and interact with their content through a conversational RAG (Retrieval-Augmented Generation) interface powered by Google Gemini 2.5 Flash and FAISS.

All responses are grounded exclusively in the uploaded documents. Additional study tools — summaries, multiple-choice questions, flashcards, revision notes, and exam questions — are generated from the same indexed corpus.

---

## Features

- **Conversational Q&A** — Ask questions about your uploaded PDFs; answers are sourced exclusively from your documents with citations.
- **Document Summary** — Generate an overview, chapter-level summary, and key-point list for uploaded PDFs.
- **MCQs** — Auto-generate multiple-choice questions with A–D options and correct answer marked.
- **Short-Answer Questions** — Generate open-ended questions for written practice.
- **Exam Questions** — Questions labelled by difficulty (Easy / Medium / Hard) and type (Conceptual / Application / Analysis).
- **Revision Notes** — 5–20 structured bullet-point notes condensing key concepts.
- **Flashcards** — Front/back pairs for spaced-repetition study.
- **Dark Theme** — Toggle between light and dark colour schemes.
- **Download** — Export chat history and all generated study materials as `.txt` files.

---

## Architecture

```
app.py                  Streamlit entry point & UI coordinator
src/
  pdf_processor.py      PDF text extraction and chunking (PyPDF + LangChain splitter)
  vector_store.py       FAISS index management and embedding (GoogleGenerativeAIEmbeddings)
  rag_engine.py         Retrieval-augmented generation pipeline
  chatbot.py            Conversation coordinator and session history
  summary_generator.py  Document summarisation
  mcq_generator.py      Study material generation (MCQ, SAQ, Exam, Notes, Flashcards)
  prompt_templates.py   All LLM prompt string constants
  utils.py              Logging, path validation, file size validation, download helpers
data/
  uploads/              Temporary storage for uploaded PDFs
  vector_store/         Persisted FAISS index files
assets/                 Static assets (images, icons)
```

---

## Setup

### Prerequisites

- Python 3.11 or newer
- A Google Generative AI API key ([get one here](https://aistudio.google.com/app/apikey))

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure the API key

Open `.env` and paste your key:

```
GOOGLE_API_KEY=your_api_key_here
```

The application will halt at startup if this variable is absent or empty.

---

## Usage

```bash
streamlit run app.py
```

Then open the URL printed in the terminal (default: http://localhost:8501).

1. Use the **sidebar** to upload one or more PDF files.
2. Wait for processing to complete (a success message will appear).
3. Select a view — **Chat**, **Summary**, or **Study Tools** — from the sidebar.
4. In **Chat**, type a question (max 2000 characters) and press Enter.
5. In **Summary**, click **Generate Summary** to produce an overview, chapter summary, and key points.
6. In **Study Tools**, choose a tool type, set the count where applicable, and click **Generate**.
7. Use the **download buttons** to export chat history or study materials as `.txt` files.
8. Click **New Session** in the sidebar to clear all data and start fresh.

---

## Running Tests

Run the full test suite:

```bash
pytest tests/ -v
```

Run the linter (zero errors expected):

```bash
flake8 src/ app.py --max-line-length=120
```

---

## Project Structure

```
Chatbot/
├── app.py
├── requirements.txt
├── .env                   # API key (never commit this file)
├── README.md
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── vector_store.py
│   ├── rag_engine.py
│   ├── chatbot.py
│   ├── summary_generator.py
│   ├── mcq_generator.py
│   ├── prompt_templates.py
│   └── utils.py
├── data/
│   ├── uploads/           # Uploaded PDFs (gitignored)
│   └── vector_store/      # FAISS index (gitignored)
├── assets/                # Static assets
└── tests/                 # Unit and property-based tests
```

---

## Security Notes

- The `.env` file contains your API key — **never commit it to version control**.
- Add `.env` and `data/` to your `.gitignore`.
- Uploaded files are validated for extension, size (≤ 50 MB), and path (must resolve inside `data/uploads/`) before any disk write.
