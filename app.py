"""Streamlit entry point and UI coordinator for the AI Study Assistant Chatbot.

Enables students to upload PDF files, converse with their contents (RAG),
or chat casually with a friendly tutor without document context.
"""

from __future__ import annotations

import os
import logging
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

# Ensure the project root is in the path
import sys
sys.path.insert(0, os.path.dirname(__file__))

from utils.helpers import (
    setup_logging,
    validate_pdf_extension,
    validate_file_size,
    validate_upload_path,
    generate_download_filename,
)
from utils.pdf_loader import PDFProcessor
from utils.vector_store import VectorStoreManager
from chatbot.rag import RAGEngine
from chatbot.llm import LLMTutor
from chatbot.memory import MemoryManager, ChatMessage, Citation
from chatbot.router import ChatbotRouter
from chatbot.summary_generator import SummaryGenerator
from chatbot.mcq_generator import MCQGenerator

# Load environment variables
load_dotenv()

# Setup application metadata
APP_VERSION = "1.0.0"
logger = setup_logging(APP_VERSION)

# ---------------------------------------------------------------------------
# API Key Verification
# ---------------------------------------------------------------------------

api_key = os.environ.get("GOOGLE_API_KEY", "").strip()

if not api_key:
    st.error("Set GOOGLE_API_KEY in your .env file.")
    st.stop()

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

if "app_version" not in st.session_state:
    st.session_state.app_version = APP_VERSION
if "dark_theme" not in st.session_state:
    st.session_state.dark_theme = True
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "generated_summary" not in st.session_state:
    st.session_state.generated_summary = None
if "generated_study_materials" not in st.session_state:
    st.session_state.generated_study_materials = None
if "uploaded_filenames" not in st.session_state:
    st.session_state.uploaded_filenames = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

# Backend managers stored in session state to maintain lifecycle
if "vector_store_manager" not in st.session_state:
    st.session_state.vector_store_manager = None
if "llm_tutor" not in st.session_state:
    st.session_state.llm_tutor = None
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "memory_manager" not in st.session_state:
    st.session_state.memory_manager = None
if "chatbot" not in st.session_state:
    st.session_state.chatbot = None

# Ensure data directories exist
os.makedirs("data/uploads", exist_ok=True)
os.makedirs("data/vector_store", exist_ok=True)

# Lazily initialise models only when API key exists
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI


@st.cache_resource
def get_models():
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    return embedding_model, llm


embedding_model, llm = get_models()

# ---------------------------------------------------------------------------
# UI Page Configuration & CSS Injection
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Study Assistant Chatbot",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS supporting dark theme toggle and glassmorphism styling
theme_css = ""
if st.session_state.dark_theme:
    theme_css = """
    <style>
    /* Dark Theme Styles */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .css-1d391kg, .stSidebar {
        background-color: #161b22 !important;
    }
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(22, 27, 34, 0.8);
        border: 1px solid rgba(240, 246, 252, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }
    /* Chat styling */
    .user-bubble {
        background-color: #238636;
        color: #ffffff;
        border-radius: 12px 12px 0px 12px;
        padding: 12px 16px;
        margin: 8px 0;
        max-width: 80%;
        float: left;
        text-align: left;
        border: 1px solid rgba(240, 246, 252, 0.1);
        font-family: inherit;
    }
    .assistant-bubble {
        background-color: #1f6feb;
        color: #ffffff;
        border-radius: 12px 12px 12px 0px;
        padding: 12px 16px;
        margin: 8px 0;
        max-width: 80%;
        float: right;
        text-align: right;
        border: 1px solid rgba(240, 246, 252, 0.1);
        font-family: inherit;
    }
    .chat-container {
        clear: both;
        width: 100%;
        display: block;
        overflow: hidden;
    }
    .citation-text {
        font-size: 0.8em;
        opacity: 0.85;
        margin-top: 6px;
        text-align: right;
    }
    /* Disable horizontal scrollbar */
    body, html {
        overflow-x: hidden;
    }
    </style>
    """
else:
    theme_css = """
    <style>
    /* Light Theme Styles */
    .stApp {
        background-color: #f6f8fa;
        color: #24292f;
    }
    .css-1d391kg, .stSidebar {
        background-color: #ffffff !important;
    }
    /* Glassmorphism Cards */
    .glass-card {
        background: #ffffff;
        border: 1px solid #d0d7de;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    /* Chat styling */
    .user-bubble {
        background-color: #dafbe1;
        color: #1a7f37;
        border-radius: 12px 12px 0px 12px;
        padding: 12px 16px;
        margin: 8px 0;
        max-width: 80%;
        float: left;
        text-align: left;
        border: 1px solid #cee8d5;
        font-family: inherit;
    }
    .assistant-bubble {
        background-color: #ddf4ff;
        color: #0969da;
        border-radius: 12px 12px 12px 0px;
        padding: 12px 16px;
        margin: 8px 0;
        max-width: 80%;
        float: right;
        text-align: right;
        border: 1px solid #c7ebff;
        font-family: inherit;
    }
    .chat-container {
        clear: both;
        width: 100%;
        display: block;
        overflow: hidden;
    }
    .citation-text {
        font-size: 0.8em;
        opacity: 0.85;
        margin-top: 6px;
        text-align: right;
    }
    /* Disable horizontal scrollbar */
    body, html {
        overflow-x: hidden;
    }
    </style>
    """

st.markdown(theme_css, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar & Configuration Setup
# ---------------------------------------------------------------------------

st.sidebar.title("AI Study Assistant")
st.sidebar.markdown("---")

# 1. PDF Upload Widget
st.sidebar.subheader("Document Upload")
uploaded_files = st.sidebar.file_uploader(
    "Upload study PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload one or more PDF documents (max 50 MB each)."
)

# Initialize components lazily in session state
if st.session_state.vector_store_manager is None:
    st.session_state.vector_store_manager = VectorStoreManager(embedding_model=embedding_model)
if st.session_state.llm_tutor is None:
    st.session_state.llm_tutor = LLMTutor(llm=llm)
if st.session_state.rag_engine is None:
    st.session_state.rag_engine = RAGEngine(llm=llm)
if st.session_state.memory_manager is None:
    st.session_state.memory_manager = MemoryManager()
if st.session_state.chatbot is None:
    st.session_state.chatbot = ChatbotRouter(
        vector_store=st.session_state.vector_store_manager,
        llm_tutor=st.session_state.llm_tutor,
        rag_engine=st.session_state.rag_engine,
        memory=st.session_state.memory_manager,
    )

# Process PDF uploads
if uploaded_files:
    new_uploads = [f for f in uploaded_files if f.name not in st.session_state.processed_files]
    if new_uploads:
        valid_paths = []
        for uploaded_file in new_uploads:
            filename = uploaded_file.name
            file_bytes = uploaded_file.getvalue()

            # Extension validation
            if not validate_pdf_extension(filename):
                st.sidebar.error(f"File '{filename}' is not a valid PDF: incorrect extension.")
                st.session_state.processed_files.add(filename)
                continue

            # Size validation (50 MB)
            try:
                validate_file_size(file_bytes, filename)
            except ValueError as ve:
                st.sidebar.error(str(ve))
                st.session_state.processed_files.add(filename)
                continue

            # Upload path validation
            target_path = os.path.join("data/uploads", filename)
            if not validate_upload_path(target_path):
                st.sidebar.error(f"Invalid file path detected for '{filename}'.")
                st.session_state.processed_files.add(filename)
                continue

            # Write file to safe uploads directory
            try:
                with open(target_path, "wb") as f:
                    f.write(file_bytes)
                valid_paths.append(target_path)
            except Exception as e:
                st.sidebar.error(f"Failed to save '{filename}': {e}")
                st.session_state.processed_files.add(filename)

        if valid_paths:
            with st.spinner("Indexing uploaded documents..."):
                try:
                    processor = PDFProcessor()
                    documents = processor.process_pdfs(valid_paths)

                    st.session_state.vector_store_manager.create_or_merge_index(documents)
                    for path in valid_paths:
                        basename = os.path.basename(path)
                        if basename not in st.session_state.uploaded_filenames:
                            st.session_state.uploaded_filenames.append(basename)

                    st.sidebar.success(f"{len(valid_paths)} document(s) successfully added to the Knowledge Base")
                except Exception as exc:
                    st.sidebar.error(f"Error processing PDFs: {exc}")
                finally:
                    # Mark all attempted files as processed so they don't loop on reruns
                    for uploaded_file in new_uploads:
                        st.session_state.processed_files.add(uploaded_file.name)

# Display accepted filenames
if st.session_state.uploaded_filenames:
    st.sidebar.subheader("Loaded Documents")
    for name in st.session_state.uploaded_filenames:
        st.sidebar.markdown(f"📄 {name}")

# Navigation Selector
st.sidebar.subheader("Navigation")
view_selection = st.sidebar.radio(
    "Go to",
    ["Chat", "Summary", "Study Tools"],
    index=0
)

st.sidebar.markdown("---")

# Session Controls
st.sidebar.subheader("Session Controls")

# Dark Theme Toggle
dark_theme_enabled = st.sidebar.toggle(
    "Dark Theme",
    value=st.session_state.dark_theme
)
if dark_theme_enabled != st.session_state.dark_theme:
    st.session_state.dark_theme = dark_theme_enabled
    st.rerun()

# New Session Button
if st.sidebar.button("New Session"):
    # Clear index
    if st.session_state.vector_store_manager is not None:
        st.session_state.vector_store_manager.clear()

    # Reset states
    st.session_state.chat_history = []
    st.session_state.generated_summary = None
    st.session_state.generated_study_materials = None
    st.session_state.uploaded_filenames = []
    st.session_state.processed_files = set()

    if st.session_state.chatbot is not None:
        st.session_state.chatbot.clear_history()

    # Clear uploads folder contents
    for filename in os.listdir("data/uploads"):
        file_path = os.path.join("data/uploads", filename)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
        except Exception:
            pass

    st.rerun()

# ---------------------------------------------------------------------------
# Main Panel Views Dispatcher
# ---------------------------------------------------------------------------

st.title("AI Study Assistant")
st.markdown("---")

# **CHAT VIEW**
if view_selection == "Chat":
    st.subheader("Conversational RAG Chat")

    # Sync chatbot history to session state
    st.session_state.chat_history = st.session_state.chatbot.get_history()

    # Render Welcome Message if History is Empty
    if not st.session_state.chat_history:
        st.markdown(
            """
            <div class="glass-card" style="margin-bottom: 20px;">
                <h3>👋 Welcome to AI Study Assistant!</h3>
                <p>I can help you with:</p>
                <ul style="line-height: 1.6;">
                    <li>📚 <b>Study concepts</b>: Ask me to explain any educational topic.</li>
                    <li>💻 <b>Programming</b>: Write, debug, or learn coding in Python, JavaScript, and more.</li>
                    <li>🤖 <b>AI & Machine Learning</b>: Explore neural networks, datasets, and GenAI.</li>
                    <li>📝 <b>Assignments</b>: Get help structuring and answering your assignment topics.</li>
                    <li>🎯 <b>Interview Preparation</b>: Practice with mock questions and career tips.</li>
                    <li>📄 <b>PDF-based Question Answering</b>: Upload a PDF in the sidebar to ask questions directly about its content.</li>
                </ul>
                <p style="margin-top: 15px; font-style: italic;">Upload a PDF if you want document-specific answers, or simply start chatting below!</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Render Chat History
    for msg in st.session_state.chat_history:
        role_class = "user-bubble" if msg.role == "user" else "assistant-bubble"
        role_label = "🧑‍🎓 You" if msg.role == "user" else "🤖 Tutor"

        # Build citation text if assistant message has them
        citation_html = ""
        if msg.role == "assistant" and msg.citations:
            citations_list = []
            for cit in msg.citations:
                if cit.page is not None:
                    citations_list.append(f"{cit.source} (Page {cit.page + 1})")
                else:
                    citations_list.append(cit.source)
            citation_html = f'<div class="citation-text">Citations: {", ".join(citations_list)}</div>'

        chat_html = (
            f'<div class="chat-container">'
            f'<div class="{role_class}">'
            f'<strong>{role_label}</strong><br/>'
            f'{msg.content}'
            f'{citation_html}'
            f'</div></div>'
        )
        st.markdown(chat_html, unsafe_allow_html=True)

    st.markdown("---")

    # Chat Controls & Text Input
    with st.form("chat_form", clear_on_submit=True, border=False):
        cols = st.columns([8, 2])
        with cols[0]:
            user_query = st.text_input(
                "Ask a question about the document:",
                placeholder="Type your question here (max 2000 characters)...",
                max_chars=2000,
                label_visibility="collapsed"
            )
        with cols[1]:
            submit_btn = st.form_submit_button("Send", use_container_width=True)

        if submit_btn and user_query.strip():
            with st.spinner("🤖 Tutor is typing..."):
                try:
                    st.session_state.chatbot.ask(user_query.strip())
                    st.rerun()
                except Exception as exc:
                    import logging
                    logger = logging.getLogger("app")
                    logger.error("Error during chatbot.ask: %s", exc, exc_info=True)
                    st.error("⚠️ The tutor encountered an error. This might be due to an API quota/rate limit or connectivity issue. Please try again in a moment.")

    # Chat Actions Row
    act_cols = st.columns([2, 2, 8])
    with act_cols[0]:
        # Export Chat History Button
        chat_text = st.session_state.chatbot.export_history_txt()
        if chat_text:
            filename = generate_download_filename("chat_history", "txt")
            st.download_button(
                label="Download Chat History",
                data=chat_text,
                file_name=filename,
                mime="text/plain",
                use_container_width=True
            )
        else:
            if st.button("Download Chat History", use_container_width=True):
                st.warning("There is no chat history to download.")

    with act_cols[1]:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chatbot.clear_history()
            st.rerun()

    # Auto scroll to bottom
    scroll_js = """
    <script>
        var body = window.parent.document.querySelector(".main");
        if (body) {
            body.scrollTop = body.scrollHeight;
        }
    </script>
    """
    components.html(scroll_js, height=0, width=0)


# **SUMMARY VIEW**
elif view_selection == "Summary":
    st.subheader("Document Summarisation")

    summary_gen = SummaryGenerator(st.session_state.vector_store_manager, llm)

    # Trigger Generation
    if st.button("Generate Summary"):
        try:
            with st.spinner("Generating overview and chapters..."):
                st.session_state.generated_summary = summary_gen.generate()
                st.success("Summary generated successfully!")
        except Exception as e:
            st.error(str(e))

    # Display result
    if st.session_state.generated_summary:
        result = st.session_state.generated_summary

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Document Summary")
        st.markdown(result.overview)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Chapter Summary")
        if result.has_chapter_summary and result.chapter_summary:
            st.markdown(result.chapter_summary)
        else:
            st.info("section-level summary is unavailable for this document")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Key Points")
        for point in result.key_points:
            st.markdown(point)
        st.markdown("</div>", unsafe_allow_html=True)

        # Download summary
        summary_txt = summary_gen.to_txt(result)
        filename = generate_download_filename("summary", "txt")
        st.download_button(
            label="Download Summary (.txt)",
            data=summary_txt,
            file_name=filename,
            mime="text/plain"
        )


# **STUDY TOOLS VIEW**
elif view_selection == "Study Tools":
    st.subheader("Study & Practice Tools")

    mcq_gen = MCQGenerator(st.session_state.vector_store_manager, llm)

    tab_mcq, tab_saq, tab_exam, tab_notes, tab_flash = st.tabs([
        "MCQs", "Short Answer", "Exam Questions", "Revision Notes", "Flashcards"
    ])

    with tab_mcq:
        st.markdown("#### Generate Multiple-Choice Questions")
        mcq_count = st.number_input("Number of MCQs to generate:", min_value=1, max_value=50, value=10, key="mcq_cnt")
        if st.button("Generate MCQs", key="btn_mcq"):
            try:
                with st.spinner("Generating MCQs..."):
                    st.session_state.generated_study_materials = mcq_gen.generate_mcqs(mcq_count)
            except Exception as e:
                st.error(str(e))

    with tab_saq:
        st.markdown("#### Generate Short-Answer Questions")
        saq_count = st.number_input(
            "Number of questions to generate:",
            min_value=1,
            max_value=50,
            value=10,
            key="saq_cnt"
        )
        if st.button("Generate Short Answer Questions", key="btn_saq"):
            try:
                with st.spinner("Generating SAQs..."):
                    st.session_state.generated_study_materials = mcq_gen.generate_short_answer_questions(saq_count)
            except Exception as e:
                st.error(str(e))

    with tab_exam:
        st.markdown("#### Generate Exam-Style Questions")
        exam_count = st.number_input(
            "Number of questions to generate:",
            min_value=1,
            max_value=50,
            value=10,
            key="exam_cnt"
        )
        if st.button("Generate Exam Questions", key="btn_exam"):
            try:
                with st.spinner("Generating Exam Questions..."):
                    st.session_state.generated_study_materials = mcq_gen.generate_exam_questions(exam_count)
            except Exception as e:
                st.error(str(e))

    with tab_notes:
        st.markdown("#### Generate Structured Revision Notes")
        if st.button("Generate Revision Notes", key="btn_notes"):
            try:
                with st.spinner("Generating Revision Notes..."):
                    st.session_state.generated_study_materials = mcq_gen.generate_revision_notes()
            except Exception as e:
                st.error(str(e))

    with tab_flash:
        st.markdown("#### Generate Flashcards")
        flash_count = st.number_input(
            "Number of flashcards to generate:",
            min_value=1,
            max_value=50,
            value=10,
            key="flash_cnt"
        )
        if st.button("Generate Flashcards", key="btn_flash"):
            try:
                with st.spinner("Generating Flashcards..."):
                    st.session_state.generated_study_materials = mcq_gen.generate_flashcards(flash_count)
            except Exception as e:
                st.error(str(e))

    # Display and Download generated study materials
    if st.session_state.generated_study_materials:
        st.markdown("---")
        st.subheader("Generated Materials")

        st.markdown(
            f'<div class="glass-card" style="white-space: pre-wrap; font-family: monospace;">'
            f'{st.session_state.generated_study_materials}'
            f'</div>',
            unsafe_allow_html=True
        )

        filename = generate_download_filename("study_materials", "txt")
        st.download_button(
            label="Download Study Materials (.txt)",
            data=st.session_state.generated_study_materials,
            file_name=filename,
            mime="text/plain"
        )
