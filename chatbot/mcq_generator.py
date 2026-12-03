"""Study material generation module.

Defines MCQGenerator.
"""

from __future__ import annotations

import logging
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.vector_store import VectorStoreManager
from chatbot.prompts import (
    MCQ_PROMPT_TEMPLATE,
    SHORT_ANSWER_PROMPT_TEMPLATE,
    EXAM_QUESTIONS_PROMPT_TEMPLATE,
    REVISION_NOTES_PROMPT_TEMPLATE,
    FLASHCARD_PROMPT_TEMPLATE,
)

logger = logging.getLogger(__name__)


class MCQGenerator:
    """Generates study materials (questions, notes, flashcards) from indexed document chunks."""

    def __init__(self, vector_store: VectorStoreManager, llm: ChatGoogleGenerativeAI) -> None:
        """Initialise MCQGenerator.

        Args:
            vector_store: VectorStoreManager containing the indexed documents.
            llm: ChatGoogleGenerativeAI model.
        """
        self.vector_store = vector_store
        self.llm = llm

    def _get_context_chunks(self, query: str = "study concepts", k: int = 20) -> list[Document]:
        """Retrieve relevant context chunks for generation."""
        if not self.vector_store.has_index():
            logger.warning("MCQGenerator: Attempted context retrieval with no knowledge base.")
            raise ValueError("Please upload a PDF document to generate study materials.")

        results = self.vector_store.similarity_search_with_score(query, k=k)
        if not results:
            logger.warning("MCQGenerator: Index is empty or similarity search returned no results.")
            raise ValueError("Please upload a PDF document to generate study materials.")

        return [doc for doc, score in results]

    def _clamp_count(self, count: int) -> int:
        """Clamp count to the valid range [1, 50]."""
        return max(1, min(count, 50))

    def generate_mcqs(self, count: int = 10) -> str:
        """Generate multiple-choice questions."""
        clamped_count = self._clamp_count(count)
        chunks = self._get_context_chunks(query="multiple choice questions", k=20)
        context_str = "\n\n".join([doc.page_content for doc in chunks])

        prompt = MCQ_PROMPT_TEMPLATE.format(context=context_str, count=clamped_count)
        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as exc:
            logger.error("MCQGenerator: Failed to generate MCQs: %s", exc)
            raise RuntimeError("Generation failed. Please try again.") from exc

    def generate_short_answer_questions(self, count: int = 10) -> str:
        """Generate short-answer questions."""
        clamped_count = self._clamp_count(count)
        chunks = self._get_context_chunks(query="short answer questions definitions", k=20)
        context_str = "\n\n".join([doc.page_content for doc in chunks])

        prompt = SHORT_ANSWER_PROMPT_TEMPLATE.format(context=context_str, count=clamped_count)
        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as exc:
            logger.error("MCQGenerator: Failed to generate short answer questions: %s", exc)
            raise RuntimeError("Generation failed. Please try again.") from exc

    def generate_exam_questions(self, count: int = 10) -> str:
        """Generate exam-style questions with difficulty and type labels."""
        clamped_count = self._clamp_count(count)
        chunks = self._get_context_chunks(query="exam style analysis application conceptual questions", k=20)
        context_str = "\n\n".join([doc.page_content for doc in chunks])

        prompt = EXAM_QUESTIONS_PROMPT_TEMPLATE.format(context=context_str, count=clamped_count)
        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as exc:
            logger.error("MCQGenerator: Failed to generate exam questions: %s", exc)
            raise RuntimeError("Generation failed. Please try again.") from exc

    def generate_revision_notes(self) -> str:
        """Generate revision notes."""
        chunks = self._get_context_chunks(query="key concepts summary definitions facts notes", k=20)
        context_str = "\n\n".join([doc.page_content for doc in chunks])

        prompt = REVISION_NOTES_PROMPT_TEMPLATE.format(context=context_str)
        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as exc:
            logger.error("MCQGenerator: Failed to generate revision notes: %s", exc)
            raise RuntimeError("Generation failed. Please try again.") from exc

    def generate_flashcards(self, count: int = 10) -> str:
        """Generate flashcards front/back pairs."""
        clamped_count = self._clamp_count(count)
        chunks = self._get_context_chunks(query="key concepts flashcards definitions questions answers", k=20)
        context_str = "\n\n".join([doc.page_content for doc in chunks])

        prompt = FLASHCARD_PROMPT_TEMPLATE.format(context=context_str, count=clamped_count)
        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as exc:
            logger.error("MCQGenerator: Failed to generate flashcards: %s", exc)
            raise RuntimeError("Generation failed. Please try again.") from exc
