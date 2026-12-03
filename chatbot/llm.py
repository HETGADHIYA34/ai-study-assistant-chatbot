"""General tutoring chatbot using ChatGoogleGenerativeAI.

Defines LLMTutor.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from chatbot.memory import ChatMessage
from chatbot.prompts import TUTOR_SYSTEM_PROMPT, TUTOR_USER_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)


class LLMTutor:
    """Handles direct general conversation and tutoring queries using the Gemini LLM."""

    def __init__(
        self,
        llm: ChatGoogleGenerativeAI,
        history_window: int = 5,
    ) -> None:
        """Initialise the LLM Tutor.

        Args:
            llm: ChatGoogleGenerativeAI instance.
            history_window: Number of prior turns to include in the context.
        """
        self.llm = llm
        self.history_window = history_window

    def _build_history_str(self, chat_history: list[ChatMessage]) -> str:
        """Format the recent chat history into a human-readable string."""
        recent = chat_history[-self.history_window:] if chat_history else []
        parts = []
        for msg in recent:
            role_label = "User" if msg.role == "user" else "Assistant"
            parts.append(f"{role_label}: {msg.content}")
        return "\n".join(parts)

    def query(self, question: str, chat_history: list[ChatMessage]) -> str:
        """Query the tutor with a user question.

        Args:
            question: User's question.
            chat_history: Copy of conversation history.

        Returns:
            The LLM generated answer string.
        """
        history_str = self._build_history_str(chat_history)
        user_content = TUTOR_USER_PROMPT_TEMPLATE.format(
            history=history_str,
            question=question
        )
        messages = [
            SystemMessage(content=TUTOR_SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]
        logger.info("LLMTutor: sending casual query to LLM.")
        response = self.llm.invoke(messages)
        return response.content.strip()
