"""Document summarisation module.

Defines SummaryResult and SummaryGenerator.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI

from utils.vector_store import VectorStoreManager
from chatbot.prompts import (
    SUMMARY_OVERVIEW_PROMPT,
    SUMMARY_CHAPTER_PROMPT,
    SUMMARY_KEY_POINTS_PROMPT,
)

logger = logging.getLogger(__name__)


@dataclass
class SummaryResult:
    """Represents the generated summaries and key points of a document."""
    overview: str
    chapter_summary: Optional[str]
    key_points: list[str]
    has_chapter_summary: bool


class SummaryGenerator:
    """Generates document-level summaries from indexed PDF chunks."""

    def __init__(self, vector_store: VectorStoreManager, llm: ChatGoogleGenerativeAI) -> None:
        """Initialise SummaryGenerator.

        Args:
            vector_store: VectorStoreManager containing the indexed documents.
            llm: ChatGoogleGenerativeAI model.
        """
        self.vector_store = vector_store
        self.llm = llm

    def generate(self) -> SummaryResult:
        """Retrieve context from the vector store and generate summaries."""
        if not self.vector_store.has_index():
            logger.warning("SummaryGenerator: Attempted summary generation with no knowledge base.")
            raise ValueError("Please upload a PDF document to generate a summary.")

        # Retrieve a broad sample of chunks (up to 30) for summarisation.
        results = self.vector_store.similarity_search_with_score("overview key concepts summary", k=30)
        if not results:
            logger.warning("SummaryGenerator: Index is empty or similarity search returned no results.")
            raise ValueError("Please upload a PDF document to generate a summary.")

        docs = [doc for doc, score in results]
        context_str = "\n\n".join([doc.page_content for doc in docs])

        try:
            # 1. Overview Summary
            overview_prompt = SUMMARY_OVERVIEW_PROMPT.format(context=context_str)
            overview_response = self.llm.invoke(overview_prompt)
            overview = overview_response.content.strip()

            # 2. Chapter/Section Summary
            chapter_prompt = SUMMARY_CHAPTER_PROMPT.format(context=context_str)
            chapter_response = self.llm.invoke(chapter_prompt)
            chapter_text = chapter_response.content.strip()

            # Check if chapter summary is indicated as unavailable
            unavailable_indicators = [
                "section-level summary is unavailable",
                "section-level summary unavailable",
                "summary is unavailable",
                "unavailable"
            ]
            if any(indicator in chapter_text.lower() for indicator in unavailable_indicators):
                chapter_summary = None
                has_chapter_summary = False
            else:
                chapter_summary = chapter_text
                has_chapter_summary = True

            # 3. Key Points (between 5 and 10 items)
            key_points_prompt = SUMMARY_KEY_POINTS_PROMPT.format(context=context_str)
            key_points_response = self.llm.invoke(key_points_prompt)
            key_points_text = key_points_response.content.strip()

            # Parse lines starting with bullets or numbers, clean them, and format them
            key_points = []
            for line in key_points_text.split("\n"):
                cleaned = line.strip()
                if not cleaned:
                    continue
                # Remove common bullet/number prefixes: •, -, *, 1., etc.
                match = re.match(r"^[•\-*\d\.\s]+(.*)$", cleaned)
                if match:
                    pt = match.group(1).strip()
                    if pt:
                        key_points.append(f"• {pt}")
                else:
                    key_points.append(f"• {cleaned}")

            # Keep between 5 and 10 items
            if len(key_points) > 10:
                key_points = key_points[:10]
            elif len(key_points) < 5:
                pass

            return SummaryResult(
                overview=overview,
                chapter_summary=chapter_summary,
                key_points=key_points,
                has_chapter_summary=has_chapter_summary
            )
        except Exception as exc:
            logger.error("SummaryGenerator: Failed to generate summary due to LLM error: %s", exc)
            raise RuntimeError("Generation failed. Please try again.") from exc

    def to_txt(self, result: SummaryResult) -> str:
        """Convert a SummaryResult into a plain-text string for downloading."""
        lines = [
            "Document Summary",
            "================",
            result.overview,
            "",
            "Chapter Summary",
            "==============="
        ]
        if result.has_chapter_summary and result.chapter_summary:
            lines.append(result.chapter_summary)
        else:
            lines.append("section-level summary is unavailable for this document")

        lines.extend([
            "",
            "Key Points",
            "=========="
        ])
        lines.extend(result.key_points)
        return "\n".join(lines)
