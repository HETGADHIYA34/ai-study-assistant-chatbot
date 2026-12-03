"""Property-based tests for utils/pdf_loader.py.

Each test is tagged with the feature and property it validates.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile

# Ensure the project root is on the path so `utils` can be imported.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hypothesis import given, settings, strategies as st

from utils.pdf_loader import PDFProcessor

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_minimal_pdf(text: str) -> bytes:
    """Build a minimal, valid single-page PDF containing *text*."""
    safe = (
        text[:200]
        .encode("ascii", errors="ignore")
        .decode("ascii")
    )
    for ch in ("\\", "(", ")"):
        safe = safe.replace(ch, "\\" + ch)

    if not safe.strip():
        safe = "Hello World"

    stream_content = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET"
    stream_bytes = stream_content.encode("latin-1")
    stream_length = len(stream_bytes)

    pdf_parts: list[bytes] = []

    def _add(s: str) -> None:
        pdf_parts.append(s.encode("latin-1"))

    _add("%PDF-1.4\n")

    # Object 1 — Catalog
    obj1_offset = sum(len(p) for p in pdf_parts)
    _add("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    # Object 2 — Pages
    obj2_offset = sum(len(p) for p in pdf_parts)
    _add("2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")

    # Object 3 — Page
    obj3_offset = sum(len(p) for p in pdf_parts)
    _add(
        "3 0 obj\n"
        "<< /Type /Page /Parent 2 0 R "
        "/MediaBox [0 0 612 792] "
        "/Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> "
        ">>\n"
        "endobj\n"
    )

    # Object 4 — Content stream
    obj4_offset = sum(len(p) for p in pdf_parts)
    header = f"4 0 obj\n<< /Length {stream_length} >>\nstream\n"
    pdf_parts.append(header.encode("latin-1"))
    pdf_parts.append(stream_bytes)
    _add("\nendstream\nendobj\n")

    # Object 5 — Font
    obj5_offset = sum(len(p) for p in pdf_parts)
    _add(
        "5 0 obj\n"
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
        "endobj\n"
    )

    # Cross-reference table
    xref_offset = sum(len(p) for p in pdf_parts)
    offsets = [obj1_offset, obj2_offset, obj3_offset, obj4_offset, obj5_offset]
    xref_lines = ["xref\n", f"0 {len(offsets) + 1}\n", "0000000000 65535 f \n"]
    for off in offsets:
        xref_lines.append(f"{off:010d} 00000 n \n")
    _add("".join(xref_lines))

    # Trailer
    _add(
        f"trailer\n<< /Size {len(offsets) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )

    return b"".join(pdf_parts)


# ---------------------------------------------------------------------------
# Property 3: Chunk metadata round-trip
# ---------------------------------------------------------------------------

_PROCESSOR = PDFProcessor(chunk_size=100, chunk_overlap=0)


@given(content=st.text(min_size=1, max_size=500, alphabet=st.characters(
    whitelist_categories=("Lu", "Ll", "Nd", "Zs"),
    whitelist_characters=" .,!?-",
)))
@settings(max_examples=50, deadline=None)
def test_chunk_metadata_round_trip(content: str) -> None:
    """Property 3: Chunk metadata round-trip."""
    pdf_bytes = _make_minimal_pdf(content)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        expected_source = os.path.basename(tmp_path)
        documents = _PROCESSOR.process_pdfs([tmp_path])

        assert len(documents) > 0, (
            f"process_pdfs returned no documents for content={content!r}"
        )

        for doc in documents:
            assert doc.metadata["source"] == expected_source, (
                f"metadata['source'] mismatch: "
                f"expected {expected_source!r}, got {doc.metadata['source']!r}"
            )

            page = doc.metadata["page"]
            assert isinstance(page, int), (
                f"metadata['page'] is not an int: got {type(page).__name__!r} "
                f"with value {page!r}"
            )
            assert page >= 0, (
                f"metadata['page'] is negative: got {page}"
            )
    finally:
        os.unlink(tmp_path)
