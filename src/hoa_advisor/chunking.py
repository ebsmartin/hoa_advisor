"""Page- and heading-aware chunking.

Two properties matter more than chunk size here:

* **Page attribution.** Every chunk records the page range it came from, so a
  citation can be opened at the right page of the original PDF.
* **Section headings.** Governing documents are addressed by section
  ("Article IV", "Section 4.2"), and a chunk cut out of the middle of one
  loses that anchor. The nearest preceding heading travels with the chunk, so
  both the model and the reader know where a quote sits in the document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .extract import Page

_HEADING_PATTERNS = [
    re.compile(r"^\s*ARTICLE\s+[IVXLCDM\d]+\b.*$", re.IGNORECASE),
    re.compile(r"^\s*SECTION\s+[\dIVXLCDM]+[\d.]*\b.*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\.\d+(?:\.\d+)*\s+\S.*$"),
    re.compile(r"^\s*[A-Z][A-Z0-9 \-&',./()]{6,70}\s*$"),
    re.compile(r"^\s*(?:EXHIBIT|SCHEDULE|APPENDIX|ADDENDUM)\s+[A-Z0-9]+\b.*$", re.IGNORECASE),
]

_MAX_HEADING_LEN = 90


@dataclass
class Chunk:
    ordinal: int
    page_start: int
    page_end: int
    heading: str
    text: str
    has_ocr: bool


@dataclass
class _Segment:
    text: str
    page_no: int
    source: str
    heading: str


def is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > _MAX_HEADING_LEN:
        return False
    # A line ending in a sentence period is prose, not a heading — unless it
    # is a numbered section header, which conventionally does end in one.
    if stripped.endswith(".") and not re.match(
        r"^\s*(ARTICLE|SECTION|\d+\.)", stripped, re.IGNORECASE
    ):
        return False
    return any(pattern.match(stripped) for pattern in _HEADING_PATTERNS)


def _segments(pages: list[Page]) -> list[_Segment]:
    """Flatten pages into paragraph-sized segments carrying their heading."""
    segments: list[_Segment] = []
    current_heading = ""

    for page in pages:
        text = page.text.replace("\r\n", "\n")
        # Blank-line-separated blocks, with single-newline runs kept intact so
        # that list items and short clauses do not become separate segments.
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
        for block in blocks:
            lines = block.split("\n")
            if lines and is_heading(lines[0]):
                current_heading = lines[0].strip()
            segments.append(
                _Segment(
                    text=block,
                    page_no=page.page_no,
                    source=page.source,
                    heading=current_heading,
                )
            )
    return segments


def _split_oversized(segment: _Segment, limit: int) -> list[_Segment]:
    """Break a paragraph that is longer than one whole chunk on sentence ends."""
    if len(segment.text) <= limit:
        return [segment]

    parts: list[_Segment] = []
    sentences = re.split(r"(?<=[.;:!?])\s+", segment.text)
    buffer = ""
    for sentence in sentences:
        if buffer and len(buffer) + len(sentence) + 1 > limit:
            parts.append(_Segment(buffer.strip(), segment.page_no, segment.source, segment.heading))
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip()
    if buffer:
        parts.append(_Segment(buffer.strip(), segment.page_no, segment.source, segment.heading))
    return parts


def chunk_pages(
    pages: list[Page],
    *,
    target_chars: int = 1400,
    overlap_chars: int = 250,
) -> list[Chunk]:
    """Pack pages into overlapping, heading-tagged chunks."""
    segments: list[_Segment] = []
    for segment in _segments(pages):
        segments.extend(_split_oversized(segment, target_chars))

    chunks: list[Chunk] = []
    buffer: list[_Segment] = []
    length = 0

    def flush() -> None:
        nonlocal buffer, length
        if not buffer:
            return
        text = "\n\n".join(s.text for s in buffer).strip()
        if not text:
            buffer, length = [], 0
            return
        chunks.append(
            Chunk(
                ordinal=len(chunks),
                page_start=min(s.page_no for s in buffer),
                page_end=max(s.page_no for s in buffer),
                # The heading in force at the start of the chunk is the one
                # that scopes its opening text.
                heading=buffer[0].heading,
                text=text,
                has_ocr=any(s.source == "ocr" for s in buffer),
            )
        )
        # Carry the tail forward so a passage split across a boundary is still
        # retrievable whole from at least one chunk.
        #
        # buffer[0] is deliberately never carried. Carrying the whole buffer
        # would leave the next flush with identical contents, emitting the
        # same chunk again and again for any segment near the target size.
        carried: list[_Segment] = []
        carried_len = 0
        for segment in reversed(buffer[1:]):
            if carried_len + len(segment.text) > overlap_chars:
                break
            carried.insert(0, segment)
            carried_len += len(segment.text)
        buffer = carried
        length = sum(len(s.text) + 2 for s in buffer)

    for segment in segments:
        if length and length + len(segment.text) > target_chars:
            flush()
        buffer.append(segment)
        length += len(segment.text) + 2

    # Final flush must not re-carry overlap, or it loops forever.
    if buffer:
        text = "\n\n".join(s.text for s in buffer).strip()
        if text and (not chunks or chunks[-1].text != text):
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    page_start=min(s.page_no for s in buffer),
                    page_end=max(s.page_no for s in buffer),
                    heading=buffer[0].heading,
                    text=text,
                    has_ocr=any(s.source == "ocr" for s in buffer),
                )
            )

    return chunks


def embed_text(title: str, doc_type: str, chunk: Chunk) -> str:
    """The string actually sent to the embedding model.

    The document title, its type, and the section heading are prepended so a
    question phrased in document terms ("what do the bylaws say about
    quorum") lands near the right chunk even when the body text never repeats
    the word "bylaws".
    """
    parts = [f"{title} ({doc_type})"]
    if chunk.heading:
        parts.append(chunk.heading)
    parts.append(chunk.text)
    return "\n".join(parts)
