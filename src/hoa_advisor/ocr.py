"""Vision OCR for scanned pages.

A page is sent to OCR for one of two reasons, and the second matters as much
as the first:

* **Sparse** — the page has essentially no text layer. It is an image of a
  page, so there is nothing to extract.
* **Garbled** — the page has a text layer, but it is bad machine OCR that a
  scanner baked in years ago. This is the dangerous case: the text is
  plentiful, so any length-based check waves it through, and the corpus ends
  up indexing "goirlnbn Area" where the page says "Common Area". Garbage that
  retrieves and gets quoted is worse than no text at all.

Pages are rendered with PyMuPDF and read by a vision model. Tesseract is not
required and would not help — it struggles on exactly the low-quality scans
that produced the garbled layers in the first place.

Results are cached on disk keyed by ``(document sha256, page number)``, so a
re-ingest never pays for the same page twice and editing the corpus only
re-OCRs what actually changed.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .extract import ExtractedDoc, Page
from .llm import LLM

# Pages are independent, so they OCR concurrently. Kept low: each request
# carries a full-page image, and the point is to hide latency, not to race
# the provider's rate limit.
OCR_WORKERS = 4

OCR_PROMPT = """Transcribe all text in this scanned page image, exactly as it appears.

Rules:
- Output only the transcribed text. No preamble, no commentary, no markdown fences.
- Preserve the reading order, line breaks, headings, numbered and lettered list
  markers, and section numbers (e.g. "ARTICLE IV", "Section 4.2(b)").
- Preserve tables as plain text rows, using " | " between cells.
- Transcribe headers, footers, page numbers, stamps, and handwritten
  annotations. Mark handwriting as [handwritten: ...].
- If a word is genuinely illegible, write [illegible] rather than guessing.
- If the page has no text at all, output exactly: [no text on page]
"""


def _cache_path(cache_dir: Path, sha256: str, page_no: int) -> Path:
    return cache_dir / sha256[:2] / f"{sha256}-p{page_no:04d}.txt"


def render_page_png(pdf_path: Path, page_no: int, long_edge: int) -> bytes:
    """Render one PDF page to PNG bytes, scaled so its long edge is ``long_edge``.

    Kept under the 2576px vision ceiling; above that the image is downscaled
    server-side anyway and only costs tokens.
    """
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        page = doc[page_no - 1]
        rect = page.rect
        longest = max(rect.width, rect.height) or 1
        zoom = long_edge / longest
        matrix = pymupdf.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        return pixmap.tobytes("png")


def ocr_page(
    llm: LLM,
    pdf_path: Path,
    page_no: int,
    *,
    cache_dir: Path,
    sha256: str,
    long_edge: int,
) -> str:
    """OCR a single page, using the on-disk cache when possible."""
    cached = _cache_path(cache_dir, sha256, page_no)
    if cached.exists():
        return cached.read_text(encoding="utf-8")

    image = render_page_png(pdf_path, page_no, long_edge)
    text = llm.vision(OCR_PROMPT, image).strip()
    if text == "[no text on page]":
        text = ""

    # An empty result is never cached. A reasoning model that spends its whole
    # token budget thinking returns an empty string rather than an error, and
    # caching that would permanently blind the document — a one-page scan
    # would index as zero chunks and silently never match a search again.
    # Leaving it uncached costs a re-read of a genuinely blank page on the
    # next full ingest, which is the cheaper mistake by far.
    if not text:
        return ""

    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(text, encoding="utf-8")
    return text


# Signals that a text layer is machine-OCR garbage rather than real text.
# Tuned against this corpus: clean pages (digital PDFs and our own vision
# output) sit at oddcap 0.013-0.032, garbled scanner layers at 0.04+.
_GARBLE_NOVOWEL = 0.045
_GARBLE_ODDCAP = 0.035
_GARBLE_MIN_WORDS = 25

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'./-]*")
_INTERIOR_CAP_RE = re.compile(r"[a-z][A-Z]")
_VOWELS = frozenset("aeiouy")


def garble_score(text: str) -> tuple[float, float, int]:
    """Return ``(vowel-less rate, interior-capital rate, word count)``."""
    words = [w for w in _WORD_RE.findall(text) if len(w) > 1]
    if not words:
        return 0.0, 0.0, 0
    lowered = [w.lower() for w in words]
    novowel = sum(1 for w in lowered if len(w) >= 4 and not _VOWELS & set(w)) / len(words)
    oddcap = sum(1 for w in words if _INTERIOR_CAP_RE.search(w)) / len(words)
    return novowel, oddcap, len(words)


def looks_garbled(text: str) -> bool:
    """True when a page's text layer looks like bad machine OCR.

    Old scans often ship with an OCR layer baked in by the scanner. It is
    plentiful — so a length check passes it happily — but it is wrong:
    "Common Area" arrives as "goirlnbn Area", "shall" as "ahall". Indexing
    that verbatim is worse than having no text at all, because it retrieves
    and gets quoted in an answer as if it were the document.

    Two signals separate it from real prose, and both are chosen to be blind
    to tables and forms (which are legitimately low on ordinary English words
    and must not be re-OCR'd for that reason alone):

    * **vowel-less words** — English words of four or more letters almost
      always contain a vowel; "thcrrEn" and "vlthort" do not.
    * **interior capitals** — a capital inside an otherwise-lowercase word
      ("shaIl", "trlrfiEd") is an optical confusion, not English.
    """
    novowel, oddcap, words = garble_score(text)
    if words < _GARBLE_MIN_WORDS:
        return False
    return novowel > _GARBLE_NOVOWEL or oddcap > _GARBLE_ODDCAP


def ocr_reason(page: Page, min_chars: int) -> str | None:
    """Why this page needs OCR: ``'sparse'``, ``'garbled'``, or ``None``."""
    text = page.text.strip()
    if len(text) < min_chars:
        return "sparse"
    if looks_garbled(text):
        return "garbled"
    return None


def needs_ocr(page: Page, min_chars: int) -> bool:
    """Whether a page needs OCR — because it has no text, or bad text."""
    return ocr_reason(page, min_chars) is not None


def apply_ocr(
    doc: ExtractedDoc,
    llm: LLM,
    *,
    cache_dir: Path,
    min_chars: int,
    long_edge: int,
    progress=None,
) -> int:
    """OCR every text-poor page of ``doc`` in place. Returns the page count.

    Only PDFs are eligible — a .docx always yields real text, so an empty one
    is genuinely empty rather than scanned.
    """
    if doc.kind != "pdf":
        return 0

    targets = [(p, r) for p in doc.pages if (r := ocr_reason(p, min_chars))]
    if not targets:
        return 0

    def run(item: tuple[Page, str]) -> tuple[Page, str, str]:
        page, reason = item
        return page, reason, ocr_page(
            llm,
            doc.abs_path,
            page.page_no,
            cache_dir=cache_dir,
            sha256=doc.sha256,
            long_edge=long_edge,
        )

    workers = min(OCR_WORKERS, len(targets))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for page, reason, text in pool.map(run, targets):
            if text:
                if reason == "garbled":
                    # Always replace. The existing layer is corrupt, and it is
                    # frequently *longer* than the clean transcription — a
                    # length comparison here would keep the garbage.
                    page.text = text
                else:
                    # Sparse page: the fragment already there may be real text
                    # the render missed, so keep whichever is fuller.
                    page.text = text if len(text) > len(page.text) else page.text
                page.source = "ocr"
            if progress:
                progress(page.page_no, len(targets))

    return len(targets)
