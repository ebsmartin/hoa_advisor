"""Text extraction and document metadata.

Handles the three shapes present in a real HOA document folder: PDFs with a
text layer, PDFs that are pure scans, and Word documents. Pages are the unit
of extraction throughout, because a page number is what makes a citation
checkable against the original.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".docx"}

# Which document wins when two say different things. The governing hierarchy
# is a legal fact about HOAs, not a heuristic: the Declaration controls over
# the Bylaws, which control over Rules, which control over board policy.
_AUTHORITY_RULES: list[tuple[str, int, str]] = [
    (r"declarat|ccr|cc&r|covenant.*condition", 100, "Declaration / CC&Rs"),
    (r"articles of incorporation", 95, "Articles of Incorporation"),
    (r"bylaw", 90, "Bylaws"),
    (r"rules and regulation|rules & regulation", 80, "Rules and Regulations"),
    (r"policy|policies|guideline|authorization|task force", 70, "Board Policy"),
    # Checked after the specific document types: an amended CC&R or an amended
    # policy keeps its parent's authority, so this only catches a standalone
    # amendment whose parent is not named in the filename.
    (r"amendment", 85, "Amendment"),
    (r"reserve study", 55, "Reserve Study"),
    (r"insurance|certificate of insurance|coi", 55, "Insurance"),
    (r"agreement|contract", 50, "Contract"),
    (r"form|application|permit", 45, "Form"),
    (r"minutes", 40, "Meeting Minutes"),
    (r"agenda", 30, "Agenda"),
    (r"education|introduction to|pearls of wisdom|good to great", 20, "Homeowner Education"),
]

# Anchored on both sides: without the trailing \b, "Dec" matches inside
# "Declarations" and dates a CC&R amendment to December.
_MONTHS = (
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\b"
)


@dataclass
class Page:
    page_no: int
    text: str
    source: str = "text"  # 'text' | 'ocr'


@dataclass
class ExtractedDoc:
    abs_path: Path
    rel_path: str
    title: str
    category: str
    doc_type: str
    authority: int
    doc_year: int | None
    doc_date: str | None
    sha256: str
    size_bytes: int
    kind: str  # 'pdf' | 'docx'
    pages: list[Page] = field(default_factory=list)

    @property
    def ocr_page_numbers(self) -> list[int]:
        return [p.page_no for p in self.pages if p.source == "ocr"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_title(stem: str) -> str:
    """Turn a filename stem into something readable in a citation."""
    text = stem
    # Leading sort keys: "01 SFTA ...", "04 - SFTA ...".
    text = re.sub(r"^\s*\d{1,2}\s*[-–]?\s+", "", text)
    text = re.sub(r"[_]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text or stem


def _parse_dates(name: str) -> tuple[int | None, str | None]:
    """Pull a year and, when possible, a full date out of a filename.

    HOA filenames are dated three ways in this corpus: a bare MMDDYY run
    ("031323 STFA Minutes"), an explicit month name, or a plain year.
    """
    # MMDDYY / MMDDYYYY runs.
    for match in re.finditer(r"(?<!\d)(\d{2})(\d{2})(\d{2}|\d{4})(?!\d)", name):
        month, day, year = match.groups()
        month_i, day_i = int(month), int(day)
        year_i = int(year)
        if year_i < 100:
            year_i += 2000
        if 1 <= month_i <= 12 and 1 <= day_i <= 31 and 1980 <= year_i <= 2100:
            try:
                return year_i, date(year_i, month_i, day_i).isoformat()
            except ValueError:
                pass

    years = [int(y) for y in re.findall(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", name)]
    month_match = re.search(_MONTHS, name, re.IGNORECASE)
    if years:
        # A filename spanning a term ("2026 2027") is dated by its start.
        year_i = min(years) if len(years) > 1 else years[0]
        if month_match:
            month_name = month_match.group(0)[:3].lower()
            month_i = [
                "jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec",
            ].index(month_name) + 1
            return year_i, date(year_i, month_i, 1).isoformat()
        return year_i, None
    return None, None


def classify(rel_path: str, title: str) -> tuple[str, str, int]:
    """Return ``(category, doc_type, authority)`` for a document."""
    parts = Path(rel_path).parts
    category = parts[0] if len(parts) > 1 else "Uncategorized"
    haystack = f"{rel_path} {title}".lower()

    for pattern, authority, doc_type in _AUTHORITY_RULES:
        if re.search(pattern, haystack):
            # An amended governing document keeps its parent's authority; the
            # "amendment" rule only applies when nothing more specific matched.
            return category, doc_type, authority

    return category, "Document", 50


def _pdf_pages(path: Path) -> list[Page]:
    import pymupdf

    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        for index, page in enumerate(doc, start=1):
            pages.append(Page(page_no=index, text=(page.get_text() or "").strip()))
    return pages


def _docx_pages(path: Path, chars_per_page: int = 3000) -> list[Page]:
    """Split a Word document into pseudo-pages.

    A .docx has no page breaks until it is laid out, so citations into one
    reference an approximate part number rather than a printed page. Tables
    are included because HOA minutes routinely put motions and votes in one.
    """
    import docx

    document = docx.Document(str(path))
    blocks: list[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    pages: list[Page] = []
    buffer: list[str] = []
    length = 0
    for block in blocks:
        buffer.append(block)
        length += len(block) + 1
        if length >= chars_per_page:
            pages.append(Page(page_no=len(pages) + 1, text="\n".join(buffer)))
            buffer, length = [], 0
    if buffer:
        pages.append(Page(page_no=len(pages) + 1, text="\n".join(buffer)))
    return pages or [Page(page_no=1, text="")]


def extract(path: Path, docs_root: Path) -> ExtractedDoc:
    """Extract text and metadata. OCR is applied separately, by ingest."""
    rel_path = str(path.relative_to(docs_root))
    title = clean_title(path.stem)
    category, doc_type, authority = classify(rel_path, title)
    doc_year, doc_date = _parse_dates(path.name)
    kind = "pdf" if path.suffix.lower() == ".pdf" else "docx"

    pages = _pdf_pages(path) if kind == "pdf" else _docx_pages(path)

    return ExtractedDoc(
        abs_path=path,
        rel_path=rel_path,
        title=title,
        category=category,
        doc_type=doc_type,
        authority=authority,
        doc_year=doc_year,
        doc_date=doc_date,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        kind=kind,
        pages=pages,
    )


def discover(docs_root: Path) -> list[Path]:
    """All supported documents under ``docs_root``, in a stable order."""
    found = [
        p
        for p in sorted(docs_root.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not p.name.startswith("~$")  # Word lock files
    ]
    return found
