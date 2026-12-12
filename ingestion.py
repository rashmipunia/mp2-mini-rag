"""Ingestion pipeline for the LIC's Jeevan Utsav (Plan 771) brochure.

Follows the Week 8 / Week 9 course pattern:

    parse_document  →  chunk_recursive  →  scrub_pii  →  enrich_metadata
       (W8 S2)          (W8 S2, W9 fix)       (W9 S2)        (W8 S2 + W9)

mp2_rag.py imports these functions; embedding and Qdrant storage live there.
"""
from __future__ import annotations

import datetime
import hashlib
import re
from pathlib import Path
from typing import Any

import pymupdf   # PyMuPDF — the course's `fitz`, under its current import name

KB_VERSION = "jeevan-utsav-brochure-2025"   # W9 knowledge lifecycle: tag every chunk with its source version


# ─── Parsing helpers: brochure layout rules ─────────────────────────────

# Numbered headings: "10. REVIVAL:" (capitals) or "20. Grievance Redressal Mechanism:" (≤5 words, ends with ':')
SECTION_RE = re.compile(r"^(\d{1,2})\.\s+([A-Z][A-Z0-9 &,/()'\-]+?|(?:[A-Z][a-z]+ ?){1,5}:)\s*:?\s*$")

# Un-numbered headings in the brochure: line start -> (section name, wrapped lines to skip)
EXTRA_HEADINGS = {
    "KEY FEATURES":                        ("1. Key Features", 0),
    "SECTION 45 OF INSURANCE ACT":         ("Section 45 of the Insurance Act", 0),
    "PROHIBITION OF REBATES":              ("Section 41 - Prohibition of Rebates", 1),
    "BEWARE OF SPURIOUS PHONE CALLS":      ("Beware of Spurious Phone Calls", 1),
    "LIFE INSURANCE CORPORATION OF INDIA": ("About LIC", 0),
}

# A line that starts a new paragraph: bullet, list item, "Note", "Table", ...
NEW_PARA_RE = re.compile(r"^(-|o\s|[a-h]\)|\([a-h]\)|[ivx]{1,4}\.|[A-H]\.\s|\d\.\s|Note|Table|Illustration)")

ASCII_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                           "–": "-", "—": "-", "•": "-", " ": " ", "\t": " "})


def heading_for(line: str) -> tuple[str, int] | None:
    """Return (section name, wrapped lines to skip) if the line is a section heading, else None."""
    match = SECTION_RE.match(line)
    if match:
        return f"{match.group(1)}. {match.group(2).rstrip(':').strip().title()}", 0
    for prefix, heading in EXTRA_HEADINGS.items():
        if line.startswith(prefix):
            return heading
    return None


def read_pages(path: Path) -> tuple[list[tuple[int, list[str]]], int]:
    """Return ([(printed page number, cleaned lines), ...], pages without text).

    The brochure prints its page number at the top or bottom of each page;
    that number becomes the chunk's `page`, so a citation matches the printed
    brochure. A page with no text layer (the image-only cover) is skipped and
    counted — the W8 scanned-PDF check.
    """
    with pymupdf.open(path) as pdf:
        raw_pages = [[ln.translate(ASCII_MAP).strip() for ln in page.get_text().splitlines()] for page in pdf]
    raw_pages = [[ln for ln in lines if ln] for lines in raw_pages]

    # Offset between PDF page index and printed number, from the first page whose first or last line is a number
    offset = next((int(line) - i for i, lines in enumerate(raw_pages, 1) if lines
                   for line in (lines[0], lines[-1]) if line.isdigit() and len(line) <= 2), 0)

    pages, empty = [], 0
    for i, lines in enumerate(raw_pages, 1):
        if not lines:
            empty += 1
            continue
        printed = str(i + offset)
        if printed in (lines[0], lines[-1]):                 # drop the page-number line only
            lines.remove(printed)
        pages.append((i + offset, lines))
    return pages, empty


# ─── Step A (W8): parse_document ────────────────────────────────────────

def parse_document(path: Path, start_section: str = "Introduction") -> dict[str, Any]:
    """Parse one brochure PDF into sections of paragraphs, each tagged with its page.

    Returns {source, doc_type, empty_pages, sections}, where sections is
    [{"section": name, "paragraphs": [(page, text), ...]}, ...].

    Wrapped lines are re-joined into paragraphs; a heading such as
    "10. REVIVAL:" opens a new section. `start_section` is the section still
    open at the end of the previous brochure part.
    """
    pages, empty_pages = read_pages(path)
    sections: list[dict[str, Any]] = [{"section": start_section, "paragraphs": []}]
    paragraph, para_page, skip = "", 0, 0

    for page_no, lines in pages:
        for line in lines:
            if skip:                                          # second line of a wrapped heading
                skip -= 1
                continue
            heading = heading_for(line)
            new_paragraph = heading or NEW_PARA_RE.match(line) or paragraph.endswith((".", ":"))
            if paragraph and new_paragraph:
                sections[-1]["paragraphs"].append((para_page, paragraph))
                paragraph = ""
            if heading:
                name, skip = heading
                sections.append({"section": name, "paragraphs": []})
                continue
            if not paragraph:
                para_page = page_no
            paragraph = f"{paragraph} {line}".strip()
    if paragraph:
        sections[-1]["paragraphs"].append((para_page, paragraph))

    return {
        "source": path.name,
        "doc_type": "pdf",
        "empty_pages": empty_pages,
        "sections": [s for s in sections if s["paragraphs"]],
    }


# ─── Step B (W8, max_size fix from W9): chunk_recursive ─────────────────

def chunk_recursive(text: str, target: int = 500, max_size: int = 800) -> list[str]:
    """Split at paragraph → line → sentence → word boundaries (course version).

    Guarantees every chunk is ≤ max_size characters: a block that cannot be
    split further is hard-split at max_size as a last resort.
    """
    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[str] = []

    def _split(block: str, si: int = 0) -> None:
        if len(block) <= target:
            if block.strip():
                chunks.append(block.strip())
            return
        sep = separators[min(si, len(separators) - 1)]
        current = ""
        for part in block.split(sep):
            candidate = current + sep + part if current else part
            if len(candidate) > target and current:
                _flush(current, si)
                current = part
            else:
                current = candidate
        if current.strip():
            _flush(current, si)

    def _flush(block: str, si: int) -> None:
        if len(block) > max_size and si < len(separators) - 1:
            _split(block, si + 1)
        elif len(block) > max_size:
            _hard_split(block)
        else:
            chunks.append(block.strip())

    def _hard_split(block: str) -> None:
        for start in range(0, len(block), max_size):
            piece = block[start:start + max_size].strip()
            if piece:
                chunks.append(piece)

    _split(text)
    return chunks


# ─── Step C (W9): scrub_pii ─────────────────────────────────────────────

# The regex layer from W9 Session 2. (Presidio NER is left out: it needs a
# ~500 MB spaCy model, and the brochure contains no customer names.)
PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PHONE": re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s-]?\d{3,4}[\s-]?\d{3,4}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}


def is_table_figure(match: re.Match) -> bool:
    """Domain rule: a PHONE match with another number right before or after it
    is a figure in a numeric table (e.g. the benefit illustrations), not a phone number.

    Without this rule the course regex redacted 14 chunks of illustration
    figures as <PHONE>.
    """
    before = match.string[:match.start()].rstrip()[-1:]
    after = match.string[match.end():].lstrip()[:1]
    return before.isdigit() or after.isdigit()


def scrub_pii(text: str) -> tuple[str, list[dict[str, str]]]:
    """Replace each regex PII match with a placeholder such as <EMAIL>.

    Runs between chunking and embedding, so PII never reaches the vectors.
    Returns (cleaned text, [{"type", "text"}, ...]) for the audit log.
    """
    found: list[dict[str, str]] = []

    def redact(match: re.Match, pii_type: str) -> str:
        if pii_type == "PHONE" and is_table_figure(match):
            return match.group()
        found.append({"type": pii_type, "text": match.group()})
        return f"<{pii_type}>"

    for pii_type, pattern in PII_PATTERNS.items():
        text = pattern.sub(lambda m, t=pii_type: redact(m, t), text)
    return text, found


# ─── Step D (W8 + W9): enrich_metadata ──────────────────────────────────

def enrich_metadata(text: str, pii_found: list[dict[str, str]], *, source: str, doc_type: str,
                    title: str, section: str, page: int, chunk_index: int) -> dict[str, Any]:
    """Attach the W8 metadata fields (source, doc_type, section, page, date,
    chunk_id) plus W9 fields (kb_version, has_pii, pii_types) to one chunk.

    chunk_id is deterministic (hash of source + position + text), so
    re-ingesting the same brochure produces the same IDs — idempotent.
    """
    return {
        "text": text,
        "source": source,
        "doc_type": doc_type,
        "title": title,
        "section": section,
        "page": page,
        "chunk_index": chunk_index,
        "chunk_id": hashlib.md5(f"{source}:{chunk_index}:{text}".encode()).hexdigest()[:12],
        "date": datetime.date.today().isoformat(),
        "kb_version": KB_VERSION,
        "has_pii": bool(pii_found),
        "pii_types": sorted({p["type"] for p in pii_found}),
    }
