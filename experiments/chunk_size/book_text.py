"""Load the experiment's book slice as one continuous, normalized string.

The slice is Parts One and Two of the book (pages 24-119). Pages are joined
into one string so chunks can cross page breaks; ``page_starts`` maps a
character offset back to its page number.
"""
import re

import pymupdf

FIRST_PAGE, LAST_PAGE = 24, 119

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    """Collapse whitespace and straighten curly quotes, so matching ignores layout."""
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip()


def load_slice(pdf_path: str) -> tuple[str, list[tuple[int, int]]]:
    """Return (text, [(page_number, start_offset), ...]) for the slice."""
    doc = pymupdf.open(pdf_path)
    parts, page_starts, offset = [], [], 0
    for number in range(FIRST_PAGE, LAST_PAGE + 1):
        page_text = normalize(doc[number - 1].get_text())
        if not page_text:
            continue
        page_starts.append((number, offset))
        parts.append(page_text)
        offset += len(page_text) + 1  # +1 for the joining space
    return " ".join(parts), page_starts
