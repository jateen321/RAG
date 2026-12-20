"""
bm25_index.py — Hand-rolled Okapi BM25 keyword search, kept in memory.

Ported from the ``hybrid-search`` branch (2026-09-07). That version saved the
index as a pickle file and updated it from each indexer write path; by
December ``dedupe_report.py`` also deleted chunks without updating it, so the
file could silently drift from Chroma. This version has no file: it is
rebuilt from Chroma, the single source of truth, on first use and whenever
the collection's chunk count changes. Write paths in this process also call
``invalidate()``, which catches changes that keep the count equal.

What a stale index can and cannot do: retriever.py re-reads every BM25 hit
from Chroma under the caller's owner filter, so a stale index can only rank a
chunk too high or too low. It cannot return a deleted chunk or another
owner's chunk.
"""

import math
import re
import threading
from dataclasses import dataclass, field

from config import BM25_B, BM25_K1, BM25_LOAD_BATCH
from indexer import _clean_text
from owner_scope import OwnerScope, owner_allowed
from text_quality import _DEVA_HI, _DEVA_LO

# Devanagari matras (vowel signs) are Unicode category Mc/Mn, so \w (which
# requires str.isalnum()) shreds a word like "भाग्य" into one token per
# consonant. An explicit character class over Latin + the Devanagari block
# avoids that. The block also holds three punctuation marks (category Po):
# danda । U+0964, double danda ॥ U+0965, abbreviation sign ॰ U+0970. The
# September version's range included them, so "धर्म॥" and "धर्म" were
# different tokens and a sentence-final Hindi word never matched a query.
_DEVA_PUNCT = "\u0964\u0965\u0970"
_TOKEN_RE = re.compile(rf"(?:(?![{_DEVA_PUNCT}])[A-Za-z0-9{_DEVA_LO}-{_DEVA_HI}])+")


def tokenize(text: str) -> list[str]:
    """Tokenize queries and chunks the same way, so they agree on what a word is."""
    return [tok.casefold() for tok in _TOKEN_RE.findall(_clean_text(text))]


@dataclass
class BM25Index:
    term_freqs: dict[str, dict[str, int]] = field(default_factory=dict)  # chunk_id -> {term: count}
    doc_freqs: dict[str, int] = field(default_factory=dict)              # term -> chunks containing it
    doc_lengths: dict[str, int] = field(default_factory=dict)            # chunk_id -> token count
    doc_owners: dict[str, str | None] = field(default_factory=dict)      # chunk_id -> owner_id
    avgdl: float = 0.0
    n_docs: int = 0
    source_count: int = -1  # collection.count() when built; a change means rebuild


def build(chunks: dict[str, str], owners: dict[str, str | None]) -> BM25Index:
    """Build an index from {chunk_id: text} and {chunk_id: owner_id}."""
    index = BM25Index()
    for chunk_id, text in chunks.items():
        counts: dict[str, int] = {}
        for token in tokenize(text or ""):
            counts[token] = counts.get(token, 0) + 1
        index.term_freqs[chunk_id] = counts
        index.doc_lengths[chunk_id] = sum(counts.values())
        index.doc_owners[chunk_id] = owners.get(chunk_id)
        for term in counts:
            index.doc_freqs[term] = index.doc_freqs.get(term, 0) + 1
    index.n_docs = len(index.term_freqs)
    index.avgdl = sum(index.doc_lengths.values()) / index.n_docs if index.n_docs else 0.0
    return index


def build_from_collection(collection) -> BM25Index:
    """Scan every chunk in Chroma, in batches, and build the index.

    One unpaginated ``get()`` of 23,530 chunks raised peak memory from 117 MB
    to 697 MB (2026-12-20); batches let each page be freed before the next.
    The caller must hold ``chroma_db_lock`` so offsets stay stable.
    """
    count = collection.count()
    chunks: dict[str, str] = {}
    owners: dict[str, str | None] = {}
    for offset in range(0, count, BM25_LOAD_BATCH):
        page = collection.get(
            limit=BM25_LOAD_BATCH, offset=offset, include=["documents", "metadatas"],
        )
        for chunk_id, text, md in zip(page["ids"], page["documents"], page["metadatas"]):
            chunks[chunk_id] = text or ""
            owners[chunk_id] = (md or {}).get("owner_id")
    index = build(chunks, owners)
    index.source_count = count
    return index


_cache: BM25Index | None = None
_cache_lock = threading.Lock()


def invalidate() -> None:
    """Drop the cached index; the next search rebuilds it from Chroma."""
    global _cache
    with _cache_lock:
        _cache = None


def get_index(collection) -> BM25Index:
    """Return the cached index, rebuilding it if missing or out of date."""
    global _cache
    with _cache_lock:
        if _cache is None or _cache.source_count != collection.count():
            _cache = build_from_collection(collection)
        return _cache


def _idf(index: BM25Index, term: str) -> float:
    """Rare terms count more. The +1 keeps IDF positive for very common terms."""
    df = index.doc_freqs.get(term, 0)
    return math.log((index.n_docs - df + 0.5) / (df + 0.5) + 1)


def score(index: BM25Index, query_tokens: list[str], chunk_id: str) -> float:
    """Okapi BM25: sum over query terms of IDF x saturated, length-normalized TF."""
    counts = index.term_freqs[chunk_id]
    doc_len = index.doc_lengths[chunk_id]
    total = 0.0
    for term in query_tokens:
        tf = counts.get(term, 0)
        if tf == 0:
            continue
        norm = BM25_K1 * (1 - BM25_B + BM25_B * doc_len / index.avgdl)
        total += _idf(index, term) * tf * (BM25_K1 + 1) / (tf + norm)
    return total


def search(
    index: BM25Index, query: str, top_k: int, owner_id: OwnerScope = None,
) -> list[tuple[str, float]]:
    """Return up to top_k (chunk_id, score) pairs, best first, within owner scope."""
    query_tokens = tokenize(query)
    if not query_tokens or not index.n_docs:
        return []
    query_terms = set(query_tokens)
    scored = []
    for chunk_id, counts in index.term_freqs.items():
        if query_terms.isdisjoint(counts):
            continue
        if not owner_allowed(owner_id, index.doc_owners.get(chunk_id)):
            continue
        value = score(index, query_tokens, chunk_id)
        if value > 0:
            scored.append((chunk_id, value))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:top_k]
