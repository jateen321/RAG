"""
Retriever — Searches ChromaDB for relevant chunks given a query.

Embeds the user's question using Gemini and finds the most similar chunks.
"""

import time

import chromadb
import numpy as np
from rich.console import Console

import bm25_index
from config import (
    EMBEDDING_MODEL, TOP_K,
    CHROMA_DB_PATH, COLLECTION_NAME,
)
from embedding_client import get_embedding_client
from chroma_lock import chroma_db_lock
from owner_scope import OwnerScope, owner_where

console = Console()

# Reuse the Gemini Developer API client for query embeddings.
_client = get_embedding_client()


def _locator(md: dict):
    """The position label a reader can actually navigate to, per source type.

    ``page_number`` only locates content in PDFs (889 distinct values across
    17,472 chunks). Every plain-text chunk stores page_number=1 and every
    YouTube chunk stores None, so passing it through unchanged produced
    citations like "Document section 1" for all 3,241 text chunks and a bare
    None for all 407 transcript chunks. The usable locator differs by type:

      pdf      -> page_number
      text/md  -> chunk_index, the only thing that varies within the file
      youtube  -> timestamp, which is also what timestamp_url links to

    Note ``md.get("page_number", "?")`` could not fix the YouTube case: the key
    is present with a None value, so the default never applied.
    """
    source_type = md.get("source_type")
    if source_type == "youtube":
        return md.get("timestamp") or "0:00"
    if source_type in {"text", "markdown"}:
        index = md.get("chunk_index")
        return index if index is not None else md.get("page_number", "?")
    page = md.get("page_number")
    return page if page is not None else "?"


def _format_results(results: dict, query_index: int) -> list[dict]:
    """Translate one Chroma result row into caller-facing chunk dictionaries."""
    retrieved = []
    for i, chunk_id in enumerate(results["ids"][query_index]):
        md = results["metadatas"][query_index][i] or {}
        retrieved.append({
            "chunk_id": chunk_id,
            "text": results["documents"][query_index][i],
            "page": _locator(md),
            "source": md.get("source_name", "unknown"),
            "distance": results["distances"][query_index][i],
            "source_type": md.get("source_type", "unknown"),
            "document_id": md.get("document_id", "unknown"),
            "chunk_index": md.get("chunk_index"),
            "extraction_method": md.get("extraction_method", "unknown"),
            "content_hash": md.get("content_hash", ""),
            "start_seconds": md.get("start_seconds"),
            "end_seconds": md.get("end_seconds"),
            "timestamp": md.get("timestamp"),
            "timestamp_url": md.get("timestamp_url"),
            "source_url": md.get("source_url"),
            "video_id": md.get("video_id"),
            "video_title": md.get("video_title"),
            "channel_name": md.get("channel_name"),
            "channel_id": md.get("channel_id"),
            "duration_seconds": md.get("duration_seconds"),
            "upload_date": md.get("upload_date"),
            "transcript_language": md.get("transcript_language"),
            "transcript_language_code": md.get("transcript_language_code"),
            "transcript_is_generated": md.get("transcript_is_generated"),
            "transcript_coverage_ratio": md.get("transcript_coverage_ratio"),
            "transcript_repeated_snippet_ratio": md.get(
                "transcript_repeated_snippet_ratio"
            ),
            "transcript_devanagari_letter_ratio": md.get(
                "transcript_devanagari_letter_ratio"
            ),
            "transcript_latin_letter_ratio": md.get(
                "transcript_latin_letter_ratio"
            ),
            "playlist_id": md.get("playlist_id"),
            "playlist_title": md.get("playlist_title"),
            "playlist_index": md.get("playlist_index"),
            "playlist_url": md.get("playlist_url"),
        })
    return retrieved


def retrieve_many(
    queries: list[str], top_k: int = None, owner_id: OwnerScope = None,
    timings: dict | None = None,
) -> list[list[dict]]:
    """Retrieve one ranked list per query using one batched embedding call.

    When ``timings`` is given, it receives ``embedding_s`` (the Gemini network
    call) and ``vector_search_s`` (the local Chroma lookup) separately.
    """
    if not queries:
        return []
    if top_k is None:
        top_k = TOP_K

    embed_started = time.perf_counter()
    result = _client.models.embed_content(model=EMBEDDING_MODEL, contents=queries)
    query_embeddings = [embedding.values for embedding in result.embeddings]
    search_started = time.perf_counter()
    try:
        return _search_collection(len(queries), query_embeddings, top_k, owner_id)
    finally:
        if timings is not None:
            timings["embedding_s"] = round(search_started - embed_started, 3)
            timings["vector_search_s"] = round(time.perf_counter() - search_started, 3)


def _search_collection(
    query_count: int, query_embeddings: list, top_k: int, owner_id: OwnerScope,
) -> list[list[dict]]:
    """Run one batched Chroma query for already-embedded queries."""
    with chroma_db_lock():
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        try:
            collection = client.get_collection(name=COLLECTION_NAME)
        except Exception:
            console.print("[red]❌ No indexed documents found![/red]")
            console.print("   Run: [bold]python app.py index <pdf_file>[/bold] first.")
            return [[] for _ in range(query_count)]

        where = owner_where(owner_id)
        if where is None:
            count = collection.count()
        else:
            count = len(collection.get(where=where, include=[])["ids"])
        if count == 0:
            console.print("[red]❌ Database is empty. Index a PDF first.[/red]")
            return [[] for _ in range(query_count)]

        results = collection.query(
            query_embeddings=query_embeddings,
            n_results=min(top_k, count),
            **({"where": where} if where is not None else {}),
            include=["documents", "metadatas", "distances"],
        )
    return [_format_results(results, i) for i in range(query_count)]


def _cosine_distance(left, right) -> float:
    """1 - cosine similarity, the same measure as the collection's hnsw:space."""
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1.0 - a.dot(b) / denom) if denom else 1.0


def retrieve_candidates(
    query: str, candidate_k: int, owner_id: OwnerScope = None,
) -> tuple[list[dict], list[dict]]:
    """Return (vector_ranked, bm25_ranked) chunk lists for hybrid fusion.

    BM25 hits are re-read from Chroma under the same owner filter as vector
    search, so a stale BM25 index can never return a deleted chunk or another
    owner's chunk. Each BM25 hit also gets its real cosine distance to the
    query, so code that reads ``distance`` treats both lists alike.
    """
    query_embedding = _client.models.embed_content(
        model=EMBEDDING_MODEL, contents=[query],
    ).embeddings[0].values
    where = owner_where(owner_id)
    scope = {"where": where} if where is not None else {}

    with chroma_db_lock():
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        try:
            collection = client.get_collection(name=COLLECTION_NAME)
        except Exception:
            console.print("[red]❌ No indexed documents found![/red]")
            return [], []
        count = collection.count() if where is None else len(
            collection.get(where=where, include=[])["ids"]
        )
        if count == 0:
            return [], []

        vector = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(candidate_k, count),
            include=["documents", "metadatas", "distances"],
            **scope,
        )
        ranked = bm25_index.search(
            bm25_index.get_index(collection), query, candidate_k, owner_id=owner_id,
        )
        rows = collection.get(
            ids=[chunk_id for chunk_id, _ in ranked],
            include=["documents", "metadatas", "embeddings"],
            **scope,
        ) if ranked else {"ids": []}

    found = {
        chunk_id: (rows["documents"][i], rows["metadatas"][i], rows["embeddings"][i])
        for i, chunk_id in enumerate(rows["ids"])
    }
    kept = [(chunk_id, score) for chunk_id, score in ranked if chunk_id in found]
    bm25_results = {
        "ids": [[chunk_id for chunk_id, _ in kept]],
        "documents": [[found[chunk_id][0] for chunk_id, _ in kept]],
        "metadatas": [[found[chunk_id][1] for chunk_id, _ in kept]],
        "distances": [[
            _cosine_distance(query_embedding, found[chunk_id][2]) for chunk_id, _ in kept
        ]],
    }
    bm25_chunks = _format_results(bm25_results, 0)
    for chunk, (_, score) in zip(bm25_chunks, kept):
        chunk["bm25_score"] = score
    return _format_results(vector, 0), bm25_chunks


def retrieve(
    query: str, top_k: int = None, owner_id: OwnerScope = None,
    timings: dict | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant chunks for a given query.

    Args:
        query: User's question (Hindi or English).
        top_k: Number of results to return (default: from config).

    Returns:
        List of dicts with keys: 'text', 'page', 'source', 'distance',
        'source_type', 'document_id', 'chunk_index', 'extraction_method',
        'content_hash'
        Sorted by relevance (most relevant first).
    """
    rows = retrieve_many([query], top_k=top_k, owner_id=owner_id, timings=timings)
    return rows[0] if rows else []
