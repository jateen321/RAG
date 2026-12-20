"""
Indexer — Chunks text and stores embeddings in ChromaDB.

Takes OCR-extracted text, splits into chunks, embeds with Gemini,
and stores in a persistent ChromaDB collection.
"""

import re
import time
import json
import hashlib
import os
import unicodedata
import threading
import chromadb
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.console import Console

from config import (
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, MAX_CHUNK_OVERLAP,
    MIN_CHUNK_LENGTH, CHROMA_DB_PATH, COLLECTION_NAME,
    EMBED_BATCH_SIZE, EMBED_BATCH_DELAY_S, EMBED_MAX_ATTEMPTS,
    EMBED_BACKOFF_BASE_S, EMBED_PACE_MAX_S, EMBED_PACE_DECAY_AFTER,
)
from embedding_client import get_embedding_client
from chroma_lock import LockedCollection, chroma_db_lock, validate_chroma_store
from owner_scope import OwnerScope, owner_allowed, owner_where

console = Console()

# Share the Gemini Developer API client for document embeddings.
_client = get_embedding_client()
_document_index_lock = threading.RLock()
OWNER_MIGRATION_BATCH_SIZE = 5000


def file_sha256(path) -> str:
    """Content identity independent of filename and upload route."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _complete_documents(metadatas: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for md in metadatas:
        if md and md.get("document_id"):
            groups.setdefault(md["document_id"], []).append(md)
    return {
        key: rows for key, rows in groups.items()
        if all(row.get("chunk_total", len(rows)) == len(rows) for row in rows)
    }


# Sentence-ending marks across our scripts:
#   . ! ?   → English      ।  ॥   → Devanagari danda / double danda
_SENTENCE_END = re.compile(r'(?<=[.!?।॥])\s+')

# Zero-width characters OCR sprinkles in (invisible, but they split tokens and
# make otherwise-identical words compare unequal): ZWSP, ZWNJ, ZWJ, BOM.
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"), None)


def _clean_text(text: str) -> str:
    """Normalize extracted/OCR text before chunking.

    - NFC: compose Devanagari matras into their canonical single form so the
      same word always has the same codepoints (better matching + embedding).
    - Drop zero-width joiners: OCR noise, invisible, but they fragment tokens.
    Blank lines (paragraph breaks) are preserved for _split_units; per-sentence
    whitespace is collapsed later, so no info for splitting is lost here.
    """
    text = unicodedata.normalize("NFC", text)
    return text.translate(_ZERO_WIDTH)


def _invalidate_bm25() -> None:
    """Tell this process's BM25 cache that Chroma changed.

    Function-local import: bm25_index imports _clean_text from this module.
    """
    import bm25_index
    bm25_index.invalidate()


def _split_units(text: str) -> list[str]:
    """Break text into the smallest pieces we refuse to cut across:
    paragraphs first (blank line), then sentences within each paragraph.
    Internal whitespace (incl. mid-sentence line breaks) is collapsed so a
    unit reads as one clean line."""
    units = []
    for para in re.split(r'\n\s*\n', text):
        for sent in _SENTENCE_END.split(para.strip()):
            sent = re.sub(r'\s+', ' ', sent).strip()
            if sent:
                units.append(sent)
    return units


def _document_id(source_name: str, source_type: str = "pdf") -> str:
    """Stable identifier for a document, independent of filename casing.

    macOS filesystems are case-insensitive, so `os.path.basename()` records
    whatever the user *typed* ("bhagya-...") rather than what is on disk
    ("Bhagya-..."). Hashing the casefolded name means both spellings resolve to
    the same document, so a re-index updates the document instead of silently
    creating a second one under a different capitalization.
    """
    key = f"{source_type}:{source_name.casefold()}"
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def _scoped_document_id(identity: str, source_type: str, owner_id: str | None) -> str:
    if owner_id:
        identity = f"{owner_id}:{identity}"
    return _document_id(identity, source_type)


def is_keyed_document_indexed(
    document_key: str, source_type: str, owner_id: str | None = None,
) -> bool:
    """True only when every chunk is stored; partial documents resume in index_chunks."""
    doc_id = _scoped_document_id(document_key, source_type, owner_id)
    metadatas = _get_collection().get(
        where={"document_id": doc_id}, include=["metadatas"]
    )["metadatas"] or []
    return bool(metadatas) and bool(_complete_documents(metadatas))


def _chroma_metadata(values: dict) -> dict:
    """Return metadata values Chroma can store.

    Chroma accepts scalar values only. Dropping ``None`` and stringifying any
    unexpected value here keeps source adapters from leaking lists/dicts into
    the database and failing after the expensive embedding step.
    """
    scalar = (str, int, float, bool)
    return {
        key: value if isinstance(value, scalar) else str(value)
        for key, value in values.items()
        if value is not None
    }


def _content_hash(text: str) -> str:
    """Fingerprint of a chunk's text. Two chunks with the same hash hold
    identical content — useful for spotting duplicates and for telling whether
    a re-extraction (e.g. a DPI change) actually altered the text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _chunk_text(text: str, page_num: int) -> list[dict]:
    """
    Split text into overlapping chunks on natural boundaries.

    Greedily packs whole sentences up to CHUNK_SIZE so a chunk never ends
    mid-word or mid-sentence. Consecutive chunks overlap by whole trailing
    sentences, carried back until at least CHUNK_OVERLAP characters are reached
    (so a tiny marker like "(2)" can't become a useless overlap) but never past
    MAX_CHUNK_OVERLAP (so one long sentence can't be duplicated wholesale into
    the next chunk). A single unit longer than CHUNK_SIZE (e.g. an OCR page with
    almost no punctuation) is hard-split on character size as a fallback.

    Returns list of dicts with 'text', 'page_number', 'chunk_index' and
    'content_hash'. The chunk's id is assigned by ``index_document``, which is
    the only layer that knows the document identity.
    """
    # 0. Normalize the text (NFC + strip zero-width OCR noise).
    text = _clean_text(text)

    # 1. Sentence-sized units, hard-splitting any unit bigger than a chunk.
    units = []
    for u in _split_units(text):
        if len(u) > CHUNK_SIZE:
            units += [u[i:i + CHUNK_SIZE] for i in range(0, len(u), CHUNK_SIZE)]
        else:
            units.append(u)

    # 2. Greedily pack units into chunks up to CHUNK_SIZE.
    chunks = []
    current = []          # units accumulated in the chunk being built
    current_len = 0
    chunk_index = 0

    def flush():
        nonlocal chunk_index
        chunk = " ".join(current).strip()
        if len(chunk) >= MIN_CHUNK_LENGTH:
            chunks.append({
                "text": chunk,
                "page_number": page_num,
                "chunk_index": chunk_index,
                "content_hash": _content_hash(chunk),
            })
            chunk_index += 1

    for unit in units:
        # +1 accounts for the space we join sentences with.
        if current and current_len + len(unit) + 1 > CHUNK_SIZE:
            flush()
            # 3. Carry whole trailing sentences back as the next chunk's head:
            #    enough to bridge context (>= CHUNK_OVERLAP), but never so much
            #    that the next chunk is largely a copy of this one
            #    (<= MAX_CHUNK_OVERLAP). The ceiling is checked BEFORE accepting
            #    a sentence, so one long sentence can no longer be carried whole.
            #    Iterating current[1:] leaves the first unit behind, so two
            #    consecutive chunks can never be fully nested.
            overlap, olen = [], 0
            for prev in reversed(current[1:]):
                if olen + len(prev) + 1 > MAX_CHUNK_OVERLAP:
                    break          # ceiling wins over the CHUNK_OVERLAP floor
                overlap.insert(0, prev)
                olen += len(prev) + 1
                if olen >= CHUNK_OVERLAP:
                    break          # bridge is long enough
            current, current_len = overlap, olen
        current.append(unit)
        current_len += len(unit) + 1

    flush()  # the final chunk

    return chunks


def _is_quota_error(exc: Exception) -> bool:
    """True for a rate-limit/quota rejection, whatever shape the SDK gives it."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "quota" in text or "resource_exhausted" in text


# ── Shared embedding pace ─────────────────────────────────────────────
# Deliberately module-level, not per-call. The old code set the backoff inside
# _embed_batch and slept a FLAT EMBED_BATCH_DELAY_S between batches, so state
# died with each batch: a run could be throttled seven times and still charge
# into batch eight at full speed. Quota is a property of the account over a
# time window, not of one batch, so the pace that respects it has to outlive
# the batch too.
_pace_delay = EMBED_BATCH_DELAY_S
_pace_ok_streak = 0


def _pace_penalise() -> None:
    """Back off the shared pace after a 429 (multiplicative, capped)."""
    global _pace_delay, _pace_ok_streak
    _pace_delay = min(_pace_delay * 2, EMBED_PACE_MAX_S)
    _pace_ok_streak = 0


def _pace_reward() -> None:
    """Ease the pace back toward the floor after a run of clean batches.

    Decay is gated on a STREAK rather than applied per success: halving after
    every single success would undo a penalty immediately and oscillate.
    """
    global _pace_delay, _pace_ok_streak
    if _pace_delay <= EMBED_BATCH_DELAY_S:
        return
    _pace_ok_streak += 1
    if _pace_ok_streak >= EMBED_PACE_DECAY_AFTER:
        _pace_delay = max(_pace_delay / 2, EMBED_BATCH_DELAY_S)
        _pace_ok_streak = 0


def _parse_retry_delay(value) -> float | None:
    """Read a google.rpc.RetryInfo duration, which arrives as "38s" or {seconds}."""
    if isinstance(value, dict):
        return float(value.get("seconds", 0)) + float(value.get("nanos", 0)) / 1e9
    if isinstance(value, str) and value.endswith("s"):
        try:
            return float(value[:-1])
        except ValueError:
            return None
    return None


def _quota_info(exc: Exception) -> dict:
    """Pull the quota metric name and any server-supplied wait out of a 429.

    google-genai puts the raw error JSON on ``APIError.details``. Google reports
    which quota was exceeded there as a google.rpc.QuotaFailure violation, and
    the wait it actually wants as google.rpc.RetryInfo. Both beat guessing:
    the metric name is the ONLY reliable way to tell a requests-per-minute limit
    (which smaller batches make worse and larger batches relieve) from a
    tokens-per-minute limit (where batch size changes nothing at all), and it
    also distinguishes a per-minute window from a per-day one.
    """
    # ``text`` collects every human-readable string that can say WHICH window
    # was hit: the error message, each violation's description, its quotaId.
    # The metric name alone cannot: the free tier uses one name,
    # ``embed_content_free_tier_requests``, for its per-minute AND per-day caps,
    # and only the wording ("... per day limit exceeded ...") tells them apart.
    info = {"metric": None, "retry_after": None, "raw": None, "text": [str(exc)]}
    details = getattr(exc, "details", None)
    if not isinstance(details, dict):
        return info
    info["raw"] = details
    error = details.get("error", details)
    if not isinstance(error, dict):
        return info
    if error.get("message"):
        info["text"].append(str(error["message"]))
    for item in error.get("details") or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("@type", ""))
        if "QuotaFailure" in kind:
            for violation in item.get("violations") or []:
                if isinstance(violation, dict):
                    info["metric"] = (
                        violation.get("quotaMetric")
                        or violation.get("quotaId")
                        or info["metric"]
                    )
                    for key in ("quotaId", "description"):
                        if violation.get(key):
                            info["text"].append(str(violation[key]))
        elif "RetryInfo" in kind:
            info["retry_after"] = _parse_retry_delay(item.get("retryDelay"))
    return info


_DAILY_MARKERS = ("per day", "per_day", "perday", "per-day", "daily")

# A per-minute window never needs more than about a minute's wait, so a server
# hint far beyond that means a long (daily) window even when the wording is one
# we have never seen. And no single sleep may exceed _MAX_RETRY_SLEEP_S: on
# 2026-12-16 the indexer slept 65,179 s (18 h) on a hint, hanging the caller.
_LONG_WINDOW_HINT_S = 300
_MAX_RETRY_SLEEP_S = 120


def _is_daily_quota(info: dict) -> bool:
    """True for a per-DAY allowance, which no backoff window will outlast.

    Retrying a daily quota burns 10+20+40+80 = 150s per batch before failing
    anyway, then repeats that on every remaining file. Fail fast instead.

    Checks the metric name, the payload's own wording (message, violation
    description, quotaId — see ``_quota_info``), and finally the server's
    retry hint: one longer than a few minutes cannot be a per-minute window.
    """
    texts = [info.get("metric") or "", *info.get("text", [])]
    if any(marker in t.lower() for t in texts for marker in _DAILY_MARKERS):
        return True
    hint = info.get("retry_after")
    return hint is not None and hint > _LONG_WINDOW_HINT_S


_quota_reported = False        # dump the full 429 payload once per process


def _embed_batch(batch: list[str]) -> list[list[float]]:
    """Embed one batch, retrying a quota rejection with exponential backoff.

    The previous version retried exactly once after a fixed 30s, and — crucially
    — the retry call itself was NOT inside a try block, so a second 429 escaped
    as a raw traceback and abandoned the whole document. Quota here is a
    per-minute window, so a single short wait is not reliably enough once that
    window has been saturated.

    Backoff within a batch stays exponential, but the server's own RetryInfo
    wins when it supplies one, and every 429 also nudges the SHARED inter-batch
    pace (see ``_pace_penalise``) so the next batch does not charge straight
    back into a window we already know is saturated.
    """
    global _quota_reported

    delay = EMBED_BACKOFF_BASE_S
    for attempt in range(1, EMBED_MAX_ATTEMPTS + 1):
        try:
            result = _client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
            )
            _pace_reward()
            return [e.values for e in result.embeddings]
        except Exception as exc:
            if not _is_quota_error(exc):
                raise
            info = _quota_info(exc)
            _pace_penalise()

            if not _quota_reported:
                _quota_reported = True
                console.print(
                    f"[dim]   ↳ quota metric: {info['metric'] or 'not reported'}"
                    f"  ·  server retry hint: {info['retry_after'] or 'none'}[/dim]"
                )
                if info["raw"] is not None:
                    console.print(
                        f"[dim]   ↳ 429 payload: "
                        f"{json.dumps(info['raw'], ensure_ascii=False)[:800]}[/dim]"
                    )

            if _is_daily_quota(info):
                hint = info["retry_after"]
                raise RuntimeError(
                    f"Daily embedding quota exhausted ({info['metric'] or 'metric not reported'}"
                    f"{f'; server says retry in {hint:g}s' if hint else ''}). Retrying "
                    f"cannot help before the daily window resets — nothing was "
                    f"written for this document. Rerun tomorrow, or raise the quota."
                ) from exc

            if attempt == EMBED_MAX_ATTEMPTS:
                raise RuntimeError(
                    f"Embedding quota still exhausted after {EMBED_MAX_ATTEMPTS} "
                    f"attempts (metric: {info['metric'] or 'unknown'}). Nothing was "
                    f"written for this document — rerun the index once the "
                    f"per-minute quota has recovered."
                ) from exc

            wanted = info["retry_after"] or delay
            wait = min(wanted, _MAX_RETRY_SLEEP_S)
            source = " (server hint)" if info["retry_after"] else ""
            if wait < wanted:
                source += f" (capped from {wanted:g}s)"
            console.print(
                f"[yellow]⏳ Rate limited (attempt {attempt}/"
                f"{EMBED_MAX_ATTEMPTS}) — waiting {wait:g}s{source}"
                f"; pace now {_pace_delay:g}s[/yellow]"
            )
            time.sleep(wait)
            delay *= 2


def _embed_texts(texts: list[str], batch_size: int = None, on_progress=None) -> list[list[float]]:
    """
    Embed texts with the configured Gemini embedding model.

    Batches, paces, and retries. The pacing sleep here previously never ran:
    ``index_document`` pre-sliced the work and called this with
    ``batch_size=len(batch)``, so the loop always executed exactly one iteration
    and the "is there another batch?" guard was never true. Callers now hand the
    FULL list over and receive progress through ``on_progress`` instead of
    re-implementing the batching.

    Args:
        texts: All chunk texts to embed.
        batch_size: Chunks per request. Defaults to ``EMBED_BATCH_SIZE``.
        on_progress: Optional callable invoked with the count just completed.
    """
    batch_size = batch_size or EMBED_BATCH_SIZE
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        all_embeddings.extend(_embed_batch(batch))

        if on_progress:
            on_progress(len(batch))

        # Proactive spacing between batches. Cheaper than being throttled:
        # a 1s pause costs ~1 minute over 72 batches, while one 429 costs a
        # 10-80s backoff and risks losing the document entirely. The delay is
        # the ADAPTIVE one, so a throttle earlier in the run (or in an earlier
        # document within the same process) still slows this batch down.
        if i + batch_size < len(texts):
            time.sleep(_pace_delay)

    return all_embeddings


def _get_collection():
    """Get or create the ChromaDB collection."""
    with chroma_db_lock():
        validate_chroma_store(CHROMA_DB_PATH, COLLECTION_NAME)
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return LockedCollection(collection)


def assign_legacy_documents(owner_id: str) -> int:
    """Assign unowned pre-tenancy Chroma rows to one explicit corpus owner."""
    if not owner_id:
        return 0
    collection = _get_collection()
    migrated = 0
    offset = 0
    while True:
        stored = collection.get(
            include=["metadatas"],
            limit=OWNER_MIGRATION_BATCH_SIZE,
            offset=offset,
        )
        ids = stored["ids"]
        if not ids:
            break
        updates = [
            (chunk_id, {**(metadata or {}), "owner_id": owner_id})
            for chunk_id, metadata in zip(ids, stored["metadatas"] or [])
            if not (metadata or {}).get("owner_id")
        ]
        if updates:
            collection.update(
                ids=[chunk_id for chunk_id, _ in updates],
                metadatas=[metadata for _, metadata in updates],
            )
            migrated += len(updates)
            _invalidate_bm25()  # owners changed; chunk count did not
        offset += len(ids)
        if len(ids) < OWNER_MIGRATION_BATCH_SIZE:
            break
    return migrated


def index_chunks(
    chunks: list[dict],
    source_name: str,
    source_type: str,
    *,
    document_key: str | None = None,
    source_metadata: dict | None = None,
    owner_id: str | None = None,
    on_progress=None,
) -> int:
    """Embed and store already-created chunks from any source adapter.

    Every chunk must contain ``text`` and ``chunk_index``. Location-specific
    fields (for example ``page_number`` or ``start_seconds``) are stored as
    metadata and passed through retrieval. ``document_key`` is the stable
    identity of the source; YouTube uses a video ID so title changes replace
    the same document instead of creating a duplicate.

    ``on_progress(stage, done, total)`` reports stage ``"embedding"`` with
    passages stored so far, so the API can show progress after OCR is done.
    """
    if not chunks:
        console.print("[red]❌ No text chunks created.[/red]")
        return 0

    console.print(f"   Created [bold]{len(chunks)}[/bold] chunks")

    collection = _get_collection()
    before = collection.count()
    doc_id = _scoped_document_id(document_key or source_name, source_type, owner_id)
    common_metadata = _chroma_metadata({
        **(source_metadata or {}),
        **({"owner_id": owner_id} if owner_id else {}),
    })

    ids = [
        (
            f"{doc_id}_p{chunk['page_number']:04d}_c{chunk['chunk_index']:03d}"
            if chunk.get("page_number") is not None
            else f"{doc_id}_c{chunk['chunk_index']:05d}"
        )
        for chunk in chunks
    ]

    # ── Resume ────────────────────────────────────────────────────────────
    # Chunk ids are deterministic, so anything already stored for this document
    # whose content_hash still matches does not need re-embedding. Chroma is
    # therefore its own checkpoint -- no second on-disk format to keep in sync.
    # The hash comparison matters: an id alone would wrongly reuse a vector for
    # a chunk whose text changed (a re-OCR at a different DPI, say).
    try:
        stored = collection.get(where={"document_id": doc_id}, include=["metadatas"])
        already = {
            sid: (md or {}).get("content_hash")
            for sid, md in zip(stored["ids"], stored["metadatas"] or [])
        }
    except Exception:                      # an unreadable collection just means
        already = {}                       # "resume nothing", never a failure

    # Resume a chunk ONLY on positive evidence: the id is present AND both
    # hashes exist AND they match. Comparing `already.get(id) != chunk_hash`
    # instead looks equivalent and is not -- a missing id yields None, an
    # absent content_hash yields None, and None == None silently marks an
    # unstored chunk as "already embedded". That skips it forever.
    pending = [
        position
        for position, chunk_id in enumerate(ids)
        if not (
            chunks[position].get("content_hash")
            and already.get(chunk_id)
            and already[chunk_id] == chunks[position]["content_hash"]
        )
    ]
    resumed = len(chunks) - len(pending)
    if on_progress is not None:
        on_progress("embedding", resumed, len(chunks))
    if resumed:
        console.print(
            f"   [dim]↩️  Resuming: {resumed}/{len(chunks)} chunks already "
            f"embedded and stored[/dim]"
        )

    def _metadata_for(position: int) -> dict:
        chunk = chunks[position]
        return _chroma_metadata({
            **common_metadata,
            **{k: v for k, v in chunk.items() if k != "text"},
            "source_type": source_type,
            "document_id": doc_id,
            "source_name": source_name,
            # Lets a reader tell a COMPLETE document from one abandoned partway.
            # Without it, a document that died at 54% looks indexed and gets
            # skipped forever.
            "chunk_total": len(chunks),
        })

    if pending:
        console.print("\n[bold]🧠 Generating embeddings...[/bold]")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task("Embedding chunks", total=len(pending))
            for start in range(0, len(pending), EMBED_BATCH_SIZE):
                positions = pending[start:start + EMBED_BATCH_SIZE]
                vectors = _embed_batch([chunks[i]["text"] for i in positions])

                # Store THIS batch before embedding the next. Previously every
                # batch was embedded before anything was written, so a quota
                # failure at 54% discarded 54% of a token budget that is itself
                # the scarce resource -- and the rerun had to spend it again.
                # Writing as we go makes hitting the limit cost one batch.
                collection.upsert(
                    ids=[ids[i] for i in positions],
                    embeddings=vectors,
                    documents=[chunks[i]["text"] for i in positions],
                    metadatas=[_metadata_for(i) for i in positions],
                )
                progress.update(task, advance=len(positions))
                if on_progress is not None:
                    on_progress("embedding", resumed + start + len(positions), len(chunks))

                if start + EMBED_BATCH_SIZE < len(pending):
                    time.sleep(_pace_delay)

    console.print("\n[bold]💾 Storing in vector database...[/bold]")

    # Reused vectors still need current document-level metadata after a changed
    # extraction (notably chunk_total and the complete-document fingerprint).
    reused_positions = sorted(set(range(len(chunks))) - set(pending))
    for start in range(0, len(reused_positions), EMBED_BATCH_SIZE):
        positions = reused_positions[start:start + EMBED_BATCH_SIZE]
        collection.update(
            ids=[ids[i] for i in positions],
            metadatas=[_metadata_for(i) for i in positions],
        )

    # Upsert replaces current positions but cannot remove positions left over
    # from an older, longer extraction. Remove those only after all new chunks
    # are safely written; an embedding failure therefore leaves the old source
    # untouched.
    stored_ids = collection.get(where={"document_id": doc_id}, include=[])["ids"]
    current_ids = set(ids)
    stale_ids = [stored_id for stored_id in stored_ids if stored_id not in current_ids]
    if stale_ids:
        collection.delete(ids=stale_ids)
    _invalidate_bm25()  # a re-index can change text without changing the count

    total_in_db = collection.count()
    added = total_in_db - before
    console.print(f"\n[green]✅ Indexed {len(chunks)} chunks![/green]")
    console.print(f"   📊 Total chunks in database: {total_in_db}")
    if added != len(chunks):
        console.print(
            f"   [dim]ℹ️  {max(added, 0)} new; existing chunks for this "
            "document were replaced.[/dim]"
        )
    return len(chunks)


def index_document(
    pages_text: list[dict],
    source_name: str,
    source_type: str = "pdf",
    *,
    document_key: str | None = None,
    source_metadata: dict | None = None,
    file_path=None,
    owner_id: str | None = None,
    on_progress=None,
) -> int:
    """
    Index extracted text into ChromaDB.

    Args:
        pages_text: List of {'page': int, 'text': str, 'method': str} from the
            OCR engine. 'method' is 'direct' or 'ocr'.
        source_name: Name of the source file, e.g. "CIL.pdf" or "notes.md".
        source_type: Kind of source this text came from, such as "pdf", "text",
            "markdown", or "youtube".
        file_path: Local source file, used for path-independent byte identity.
        document_key: Retained for caller compatibility; local document identity
            is now content-based rather than derived from this path/name hint.

    Returns:
        Number of chunks indexed.
    """
    # Step 1: Chunk all pages
    console.print("\n[bold]📦 Chunking text...[/bold]")
    all_chunks = []
    for page_data in pages_text:
        chunks = _chunk_text(page_data["text"], page_data["page"])
        # ocr_engine records how each page was read ('direct' vs 'ocr'). Carry
        # it onto every chunk from that page so retrieval failures can later be
        # correlated with the extraction method that produced them.
        method = page_data.get("method", "unknown")
        for chunk in chunks:
            chunk["extraction_method"] = method
        all_chunks.extend(chunks)

    if not all_chunks:
        return 0

    # All local ingestion routes meet here. A path is provenance, NOT identity.
    # Include positions so shared paragraphs in different books are not merged.
    signature = sorted(
        (c["page_number"], c["chunk_index"], c["text"]) for c in all_chunks
    )
    text_hash = hashlib.sha256(
        json.dumps(signature, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    file_hash = file_sha256(file_path) if file_path is not None else None
    identity = "file:" + file_hash if file_hash else "text:" + text_hash
    metadata = {
        **(source_metadata or {}),
        "document_text_sha256": text_hash,
        **({"file_sha256": file_hash} if file_hash else {}),
    }

    # Serialize check-and-index in the API process; deterministic IDs also make
    # concurrent writes of the same newly indexed file target the same rows.
    with _document_index_lock:
        collection = _get_collection()
        stored = collection.get(include=["metadatas"])
        complete = _complete_documents(stored["metadatas"] or [])
        for doc_id, rows in complete.items():
            if owner_id is not None and rows[0].get("owner_id") != owner_id:
                continue
            if rows[0].get("source_type") != source_type:
                continue
            if len(rows) != len(all_chunks):
                continue
            if all(row.get("document_text_sha256") == text_hash for row in rows):
                return 0
            # Upgrade legacy records only after comparing the WHOLE document.
            # Never infer equivalence from a filename or a single shared chunk.
            if any(row.get("document_text_sha256") for row in rows):
                continue
            legacy = collection.get(
                where={"document_id": doc_id}, include=["documents", "metadatas"]
            )
            legacy_signature = sorted(
                (md.get("page_number", -1), md.get("chunk_index", -1), text)
                for md, text in zip(legacy["metadatas"], legacy["documents"])
            )
            if signature == legacy_signature:
                collection.update(
                    ids=legacy["ids"],
                    metadatas=[{**md, "document_text_sha256": text_hash,
                                **({"file_sha256": file_hash} if file_hash else {})}
                               for md in legacy["metadatas"]],
                )
                return 0

        # Preserve the first source's location when resuming/re-extracting an
        # identical file through a different route, so existing links stay valid.
        tenant_identity = f"{owner_id}:{identity}" if owner_id else identity
        doc_id = _document_id(tenant_identity, source_type)
        previous = [md for md in stored["metadatas"] or []
                    if md and md.get("document_id") == doc_id]
        if previous:
            source_name = previous[0]["source_name"]
            metadata = {**previous[0], **metadata}
            for field in ("folder_root", "relative_path"):
                if field in previous[0]:
                    metadata[field] = previous[0][field]
                else:
                    metadata.pop(field, None)
        return index_chunks(
            all_chunks, source_name, source_type,
            document_key=identity, source_metadata=metadata, owner_id=owner_id,
            on_progress=on_progress,
        )


def _find_document_id(source_name: str, owner_id: OwnerScope = None) -> str | None:
    """Resolve a displayed source name to its stored document ID.

    Returns None when the name is ambiguous inside the scope (for example a
    user uploaded a file with the same name as a shared one), so a citation is
    never resolved to a guessed document.
    """
    metadatas = _get_collection().get(include=["metadatas"])["metadatas"] or []
    matches = {
        md.get("document_id")
        for md in metadatas
        if md
        and md.get("source_name", "").casefold() == source_name.casefold()
        and owner_allowed(owner_id, md.get("owner_id"))
    }
    matches.discard(None)
    return next(iter(matches)) if len(matches) == 1 else None


def is_document_indexed(
    source_name: str, *, file_path=None, owner_id: str | None = None,
) -> bool:
    """Check complete documents by file content when a local path is supplied.

    Legacy records without a byte fingerprint are checked after extraction in
    index_document. Name-only lookup is retained for compatibility, but is NOT
    used as an ingestion guard: different books can share a filename.
    """
    collection = _get_collection()
    if file_path is not None:
        fingerprint = file_sha256(file_path)
        metadatas = collection.get(
            where={"file_sha256": fingerprint}, include=["metadatas"]
        )["metadatas"] or []
        if owner_id is not None:
            metadatas = [md for md in metadatas if md and md.get("owner_id") == owner_id]
        complete = _complete_documents(metadatas)
        extension = os.path.splitext(str(file_path))[1].lower()
        source_type = {".pdf": "pdf", ".txt": "text", ".md": "markdown"}.get(extension)
        return any(
            all(md.get("file_sha256") == fingerprint
                and md.get("source_type") == source_type for md in rows)
            for rows in complete.values()
        )
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    if owner_id is not None:
        metadatas = [md for md in metadatas if md and md.get("owner_id") == owner_id]
    complete = _complete_documents(metadatas)
    target = os.path.basename(source_name).casefold()
    return any(
        md and os.path.basename(md.get("source_name", "")).casefold() == target
        for rows in complete.values() for md in rows
    )


def remove_document(source_name: str, owner_id: str | None = None) -> int:
    """Delete every chunk that came from one source document.

    Chunks carry a "document_id" metadata field, so Chroma can delete them with
    a metadata filter — no need to know the individual chunk ids. Lets you drop
    a single document without a full ``reset``.

    Matching on document_id rather than source_name makes removal
    case-insensitive: "bhagya-x.pdf" and "Bhagya-x.pdf" resolve to the same
    document, which is exactly the mismatch that previously let a re-index
    create a second copy under different capitalization.

    Args:
        source_name: The stored source name, e.g. "CIL.pdf" (as shown by `status`).

    Returns:
        Number of chunks deleted (0 if that source isn't indexed).
    """
    collection = _get_collection()
    doc_id = _find_document_id(source_name, owner_id)
    if not doc_id:
        return 0

    # Filter the delete by owner too, not just by the id found in scope: a
    # legacy unscoped document_id could otherwise match another corpus's chunks.
    where: dict = {"document_id": doc_id}
    owner_clause = owner_where(owner_id)
    if owner_clause is not None:
        where = {"$and": [where, owner_clause]}

    # Count first: delete(where=...) doesn't report how much it removed.
    matching = collection.get(where=where, include=[])["ids"]
    if not matching:
        return 0

    collection.delete(where=where)
    _invalidate_bm25()
    return len(matching)


def get_chunk(
    chunk_id: str, source_name: str, owner_id: OwnerScope = None,
) -> dict | None:
    """Return one indexed passage after verifying its displayed source name.

    Looking up the stable Chroma id is constant-size work. Fetching every chunk
    from a long book just to display one citation would make the evidence viewer
    increasingly slow as documents grow.
    """
    got = _get_collection().get(
        ids=[chunk_id], include=["documents", "metadatas"]
    )
    if not got["ids"]:
        return None

    md = (got["metadatas"] or [{}])[0] or {}
    if not owner_allowed(owner_id, md.get("owner_id")):
        return None
    if md.get("source_name", "").casefold() != source_name.casefold():
        return None

    return {
        "chunk_id": got["ids"][0],
        "source": md.get("source_name", source_name),
        "text": (got["documents"] or [""])[0],
        "page_number": md.get("page_number", 0),
        "chunk_index": md.get("chunk_index", 0),
        "extraction_method": md.get("extraction_method", "unknown"),
        "content_hash": md.get("content_hash", ""),
        "source_type": md.get("source_type", "unknown"),
        "start_seconds": md.get("start_seconds"),
        "end_seconds": md.get("end_seconds"),
    }


def get_chunk_by_citation(
    source_name: str,
    page_number: int,
    preview: str,
    owner_id: OwnerScope = None,
) -> dict | None:
    """Resolve a legacy citation only when its preview identifies one exact chunk.

    Conversation rows created before stable chunk IDs were exposed still retain
    the source, page, and the first 120 characters of the retrieved text. Limit
    the lookup to that document and page, then require an exact preview match so
    an evidence dialog never displays a guessed passage.
    """
    doc_id = _find_document_id(source_name, owner_id)
    if not doc_id:
        return None

    got = _get_collection().get(
        where={
            "$and": [
                {"document_id": doc_id},
                {"page_number": page_number},
            ]
        },
        include=["documents", "metadatas"],
    )
    matches = []
    for chunk_id, text, metadata in zip(
        got["ids"], got["documents"] or [], got["metadatas"] or []
    ):
        if text[:120].replace("\n", " ") != preview:
            continue
        md = metadata or {}
        matches.append({
            "chunk_id": chunk_id,
            "source": md.get("source_name", source_name),
            "text": text,
            "page_number": md.get("page_number", page_number),
            "chunk_index": md.get("chunk_index", 0),
            "extraction_method": md.get("extraction_method", "unknown"),
            "content_hash": md.get("content_hash", ""),
            "source_type": md.get("source_type", "unknown"),
            "start_seconds": md.get("start_seconds"),
            "end_seconds": md.get("end_seconds"),
        })

    return matches[0] if len(matches) == 1 else None


def get_document_chunks(
    source_name: str, owner_id: str | None = None,
) -> list[dict]:
    """Every stored chunk for one document, in reading order.

    Matches on document_id so casing doesn't matter, and sorts by
    (page_number, chunk_index) — Chroma returns rows in arbitrary order, but
    consecutive chunks only make sense to look at in sequence, since the whole
    point of inspecting them is to see how they overlap and where they break.

    Args:
        source_name: Source name as shown by `status`, e.g. "CIL.pdf".

    Returns:
        List of {'text', 'page_number', 'chunk_index', 'extraction_method',
        'content_hash', 'chunk_id'}; empty if that document isn't indexed.
    """
    collection = _get_collection()
    doc_id = _find_document_id(source_name, owner_id)
    if not doc_id:
        return []
    got = collection.get(
        where={"document_id": doc_id}, include=["documents", "metadatas"]
    )

    rows = []
    for cid, text, md in zip(got["ids"], got["documents"], got["metadatas"]):
        md = md or {}
        rows.append({
            "chunk_id": cid,
            "text": text,
            "page_number": md.get("page_number", 0),
            "chunk_index": md.get("chunk_index", 0),
            "extraction_method": md.get("extraction_method", "unknown"),
            "content_hash": md.get("content_hash", ""),
            "source_type": md.get("source_type", "unknown"),
            "start_seconds": md.get("start_seconds"),
            "end_seconds": md.get("end_seconds"),
        })

    rows.sort(key=lambda r: (r["page_number"], r["chunk_index"]))
    return rows


def get_stats(owner_id: OwnerScope = None) -> dict:
    """Get statistics about the indexed documents.

    Every chunk carries {"page", "source"} metadata, so we can aggregate it into
    a per-document breakdown. Only metadata is fetched — pulling documents or
    embeddings back would be needlessly expensive just to count things.

    Returns:
        {
          "total_chunks": int,
          "db_path": str,
          "documents": [{"source", "chunks", "pages", "first_page", "last_page"}]
        }
        ``documents`` is sorted by source name and is empty when nothing is indexed.
    """
    try:
        collection = _get_collection()
        if not collection.count():
            return {"total_chunks": 0, "db_path": CHROMA_DB_PATH, "documents": []}

        metadatas = collection.get(include=["metadatas"])["metadatas"] or []
        if owner_id is not None:
            metadatas = [
                md for md in metadatas
                if md and owner_allowed(owner_id, md.get("owner_id"))
            ]
        count = len(metadatas)

        # source -> set of pages it contributed (a page yields several chunks)
        pages_by_source: dict[str, set] = {}
        chunks_by_source: dict[str, int] = {}
        methods_by_source: dict[str, dict[str, int]] = {}
        types_by_source: dict[str, str] = {}
        urls_by_source: dict[str, str] = {}
        owners_by_source: dict[str, set] = {}
        for md in metadatas:
            md = md or {}
            source = md.get("source_name", "unknown")
            owners_by_source.setdefault(source, set()).add(md.get("owner_id"))
            types_by_source[source] = md.get("source_type", "unknown")
            if md.get("source_url"):
                urls_by_source[source] = md["source_url"]
            chunks_by_source[source] = chunks_by_source.get(source, 0) + 1
            page = md.get("page_number")
            if page is not None:
                pages_by_source.setdefault(source, set()).add(page)
            method = md.get("extraction_method", "unknown")
            methods_by_source.setdefault(source, {})
            methods_by_source[source][method] = (
                methods_by_source[source].get(method, 0) + 1
            )

        documents = []
        for source in sorted(chunks_by_source):
            pages = sorted(pages_by_source.get(source, set()))
            documents.append({
                "source": source,
                "chunks": chunks_by_source[source],
                "pages": len(pages),
                "first_page": pages[0] if pages else None,
                "last_page": pages[-1] if pages else None,
                "methods": methods_by_source.get(source, {}),
                "source_type": types_by_source.get(source, "unknown"),
                "source_url": urls_by_source.get(source),
                # Internal: lets the API decide who may delete this entry. The
                # API strips it before responding so owner UIDs never leave it.
                "owner_ids": sorted(o for o in owners_by_source[source] if o),
            })

        return {
            "total_chunks": count,
            "db_path": CHROMA_DB_PATH,
            "documents": documents,
        }
    except Exception:
        return {"total_chunks": 0, "db_path": CHROMA_DB_PATH, "documents": []}
