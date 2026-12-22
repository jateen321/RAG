"""FastAPI interface for the Gyaan Sarthi RAG pipeline."""

import hashlib
import logging
import os
import re
import tempfile
import threading
import time
from functools import wraps
from inspect import signature
from pathlib import Path
from typing import Callable
from uuid import uuid4

from fastapi import (
    Depends, FastAPI, File, Form, HTTPException, Query, Request, Response,
    UploadFile, status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from chromadb.errors import InternalError as ChromaInternalError
from config import (
    CONVERSATION_DB_PATH,
    DATA_DIR,
    FIREBASE_PROJECT_ID,
    GENERATED_IMAGE_DIR,
    INDEX_FOLDER_ROOTS,
    SESSION_COOKIE_MAX_AGE_S,
    SESSION_COOKIE_NAME,
    SESSION_COOKIE_SAMESITE,
    SESSION_COOKIE_SECURE,
    SHARED_CORPUS_OWNER_ID,
)
from auth import (
    AuthenticatedUser,
    create_session_cookie,
    get_current_user,
    get_optional_user,
    require_admin,
    verify_session_cookie,
)
from conversation_store import (
    attach_generated_image,
    conversation_exists,
    delete_conversation,
    get_conversation,
    get_generated_image_metadata,
    get_history_before_exchange,
    get_recent_history,
    list_conversations,
    record_exchange,
    replace_exchange_and_truncate,
    replace_latest_exchange_with_web_answer,
)
from document_ingester import (
    SOURCE_TYPES,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    extract_document as _extract_document,
    extract_text_document as _extract_text_document,
    index_folder,
    resolve_allowed_folder,
)
from document_storage import (
    DocumentExistsError,
    DocumentStorageError,
    document_key,
    get_document_store,
)
from rate_limit import (
    RateLimitExceeded,
    RateLimitUnavailable,
    get_rate_limiter,
)
from owner_scope import owner_ids
from backend.api import files as api_files
from backend.api.models import (
    AskRequest,
    EditExchangeRequest,
    FolderIndexRequest,
    IndexRequest,
    SessionRequest,
    YouTubeIndexRequest,
)

logger = logging.getLogger(__name__)


def _detected_prompt_image_type(data: bytes) -> str | None:
    return api_files.detected_prompt_image_type(data)


def _generated_image_path(image_id: str) -> Path:
    return api_files.generated_image_path(image_id, GENERATED_IMAGE_DIR)


def _save_generated_image(image_id: str, data: bytes) -> Path:
    return api_files.save_generated_image(image_id, data, GENERATED_IMAGE_DIR)


def _tenant_data_root(owner_id: str) -> Path:
    return api_files.tenant_data_root(owner_id, DATA_DIR, FIREBASE_PROJECT_ID)


def _resolve_data_document(filename: str, owner_id: str | None = None) -> Path:
    return api_files.resolve_data_document(
        filename, owner_id, DATA_DIR, FIREBASE_PROJECT_ID
    )


app = FastAPI(
    title="Gyaan Sarthi API",
    description="Index PDF, TXT, Markdown, and YouTube sources, then ask grounded questions.",
    version="1.3.0",
)

_default_origins = "http://localhost:3000,http://127.0.0.1:3000"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("RAG_ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_PROMPT_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_PROMPT_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_CONTENT_TYPES = {
    ".pdf": {"application/pdf", "application/octet-stream"},
    ".txt": {"text/plain", "application/octet-stream"},
    ".md": {"text/markdown", "text/plain", "application/octet-stream"},
}

_STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
def _corpus_owner_id(user: AuthenticatedUser | None) -> str:
    """Select the one corpus a request writes to (uploads, imports).

    Administrators curate the shared library. Every other verified user writes
    to a private corpus keyed by their Firebase UID. Guests cannot write, so the
    shared value here only matters for reads.
    """
    if user is None or user.is_admin:
        return SHARED_CORPUS_OWNER_ID
    return user.uid


def _readable_owner_ids(user: AuthenticatedUser | None) -> str | tuple[str, ...]:
    """Select every corpus a request may read (an ``owner_scope`` scope).

    Everyone reads the shared library. A signed-in user also reads their own
    uploads, and never another user's.
    """
    own = _corpus_owner_id(user)
    if own == SHARED_CORPUS_OWNER_ID:
        return SHARED_CORPUS_OWNER_ID
    return (SHARED_CORPUS_OWNER_ID, own)


@app.middleware("http")
async def enforce_trusted_origin(request: Request, call_next):
    """Reject cross-site state-changing requests from browser origins."""
    if request.method in _STATE_CHANGING_METHODS:
        try:
            _require_trusted_origin(request)
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
    expose_headers=["Retry-After", "X-RateLimit-Reason"],
)


def _answer_limits(use_web: bool, generate_image: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    rates = ["ask"]
    concurrency = ["interactive"]
    if use_web:
        rates.append("web")
        concurrency.append("web")
    if generate_image:
        rates.append("image")
        concurrency.append("image")
    return tuple(rates), tuple(concurrency)


def _rate_limited(
    *,
    rates: tuple[str, ...] = (),
    concurrency: tuple[str, ...] = (),
    select: Callable[[dict], tuple[tuple[str, ...], tuple[str, ...]]] | None = None,
):
    """Apply distributed admission without changing FastAPI route signatures."""
    def decorate(endpoint):
        endpoint_signature = signature(endpoint)

        @wraps(endpoint)
        async def wrapped(*args, **kwargs):
            arguments = endpoint_signature.bind(*args, **kwargs)
            arguments.apply_defaults()
            selected_rates, selected_concurrency = (
                select(arguments.arguments) if select else (rates, concurrency)
            )
            user = arguments.arguments["user"]
            if user is not None and user.is_admin:
                return await endpoint(*args, **kwargs)
            if user is None:
                http_request = arguments.arguments.get("http_request")
                client_host = (
                    http_request.client.host
                    if isinstance(http_request, Request) and http_request.client
                    else "unknown"
                )
                identity = "guest:" + hashlib.sha256(
                    client_host.encode("utf-8")
                ).hexdigest()
            else:
                identity = user.uid
            try:
                limiter = get_rate_limiter()
            except RuntimeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Request admission is not configured. Please try again later.",
                ) from exc
            try:
                async with limiter.admit(
                    identity,
                    rates=selected_rates,
                    concurrency=selected_concurrency,
                ):
                    return await endpoint(*args, **kwargs)
            except RateLimitExceeded as exc:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=exc.detail,
                    headers={
                        "Retry-After": str(exc.retry_after),
                        "X-RateLimit-Reason": exc.reason,
                    },
                ) from exc
            except RateLimitUnavailable as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc

        return wrapped
    return decorate


def _ask_request_limits(arguments: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    payload = arguments["payload"]
    if arguments["user"] is None:
        return _answer_limits(False, False)
    return _answer_limits(payload.use_web, payload.generate_image)


def _image_ask_limits(arguments: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return _answer_limits(arguments["use_web"], arguments["generate_image"])


@app.on_event("startup")
async def migrate_legacy_tenant_data() -> None:
    """Make pre-authentication vector rows part of the shared corpus."""
    from indexer import assign_legacy_documents

    await run_in_threadpool(assign_legacy_documents, SHARED_CORPUS_OWNER_ID)




@app.get("/")
def root() -> dict:
    return {
        "name": "Gyaan Sarthi API",
        "docs": "/docs",
        "health": "/health",
    }


def _require_trusted_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        raise HTTPException(status_code=403, detail="Untrusted request origin.")


@app.post("/auth/session")
async def session_login(
    payload: SessionRequest,
    request: Request,
    response: Response,
) -> dict:
    """Exchange a recently issued Firebase ID token for an HttpOnly session."""
    _require_trusted_origin(request)
    try:
        session_cookie = await run_in_threadpool(
            create_session_cookie, payload.id_token, SESSION_COOKIE_MAX_AGE_S
        )
        user = await run_in_threadpool(verify_session_cookie, session_cookie)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    response.set_cookie(
        SESSION_COOKIE_NAME,
        session_cookie,
        max_age=SESSION_COOKIE_MAX_AGE_S,
        httponly=True,
        secure=SESSION_COOKIE_SECURE,
        samesite=SESSION_COOKIE_SAMESITE,
        path="/",
    )
    return {"uid": user.uid, "email": user.email, "is_admin": user.is_admin}


@app.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
async def session_logout(request: Request, response: Response) -> None:
    _require_trusted_origin(request)
    response.delete_cookie(
        SESSION_COOKIE_NAME,
        path="/",
        secure=SESSION_COOKIE_SECURE,
        httponly=True,
        samesite=SESSION_COOKIE_SAMESITE,
    )


@app.get("/auth/me")
async def session_identity(
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    return {"uid": user.uid, "email": user.email, "is_admin": user.is_admin}


@app.get("/health")
def health(
    user: AuthenticatedUser | None = Depends(get_optional_user),
) -> dict:
    """Report liveness and the library visible to this request.

    Guests see the whole shared library; signed-in users also see their own
    uploads. ``deletable`` marks the entries DELETE /documents/{source} would
    accept from this caller; owner IDs themselves are never returned.
    """
    from indexer import get_stats

    stats = get_stats(owner_id=_readable_owner_ids(user))
    writable = _corpus_owner_id(user) if user is not None else None
    for document in stats.get("documents", []):
        owners = document.pop("owner_ids", [])
        document["deletable"] = writable is not None and writable in owners
    return {"status": "ok", **stats}


def _resolve_readable_document(
    source_path: str, user: AuthenticatedUser | None
) -> Path | str:
    """Find a source in the caller's own corpus first, then the shared one.

    Returns a temporary S3 link, or a local path. Local files stay readable with
    S3 on, because /index and /index/folder read documents from this disk.
    """
    store = get_document_store()
    for owner_id in reversed(owner_ids(_readable_owner_ids(user))):
        try:
            if store is not None:
                key = document_key(source_path, owner_id)
                if store.exists(key):
                    return store.temporary_url(key)
            return _resolve_data_document(source_path, owner_id)
        except ValueError:
            continue
    raise ValueError(f"Document not found: {source_path}")


@app.get("/documents/{source_path:path}", response_class=FileResponse)
def open_document(
    source_path: str,
    user: AuthenticatedUser | None = Depends(get_optional_user),
) -> Response:
    """Open a shared source, or one of the signed-in user's own sources."""
    try:
        document_path = _resolve_readable_document(source_path, user)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Document not found.") from exc
    except DocumentStorageError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if isinstance(document_path, str):
        # The link expires, so a browser must ask again instead of reusing it.
        return RedirectResponse(document_path, headers={"Cache-Control": "no-store"})

    media_types = {
        ".pdf": "application/pdf",
        ".txt": "text/plain; charset=utf-8",
        ".md": "text/markdown; charset=utf-8",
    }
    return FileResponse(document_path, media_type=media_types[document_path.suffix.lower()])


def _remove_private_upload(source_name: str, owner_id: str) -> bool:
    """Delete a private upload from S3 and from local disk, wherever it is."""
    removed_from_store = _remove_stored_upload(source_name, owner_id)
    return _remove_local_upload(source_name, owner_id) or removed_from_store


def _stored_document_in_use(key: str, owner_id: str) -> bool:
    """Whether any document indexed in this corpus still points at this key."""
    from indexer import get_stats

    for document in get_stats(owner_id=owner_id).get("documents", []):
        try:
            if document_key(document["source"], owner_id) == key:
                return True
        except ValueError:
            continue  # not a file-backed source (e.g. YouTube)
    return False


def _remove_stored_upload(source_name: str, owner_id: str) -> bool:
    """Delete an upload from S3 once no indexed document still uses it."""
    store = get_document_store()
    if store is None:
        return False
    try:
        key = document_key(source_name, owner_id)
    except ValueError:
        return False
    if _stored_document_in_use(key, owner_id) or not store.exists(key):
        return False
    store.delete(key)
    return True


def _remove_local_upload(source_name: str, owner_id: str) -> bool:
    """Delete a private upload's file once no indexed document still uses it.

    Several indexed names can resolve to one file (``X`` and ``data/X`` both
    map to ``X`` under the owner's root), so the file stays while any document
    left in this corpus resolves to the same path.
    """
    from indexer import get_stats

    root = _tenant_data_root(owner_id)
    if root == Path(DATA_DIR).resolve():
        return False  # no per-user folder (Firebase not configured): data/ is shared
    try:
        path = _resolve_data_document(source_name, owner_id)
    except ValueError:
        return False  # not a file-backed source (e.g. YouTube) or already gone
    for document in get_stats(owner_id=owner_id).get("documents", []):
        try:
            if _resolve_data_document(document["source"], owner_id) == path:
                return False
        except ValueError:
            continue
    path.unlink(missing_ok=True)
    return True


@app.delete("/documents/{source_name:path}")
@_rate_limited(rates=("ingest",), concurrency=("ingest",))
async def delete_document(
    source_name: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """Remove one source from the caller's own corpus.

    The scope is exactly one owner, never None (unfiltered; see owner_scope):
    an administrator removes from the shared library, anyone else only from
    their own uploads, so another corpus's document is simply not found (404).
    Runs inside the API process on purpose: a second process deleting from the
    same Chroma store would leave this process serving a stale vector index.

    Shared-library files are never deleted, because one file can back
    two indexed names; a private upload's file is removed once unused.
    """
    from indexer import remove_document

    owner_id = _corpus_owner_id(user)
    removed = await run_in_threadpool(remove_document, source_name, owner_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        file_removed = (
            owner_id != SHARED_CORPUS_OWNER_ID
            and await run_in_threadpool(_remove_private_upload, source_name, owner_id)
        )
    except DocumentStorageError as exc:
        # Say so: the user must not believe a private file is gone when it is not.
        logger.error("Left in storage after removal from the index: %r", source_name)
        raise HTTPException(
            status_code=503,
            detail="Removed from the library, but the stored file could not be deleted.",
        ) from exc
    return {"source": source_name, "chunks_removed": removed, "file_removed": file_removed}


@app.get("/passages/resolve-legacy")
async def resolve_legacy_passage(
    source: str = Query(min_length=1, max_length=4096),
    page: int = Query(ge=0),
    preview: str = Query(min_length=1, max_length=500),
    user: AuthenticatedUser | None = Depends(get_optional_user),
) -> dict:
    """Resolve citations saved before source responses included chunk IDs."""
    from indexer import get_chunk_by_citation

    passage = await run_in_threadpool(
        get_chunk_by_citation, source, page, preview, _readable_owner_ids(user)
    )
    if passage is None:
        raise HTTPException(status_code=404, detail="Exact cited passage not found.")
    return passage


@app.get("/passages/{chunk_id}")
async def passage_detail(
    chunk_id: str,
    source: str = Query(min_length=1, max_length=4096),
    user: AuthenticatedUser | None = Depends(get_optional_user),
) -> dict:
    """Return one cited passage, scoped to its source to prevent id confusion."""
    from indexer import get_chunk

    passage = await run_in_threadpool(
        get_chunk, chunk_id, source, _readable_owner_ids(user)
    )
    if passage is None:
        raise HTTPException(status_code=404, detail="Passage not found.")
    return passage


@app.post("/ask")
@_rate_limited(select=_ask_request_limits)
async def ask_question(
    payload: AskRequest,
    http_request: Request,
    user: AuthenticatedUser | None = Depends(get_optional_user),
) -> dict:
    """Answer a question. Guests get cited answers that are never saved."""
    if user is None and (
        payload.conversation_id or payload.use_web or payload.generate_image
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to save conversations, search the web, or generate images.",
        )
    return await _answer_and_record(
        payload.question,
        payload.conversation_id,
        use_web=payload.use_web,
        generate_image_requested=payload.generate_image,
        conversation_owner_id=user.uid if user else None,
        corpus_owner_ids=_readable_owner_ids(user),
    )


@app.post("/ask/image")
@_rate_limited(select=_image_ask_limits)
async def ask_question_with_image(
    question: str = Form(min_length=1, max_length=2000),
    image: UploadFile = File(...),
    conversation_id: str | None = Form(default=None, min_length=1, max_length=64),
    use_web: bool = Form(default=False),
    generate_image: bool = Form(default=False),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """Answer one multimodal prompt without persisting the attached image."""
    if image.content_type not in ALLOWED_PROMPT_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Choose a PNG, JPEG, or WebP image.",
        )
    image_data = await image.read(MAX_PROMPT_IMAGE_BYTES + 1)
    if len(image_data) > MAX_PROMPT_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Choose an image no larger than 10 MB.",
        )
    if not image_data:
        raise HTTPException(status_code=400, detail="The attached image is empty.")
    if _detected_prompt_image_type(image_data) != image.content_type:
        raise HTTPException(
            status_code=400,
            detail="The image contents do not match its file type.",
        )
    return await _answer_and_record(
        question,
        conversation_id,
        image_data=image_data,
        image_mime_type=image.content_type,
        use_web=use_web,
        generate_image_requested=generate_image,
        conversation_owner_id=user.uid,
        corpus_owner_ids=_readable_owner_ids(user),
    )


async def _answer_and_record(
    raw_question: str,
    conversation_id: str | None,
    *,
    image_data: bytes | None = None,
    image_mime_type: str | None = None,
    use_web: bool = False,
    generate_image_requested: bool = False,
    conversation_owner_id: str | None,
    corpus_owner_ids: str | tuple[str, ...],
) -> dict:
    from rag_engine import (
        ask_with_sources,
        generate_image,
        image_prompt_for_answer,
        search_web,
    )

    request_started = time.perf_counter()
    if conversation_id and not conversation_owner_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to continue a saved conversation.",
        )
    if conversation_id and not await run_in_threadpool(
        conversation_exists,
        CONVERSATION_DB_PATH,
        conversation_id,
        conversation_owner_id,
    ):
        raise HTTPException(status_code=404, detail="Conversation not found.")

    try:
        question = raw_question.strip()
        image_kwargs = {}
        if image_data is not None:
            image_kwargs = {
                "image_data": image_data,
                "image_mime_type": image_mime_type,
            }
        history = []
        history_started = time.perf_counter()
        if conversation_id:
            from conversation_memory import MAX_HISTORY_EXCHANGES

            history = await run_in_threadpool(
                get_recent_history, CONVERSATION_DB_PATH,
                conversation_id, MAX_HISTORY_EXCHANGES,
                conversation_owner_id,
            )
        history_s = round(time.perf_counter() - history_started, 3)
        if use_web:
            result = await run_in_threadpool(
                search_web,
                question,
                chat_history=history,
                **image_kwargs,
            )
        else:
            document_kwargs = {
                "prepare_image_prompt": True,
            } if generate_image_requested else {}
            document_kwargs["owner_id"] = corpus_owner_ids
            result = await run_in_threadpool(
                ask_with_sources,
                question,
                chat_history=history,
                **image_kwargs,
                **document_kwargs,
            )
        timings = result.setdefault("timings", {})
        timings["history_s"] = history_s
        image_result = None
        image_prompt = result.pop("image_prompt", "")
        if generate_image_requested:
            if use_web:
                image_prompt = image_prompt_for_answer(question, result["answer"])
            if not image_prompt:
                raise RuntimeError("No grounded image prompt was prepared.")
            image_started = time.perf_counter()
            image_result = await run_in_threadpool(generate_image, image_prompt)
            timings["image_generation_s"] = round(time.perf_counter() - image_started, 3)
        exchange_id = str(uuid4())
        save_started = time.perf_counter()
        if conversation_owner_id:
            conversation_id = await run_in_threadpool(
                record_exchange,
                CONVERSATION_DB_PATH,
                conversation_id,
                question,
                result["answer"],
                result.get("sources", []),
                result.get("timings", {}).get("total_s"),
                exchange_id,
                result.get("answer_basis", "documents"),
                result.get("web_search_available", False),
                generate_image_requested,
                image_prompt,
                conversation_owner_id,
            )
        response = {
            **result,
            "conversation_id": conversation_id,
            "exchange_id": exchange_id,
            "web_search_available": False,
            "image_generation_available": False,
        }
        if image_result is not None:
            image_id = str(uuid4())
            destination = await run_in_threadpool(
                _save_generated_image, image_id, image_result["image_data"]
            )
            attached = await run_in_threadpool(
                attach_generated_image,
                CONVERSATION_DB_PATH,
                conversation_id,
                exchange_id,
                image_id,
                image_result["image_mime_type"],
                conversation_owner_id,
            )
            if not attached:
                destination.unlink(missing_ok=True)
                raise RuntimeError("The generated image could not be attached to the answer.")
            response.update({
                "generated_image_id": image_id,
                "generated_image_url": f"/generated-images/{image_id}",
                "generated_image_mime_type": image_result["image_mime_type"],
            })
        # The engine's total_s (saved with the exchange) stops at generation;
        # these cover the API work around it, up to just before the response.
        timings["save_s"] = round(time.perf_counter() - save_started, 3)
        timings["request_total_s"] = round(time.perf_counter() - request_started, 3)
        return response
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ChromaInternalError as exc:
        logger.exception("Chroma access failed")
        raise HTTPException(
            status_code=503,
            detail="The indexed library is temporarily busy. Please try again.",
        ) from exc


@app.get("/conversations")
async def conversation_history(
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    conversations = await run_in_threadpool(
        list_conversations, CONVERSATION_DB_PATH, 50, user.uid
    )
    return {"conversations": conversations}


@app.get("/conversations/{conversation_id}")
async def conversation_detail(
    conversation_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    conversation = await run_in_threadpool(
        get_conversation, CONVERSATION_DB_PATH, conversation_id, user.uid
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@app.put("/conversations/{conversation_id}/exchanges/{exchange_id}")
@_rate_limited(rates=("ask",), concurrency=("interactive",))
async def edit_exchange(
    conversation_id: str,
    exchange_id: str,
    request: EditExchangeRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """Edit one prompt, regenerate it, and discard later branch exchanges."""
    from conversation_memory import MAX_HISTORY_EXCHANGES
    from rag_engine import ask_with_sources

    question = request.question.strip()
    history = await run_in_threadpool(
        get_history_before_exchange,
        CONVERSATION_DB_PATH,
        conversation_id,
        exchange_id,
        MAX_HISTORY_EXCHANGES,
        user.uid,
    )
    if history is None:
        raise HTTPException(status_code=404, detail="Exchange not found.")
    try:
        result = await run_in_threadpool(
            ask_with_sources,
            question,
            chat_history=history,
            owner_id=_readable_owner_ids(user),
        )
        replaced = await run_in_threadpool(
            replace_exchange_and_truncate,
            CONVERSATION_DB_PATH,
            conversation_id,
            exchange_id,
            question,
            result["answer"],
            result.get("sources", []),
            result.get("timings", {}).get("total_s"),
            result.get("answer_basis", "documents"),
            result.get("web_search_available", False),
            result.get("image_generation_available", False),
            result.get("image_prompt", ""),
            user.uid,
        )
        if not replaced:
            raise HTTPException(status_code=404, detail="Exchange not found.")
        return {
            **result,
            "conversation_id": conversation_id,
            "exchange_id": exchange_id,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/conversations/{conversation_id}/exchanges/{exchange_id}/search-web")
@_rate_limited(rates=("web",), concurrency=("interactive", "web"))
async def search_web_for_exchange(
    conversation_id: str,
    exchange_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """Run Google Search only after an eligible document answer offers it."""
    from conversation_memory import MAX_HISTORY_EXCHANGES
    from rag_engine import search_web

    conversation = await run_in_threadpool(
        get_conversation, CONVERSATION_DB_PATH, conversation_id, user.uid
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    exchange = next(
        (item for item in conversation["exchanges"] if item["id"] == exchange_id),
        None,
    )
    if exchange is None:
        raise HTTPException(status_code=404, detail="Exchange not found.")
    if not exchange["web_search_available"]:
        raise HTTPException(
            status_code=409,
            detail="Web search is not available for this answer.",
        )
    if conversation["exchanges"][-1]["id"] != exchange_id:
        raise HTTPException(
            status_code=409,
            detail="Only the latest eligible answer can search the web.",
        )
    history = await run_in_threadpool(
        get_history_before_exchange,
        CONVERSATION_DB_PATH,
        conversation_id,
        exchange_id,
        MAX_HISTORY_EXCHANGES,
        user.uid,
    )
    try:
        result = await run_in_threadpool(
            search_web, exchange["question"], chat_history=history or [],
        )
        replaced = await run_in_threadpool(
            replace_latest_exchange_with_web_answer,
            CONVERSATION_DB_PATH,
            conversation_id,
            exchange_id,
            result["answer"],
            result.get("sources", []),
            result.get("timings", {}).get("total_s"),
            user.uid,
        )
        if not replaced:
            raise HTTPException(
                status_code=409,
                detail="Only the latest eligible answer can search the web.",
            )
        return {
            **result,
            "conversation_id": conversation_id,
            "exchange_id": exchange_id,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/conversations/{conversation_id}/exchanges/{exchange_id}/generate-image")
@_rate_limited(rates=("image",), concurrency=("interactive", "image"))
async def generate_image_for_exchange(
    conversation_id: str,
    exchange_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """Generate one image only after the structured answer offers the action."""
    from rag_engine import generate_image

    conversation = await run_in_threadpool(
        get_conversation, CONVERSATION_DB_PATH, conversation_id, user.uid
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    exchange = next(
        (item for item in conversation["exchanges"] if item["id"] == exchange_id),
        None,
    )
    if exchange is None:
        raise HTTPException(status_code=404, detail="Exchange not found.")
    if not exchange["image_generation_available"] or not exchange["image_prompt"]:
        raise HTTPException(
            status_code=409,
            detail="Image generation is not available for this answer.",
        )

    try:
        result = await run_in_threadpool(generate_image, exchange["image_prompt"])
        image_id = str(uuid4())
        destination = await run_in_threadpool(
            _save_generated_image, image_id, result["image_data"]
        )
        attached = await run_in_threadpool(
            attach_generated_image,
            CONVERSATION_DB_PATH,
            conversation_id,
            exchange_id,
            image_id,
            result["image_mime_type"],
            user.uid,
        )
        if not attached:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=409,
                detail="An image has already been generated for this answer.",
            )
        return {
            "conversation_id": conversation_id,
            "exchange_id": exchange_id,
            "generated_image_id": image_id,
            "generated_image_url": f"/generated-images/{image_id}",
            "generated_image_mime_type": result["image_mime_type"],
            "timings": result.get("timings", {}),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/generated-images/{image_id}", response_class=FileResponse)
async def generated_image(
    image_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> FileResponse:
    path = _generated_image_path(image_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Generated image not found.")
    metadata = await run_in_threadpool(
        get_generated_image_metadata, CONVERSATION_DB_PATH, image_id, user.uid
    )
    conversation_mime = (metadata or {}).get("generated_image_mime_type")
    if conversation_mime not in ALLOWED_PROMPT_IMAGE_TYPES:
        raise HTTPException(status_code=404, detail="Generated image not found.")
    return FileResponse(path, media_type=conversation_mime)


@app.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_conversation(
    conversation_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> None:
    conversation = await run_in_threadpool(
        get_conversation, CONVERSATION_DB_PATH, conversation_id, user.uid
    )
    deleted = await run_in_threadpool(
        delete_conversation, CONVERSATION_DB_PATH, conversation_id, user.uid
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    for exchange in (conversation or {}).get("exchanges", []):
        image_id = exchange.get("generated_image_id")
        if image_id:
            _generated_image_path(image_id).unlink(missing_ok=True)


@app.post("/index")
@_rate_limited(rates=("ingest",), concurrency=("ingest",))
async def index_file(
    request: IndexRequest,
    user: AuthenticatedUser = Depends(require_admin),
) -> dict:
    from indexer import index_document, is_document_indexed

    try:
        document_path = _resolve_data_document(
            request.filename, SHARED_CORPUS_OWNER_ID
        )
        tenant_root = _tenant_data_root(SHARED_CORPUS_OWNER_ID)
        source_name = (
            document_path.relative_to(tenant_root).as_posix()
            if tenant_root in document_path.parents
            else document_path.relative_to(Path(DATA_DIR).resolve()).as_posix()
        )
        if await run_in_threadpool(
            is_document_indexed,
            source_name,
            file_path=document_path,
            owner_id=SHARED_CORPUS_OWNER_ID,
        ):
            return {"source": source_name, "pages_with_text": 0,
                    "chunks_indexed": 0, "deduplicated": True}
        pages = await run_in_threadpool(_extract_document, document_path)
        chunks = await run_in_threadpool(
            index_document,
            pages,
            source_name,
            SOURCE_TYPES[document_path.suffix.lower()],
            file_path=document_path,
            owner_id=SHARED_CORPUS_OWNER_ID,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "source": source_name,
        "pages_with_text": len(pages),
        "chunks_indexed": chunks,
        "deduplicated": chunks == 0 and bool(pages),
    }


# ── Upload progress ──────────────────────────────────────────────────────
# One HTTP request can only answer once, at the end. To show "page 37 of 120"
# while /upload is still running, the browser makes up a job id, sends it with
# the upload, and polls GET /upload/progress/{job_id} on a second connection.
#
# The store is an in-memory dict, so it assumes ONE server process (the
# Dockerfile runs uvicorn without --workers). With several workers a poll could
# land on a process that never saw the job; that would need a shared store.
_upload_progress: dict[tuple[str, str], dict] = {}
_upload_progress_lock = threading.Lock()
_UPLOAD_JOB_ID = re.compile(r"[A-Za-z0-9-]{8,64}")


def _set_upload_progress(key: tuple[str, str], stage: str, done: int = 0, total: int = 0) -> None:
    # Called from threadpool threads; replace the whole entry under the lock.
    with _upload_progress_lock:
        _upload_progress[key] = {"stage": stage, "done": done, "total": total}


@app.get("/upload/progress/{job_id}")
async def upload_progress(
    job_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """Live stage and counts for an /upload that is still running.

    Deliberately NOT rate limited: sharing the ingest concurrency lease would
    make every poll fail as "busy" while its own upload holds the lease.
    """
    with _upload_progress_lock:
        progress = _upload_progress.get((user.uid, job_id))
    if progress is None:
        raise HTTPException(status_code=404, detail="No upload is running with this id.")
    return dict(progress)


@app.post("/upload", status_code=status.HTTP_201_CREATED)
@_rate_limited(rates=("ingest",), concurrency=("ingest",))
async def upload_document(
    file: UploadFile = File(...),
    relative_path: str | None = Form(default=None),
    job_id: str | None = Form(default=None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """Save and index a shared or private document, reusing stored copies.

    With S3 on, the file is read from a temporary folder (OCR needs a real file)
    and saved to S3 just before indexing. A crash in between then leaves an
    unused file, not a searchable document whose link is broken.

    With ``job_id``, live progress is readable at /upload/progress/{job_id}.
    """
    if job_id is not None and not _UPLOAD_JOB_ID.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid upload job id.")
    original_name = Path(file.filename or "").name
    if not original_name or original_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="A document filename is required.")
    extension = Path(original_name).suffix.lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, TXT, and Markdown files can be uploaded.",
        )
    if file.content_type not in ALLOWED_CONTENT_TYPES[extension]:
        raise HTTPException(
            status_code=400,
            detail=f"The uploaded file type does not match its {extension} extension.",
        )

    corpus_owner_id = _corpus_owner_id(user)
    path_parts = [original_name]
    if relative_path:
        if "\\" in relative_path:
            raise HTTPException(status_code=400, detail="Invalid document path.")
        path_parts = relative_path.split("/")
        if (
            any(part in {"", ".", ".."} for part in path_parts)
            or path_parts[-1] != original_name
        ):
            raise HTTPException(status_code=400, detail="Invalid document path.")

    source_name = "/".join(path_parts)
    store = get_document_store()
    workspace = None
    if store is None:
        data_root = _tenant_data_root(corpus_owner_id)
        data_root.mkdir(parents=True, exist_ok=True)
        destination = data_root.joinpath(*path_parts).resolve()
        if destination.parent != data_root and data_root not in destination.parents:
            raise HTTPException(status_code=400, detail="Invalid document filename.")
    else:
        try:
            storage_key = document_key(source_name, corpus_owner_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        workspace = tempfile.TemporaryDirectory(prefix="upload-")
        # Keep the real filename: the OCR cache is looked up by it.
        destination = Path(workspace.name).resolve() / original_name

    from indexer import index_document, is_document_indexed

    progress_key = (user.uid, job_id) if job_id else None

    def report_progress(stage: str, done: int, total: int) -> None:
        if progress_key is not None:
            _set_upload_progress(progress_key, stage, done, total)

    total = 0
    created_by_request = False
    saved_to_store = False
    used_existing_file = store is None and destination.exists()

    async def discard_upload() -> None:
        """Undo only what THIS request stored, never another upload's file."""
        if created_by_request:
            destination.unlink(missing_ok=True)
        if saved_to_store:
            try:
                await run_in_threadpool(store.delete, storage_key)
            except DocumentStorageError:
                # Keep the original error; an unused file is harmless.
                logger.error("Unused file left in storage: %r", source_name)

    report_progress("saving", 0, 0)
    try:
        if store is not None and await run_in_threadpool(store.exists, storage_key):
            await run_in_threadpool(store.download, storage_key, destination)
            used_existing_file = True
        if not used_existing_file:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as output:
                created_by_request = True
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="Document is larger than the 500 MB upload limit.",
                        )
                    output.write(chunk)

        if await run_in_threadpool(
            is_document_indexed,
            source_name,
            file_path=destination,
            owner_id=corpus_owner_id,
        ):
            raise HTTPException(
                status_code=409,
                detail=f"'{source_name}' is already indexed in the library.",
            )

        report_progress("reading", 0, 0)
        pages = await run_in_threadpool(
            _extract_document, destination, on_progress=report_progress,
        )
        if not pages:
            raise HTTPException(
                status_code=422,
                detail="No readable text could be extracted from this document.",
            )
        if store is not None and not used_existing_file:
            await run_in_threadpool(store.save, destination, storage_key)
            saved_to_store = True
        report_progress("embedding", 0, 0)
        chunks = await run_in_threadpool(
            index_document, pages, source_name, SOURCE_TYPES[extension],
            file_path=destination,
            owner_id=corpus_owner_id,
            on_progress=report_progress,
        )
        if saved_to_store and chunks == 0 and not await run_in_threadpool(
            _stored_document_in_use, storage_key, corpus_owner_id
        ):
            # Same text already indexed under another name: nothing links here.
            await discard_upload()
    except ValueError as exc:
        await discard_upload()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DocumentExistsError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Another upload has just stored '{source_name}'. Please try again.",
        ) from exc
    except RuntimeError as exc:
        await discard_upload()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        await discard_upload()
        raise
    finally:
        await file.close()
        if workspace is not None:
            workspace.cleanup()
        if progress_key is not None:
            with _upload_progress_lock:
                _upload_progress.pop(progress_key, None)

    return {
        "source": source_name,
        "pages_with_text": len(pages),
        "chunks_indexed": chunks,
        "deduplicated": chunks == 0,
        "used_existing_file": used_existing_file,
    }


@app.post("/index/youtube")
@_rate_limited(rates=("ingest",), concurrency=("ingest",))
async def index_youtube(
    request: YouTubeIndexRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    from youtube_ingester import ingest_youtube

    try:
        return await run_in_threadpool(
            ingest_youtube, request.url, _corpus_owner_id(user)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/index/folder")
@_rate_limited(rates=("ingest",), concurrency=("ingest",))
async def index_local_folder(
    request: FolderIndexRequest,
    user: AuthenticatedUser = Depends(require_admin),
) -> dict:
    """Index an allowlisted server-local folder without blocking the event loop."""
    try:
        folder_path = resolve_allowed_folder(
            request.folder_path, INDEX_FOLDER_ROOTS
        )
        return await run_in_threadpool(
            index_folder,
            folder_path,
            request.recursive,
            owner_id=SHARED_CORPUS_OWNER_ID,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
