"""YouTube video/playlist/channel metadata and transcript ingestion.

Media is never downloaded. yt-dlp resolves video/playlist/channel metadata and
youtube-transcript-api fetches timestamped captions without a YouTube API key.

Cloud servers are often blocked by YouTube. Transcripts therefore come from the
first source that works: the free youtube-transcript-api library, then
youtube-transcript.ai, then SerpApi (both quota-limited, each skipped when its
key is unset). When yt-dlp itself is blocked, single video URLs still work;
playlists and channels need YouTube access.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import unescape
import logging
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlparse

from config import (
    MIN_CHUNK_LENGTH,
    SERPAPI_YOUTUBE_KEY,
    TRANSCRIPT_API_TIMEOUT_S,
    YOUTUBE_CHUNK_MAX_CHARS,
    YOUTUBE_CHUNK_MAX_SECONDS,
    YOUTUBE_CHUNK_OVERLAP_SECONDS,
    YOUTUBE_CHUNK_TARGET_CHARS,
    YOUTUBE_CHUNK_TARGET_SECONDS,
    YOUTUBE_TRANSCRIPT_AI_API_KEY,
    YOUTUBE_TRANSCRIPTS_DIR,
)
from indexer import _content_hash, index_chunks, is_keyed_document_indexed


YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
PREFERRED_LANGUAGES = ("hi", "en")
CHANNEL_VIDEO_LIMIT = 50
YOUTUBE_RETRY_ATTEMPTS = 5
YOUTUBE_RETRY_BASE_DELAY_SECONDS = 30
_CHANNEL_PATH_PREFIXES = {"channel", "c", "user"}
_HTML_TAG = re.compile(r"<[^>]+>")
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_logger = logging.getLogger(__name__)

TRANSCRIPT_AI_URL = "https://youtube-transcript.ai/transcript/{video_id}.txt"
SERPAPI_URL = "https://serpapi.com/search"
# youtube-transcript-api errors meaning the video has no usable captions. The
# quota-limited services would fail the same way, so the chain stops instead of
# spending their quota.
_NO_TRANSCRIPT_ERRORS = {
    "transcriptsdisabled",
    "notranscriptfound",
    "videounavailable",
    "videounplayable",
    "invalidvideoid",
    "agerestricted",
}


class TranscriptServiceUnavailable(RuntimeError):
    """A transcript source cannot serve right now (blocked, quota, key); try the next."""


class NoTranscriptError(ValueError):
    """The video itself has no usable transcript; no other source will help."""


@dataclass(frozen=True)
class Snippet:
    """One timed caption in the shape the chunker reads from every source."""

    text: str
    start: float
    duration: float


@dataclass
class FetchedTranscript:
    snippets: list
    provider: str
    language: str
    language_code: str
    is_generated: bool | None = None
    title: str | None = None
    duration_seconds: float | None = None


@dataclass
class VideoResult:
    video_id: str
    title: str
    status: str
    chunks_indexed: int = 0
    reason: str | None = None


@dataclass(frozen=True)
class TranscriptChunkConfig:
    """Text and time constraints for transcript chunks."""

    target_chars: int = YOUTUBE_CHUNK_TARGET_CHARS
    max_chars: int = YOUTUBE_CHUNK_MAX_CHARS
    target_seconds: float = YOUTUBE_CHUNK_TARGET_SECONDS
    max_seconds: float = YOUTUBE_CHUNK_MAX_SECONDS
    overlap_seconds: float = YOUTUBE_CHUNK_OVERLAP_SECONDS

    def __post_init__(self) -> None:
        if self.target_chars <= 0 or self.target_seconds <= 0:
            raise ValueError("Transcript chunk targets must be positive.")
        if self.max_chars < self.target_chars:
            raise ValueError("Transcript max_chars must be >= target_chars.")
        if self.max_seconds < self.target_seconds:
            raise ValueError("Transcript max_seconds must be >= target_seconds.")
        if not 0 <= self.overlap_seconds < self.target_seconds:
            raise ValueError(
                "Transcript overlap_seconds must be non-negative and below "
                "target_seconds."
            )


def channel_videos_url(url: str) -> str | None:
    """Return the Videos-tab URL for a YouTube channel URL, else None."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS - {"youtu.be"}:
        return None
    path_parts = [part for part in parsed.path.split("/") if part]
    if path_parts and len(path_parts[0]) > 1 and path_parts[0].startswith("@"):
        channel_path = path_parts[:1]
    elif len(path_parts) >= 2 and path_parts[0] in _CHANNEL_PATH_PREFIXES:
        channel_path = path_parts[:2]
    else:
        return None
    # Any tab (/featured, /shorts, ...) maps to /videos: only regular uploads are indexed.
    return "https://www.youtube.com/" + "/".join(channel_path) + "/videos"


def _single_video_id(url: str) -> str | None:
    """Return the 11-character video ID of a single-video URL, else None."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    path_parts = [part for part in parsed.path.split("/") if part]
    candidate = None
    if host == "youtu.be" and path_parts:
        candidate = path_parts[0]
    elif host in YOUTUBE_HOSTS:
        if parsed.path.rstrip("/") == "/watch":
            candidate = (parse_qs(parsed.query).get("v") or [None])[0]
        elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "live"}:
            candidate = path_parts[1]
    return candidate if candidate and _VIDEO_ID.match(candidate) else None


def validate_youtube_url(url: str) -> str:
    """Return a normalized URL or raise for unsupported/malformed input."""
    url = url.strip()
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in YOUTUBE_HOSTS:
        raise ValueError("Provide a valid youtube.com or youtu.be video, playlist, or channel URL.")
    channel_url = channel_videos_url(url)
    if channel_url:
        return channel_url
    query = parse_qs(parsed.query)
    path_parts = [part for part in parsed.path.split("/") if part]
    is_short = host == "youtu.be" and bool(path_parts)
    is_watch = parsed.path.rstrip("/") == "/watch" and bool(query.get("v"))
    is_playlist = parsed.path.rstrip("/") == "/playlist" and bool(query.get("list"))
    is_short_form = len(path_parts) >= 2 and path_parts[0] in {"shorts", "live"}
    if not (is_short or is_watch or is_playlist or is_short_form):
        raise ValueError("Only YouTube video, playlist, and channel URLs are supported.")
    return url


def _language_match(code: str, preferred: str) -> bool:
    code = code.casefold()
    return code == preferred or code.startswith(f"{preferred}-")


def _select_transcript(transcript_list):
    """Manual before generated; within each kind prefer Hindi then English."""
    available = list(transcript_list)
    for generated in (False, True):
        candidates = [t for t in available if bool(t.is_generated) is generated]
        for preferred in PREFERRED_LANGUAGES:
            match = next(
                (t for t in candidates if _language_match(t.language_code, preferred)),
                None,
            )
            if match:
                return match
        if candidates:
            return candidates[0]
    raise NoTranscriptError("No transcript is available for this video.")


def _is_retryable_youtube_error(error: Exception) -> bool:
    """Retry YouTube rate limits and temporary HTTP 503 responses only."""
    error_name = type(error).__name__.casefold()
    if error_name in {"toomanyrequests", "ipblocked", "serviceunavailable"}:
        return True

    response = getattr(error, "response", None)
    status_code = getattr(error, "status_code", None) or getattr(
        response, "status_code", None
    )
    if status_code in {429, 503}:
        return True

    # youtube-transcript-api wraps HTTP errors in YouTubeRequestFailed and keeps
    # the status in its `reason` string rather than exposing a status attribute.
    reason = str(getattr(error, "reason", "") or error).casefold()
    return bool(
        re.search(r"\b429\b", reason)
        or "too many requests" in reason
        or re.search(r"\b503\b", reason)
        or "service unavailable" in reason
    )


def _retry_youtube_request(operation, *, context: str, attempts: int = YOUTUBE_RETRY_ATTEMPTS):
    """Retry transient YouTube request failures with bounded exponential waits."""
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if not _is_retryable_youtube_error(exc) or attempt == attempts:
                raise

            delay = YOUTUBE_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            _logger.warning(
                "%s failed with %s; retrying attempt %d/%d in %d seconds",
                context,
                type(exc).__name__,
                attempt + 1,
                YOUTUBE_RETRY_ATTEMPTS,
                delay,
            )
            time.sleep(delay)


# ── Transcript sources ────────────────────────────────────────────────

def _has_paid_fallback() -> bool:
    return bool(YOUTUBE_TRANSCRIPT_AI_API_KEY or SERPAPI_YOUTUBE_KEY)


def _fetch_with_library(video_id: str) -> FetchedTranscript:
    """Free source: youtube-transcript-api, which talks to YouTube directly."""
    from youtube_transcript_api import YouTubeTranscriptApi

    # With a fallback configured, a block should hand over at once rather than
    # wait through minutes of exponential retries against a blocked IP.
    attempts = 1 if _has_paid_fallback() else YOUTUBE_RETRY_ATTEMPTS
    try:
        transcript_api = YouTubeTranscriptApi()
        transcript_list = _retry_youtube_request(
            lambda: transcript_api.list(video_id),
            context=f"Listing captions for YouTube video {video_id}",
            attempts=attempts,
        )
        transcript = _select_transcript(transcript_list)
        fetched = _retry_youtube_request(
            transcript.fetch,
            context=f"Fetching captions for YouTube video {video_id}",
            attempts=attempts,
        )
    except NoTranscriptError:
        raise
    except Exception as exc:
        if type(exc).__name__.casefold() in _NO_TRANSCRIPT_ERRORS:
            raise NoTranscriptError(
                f"No transcript is available for this video ({type(exc).__name__})."
            ) from exc
        detail = " ".join(str(exc).split())[:200]
        raise TranscriptServiceUnavailable(f"{type(exc).__name__}: {detail}") from exc
    return FetchedTranscript(
        snippets=list(fetched),
        provider="youtube-transcript-api",
        language=transcript.language,
        language_code=transcript.language_code,
        is_generated=bool(transcript.is_generated),
    )


def _clock_seconds(text: str) -> float:
    """Convert "m:ss" or "h:mm:ss" to seconds."""
    seconds = 0
    for part in text.strip().split(":"):
        seconds = seconds * 60 + int(part)
    return float(seconds)


def _with_durations(starts_and_texts: list, total_seconds: float | None) -> list[Snippet]:
    """Give each timed paragraph a duration that runs until the next one starts."""
    snippets = []
    for index, (start, text) in enumerate(starts_and_texts):
        if index + 1 < len(starts_and_texts):
            end = starts_and_texts[index + 1][0]
        else:
            end = total_seconds if total_seconds and total_seconds > start else start + 1.0
        snippets.append(Snippet(text=text, start=start, duration=max(end - start, 0.0)))
    return snippets


_TRANSCRIPT_AI_LINE = re.compile(r"^\[(\d+(?::\d{1,2}){1,2})\]\s*(.*)$")


def _parse_transcript_ai(markdown: str) -> FetchedTranscript:
    """Parse youtube-transcript.ai's Markdown: a metadata header, then [m:ss] paragraphs."""
    title = None
    language_code = ""
    is_generated = None
    duration = None
    paragraphs: list[list] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        timed = _TRANSCRIPT_AI_LINE.match(line)
        if timed:
            paragraphs.append([_clock_seconds(timed.group(1)), timed.group(2).strip()])
        elif paragraphs:
            paragraphs[-1][1] = f"{paragraphs[-1][1]} {line}"  # wrapped paragraph
        elif line.startswith("# Transcript:"):
            title = line.split(":", 1)[1].strip() or None
        elif line.startswith("Language:"):
            # e.g. "Language: hi (auto-generated) · Duration: 3:27 · Words: 481"
            for field in line.split("·"):
                name, _, value = field.partition(":")
                name, value = name.strip().casefold(), value.strip()
                if name == "language":
                    language_code = value.split()[0] if value else ""
                    is_generated = "auto" in value.casefold()
                elif name == "duration":
                    try:
                        duration = _clock_seconds(value)
                    except ValueError:
                        duration = None
    if not paragraphs:
        raise TranscriptServiceUnavailable("youtube-transcript.ai returned no timed transcript text.")
    return FetchedTranscript(
        snippets=_with_durations(paragraphs, duration),
        provider="youtube-transcript.ai",
        language=language_code,
        language_code=language_code,
        is_generated=is_generated,
        title=title,
        duration_seconds=duration,
    )


def _fetch_with_transcript_ai(video_id: str) -> FetchedTranscript:
    """youtube-transcript.ai: 10 requests/day; every request counts, even repeats."""
    import requests

    if not YOUTUBE_TRANSCRIPT_AI_API_KEY:
        raise TranscriptServiceUnavailable("YOUTUBE_TRANSCRIPT_AI_API_KEY is not set.")
    try:
        response = requests.get(
            TRANSCRIPT_AI_URL.format(video_id=video_id),
            headers={"Authorization": f"Bearer {YOUTUBE_TRANSCRIPT_AI_API_KEY}"},
            timeout=TRANSCRIPT_API_TIMEOUT_S,
        )
    except requests.RequestException as exc:
        raise TranscriptServiceUnavailable(f"request failed ({type(exc).__name__}).") from exc

    remaining = response.headers.get("X-RateLimit-Remaining")
    if remaining is not None:
        _logger.info("youtube-transcript.ai requests left today: %s", remaining)
    if response.status_code == 401:
        raise TranscriptServiceUnavailable("the API key was rejected (HTTP 401).")
    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After", "unknown")
        raise TranscriptServiceUnavailable(
            f"daily quota is used up (HTTP 429; retry after {retry_after} s)."
        )
    if response.status_code != 200:
        raise TranscriptServiceUnavailable(f"returned HTTP {response.status_code}.")
    return _parse_transcript_ai(response.text)


def _fetch_with_serpapi(video_id: str) -> FetchedTranscript:
    """SerpApi youtube_video_transcript: 250 successful searches/month."""
    import requests

    if not SERPAPI_YOUTUBE_KEY:
        raise TranscriptServiceUnavailable("SERPAPI_YOUTUBE_KEY is not set.")
    try:
        response = requests.get(
            SERPAPI_URL,
            params={
                "engine": "youtube_video_transcript",
                "v": video_id,
                # If Hindi is missing, SerpApi returns the video's default track
                # in the same request, so preferring it costs nothing extra.
                "language_code": PREFERRED_LANGUAGES[0],
                "api_key": SERPAPI_YOUTUBE_KEY,
            },
            timeout=TRANSCRIPT_API_TIMEOUT_S,
        )
        data = response.json()
    except requests.RequestException as exc:
        # The key travels in the query string, so never echo the exception text:
        # it can contain the full request URL.
        raise TranscriptServiceUnavailable(f"request failed ({type(exc).__name__}).") from exc
    except ValueError as exc:
        raise TranscriptServiceUnavailable(
            f"returned a non-JSON response (HTTP {response.status_code})."
        ) from exc

    if response.status_code != 200 or data.get("error"):
        raise TranscriptServiceUnavailable(
            f"HTTP {response.status_code}: {data.get('error') or 'request failed'}"
        )

    parts = []
    for item in data.get("transcript") or []:
        text = str(item.get("snippet") or "").strip()
        if text and item.get("start_ms") is not None:
            parts.append([float(item["start_ms"]) / 1000.0, text])
    if not parts:
        raise TranscriptServiceUnavailable("SerpApi returned no transcript segments.")

    selected = next(
        (entry for entry in data.get("available_transcripts") or [] if entry.get("selected")),
        {},
    )
    language_code = str(selected.get("language_code") or "")
    track_type = selected.get("type")
    return FetchedTranscript(
        snippets=_with_durations(parts, None),
        provider="serpapi",
        language=language_code,
        language_code=language_code,
        is_generated=(track_type == "asr") if track_type else None,
    )


def _fetch_transcript(video_id: str) -> FetchedTranscript:
    """Return the first transcript a source can supply, cheapest source first."""
    sources = [("youtube-transcript-api", _fetch_with_library)]
    if YOUTUBE_TRANSCRIPT_AI_API_KEY:
        sources.append(("youtube-transcript.ai", _fetch_with_transcript_ai))
    if SERPAPI_YOUTUBE_KEY:
        sources.append(("SerpApi", _fetch_with_serpapi))

    failures = []
    for name, fetch in sources:
        try:
            return fetch(video_id)
        except TranscriptServiceUnavailable as exc:
            _logger.warning("Transcript source %s failed for %s: %s", name, video_id, exc)
            failures.append(f"{name}: {exc}")
    raise RuntimeError("Could not fetch a transcript. " + " | ".join(failures))


def _clean_snippet(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(_HTML_TAG.sub("", text))).strip()


def _timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _transcript_chunks(
    snippets,
    config: TranscriptChunkConfig | None = None,
    *,
    video_id: str | None = None,
) -> list[dict]:
    """Pack complete captions using both semantic text and temporal bounds."""
    config = config or TranscriptChunkConfig()
    units = []
    for snippet in snippets:
        text = _clean_snippet(snippet.text)
        if text:
            units.append({
                "text": text,
                "start": float(snippet.start),
                "end": float(snippet.start + snippet.duration),
            })

    chunks: list[dict] = []
    current: list[dict] = []

    def size(items: list[dict]) -> int:
        return sum(len(item["text"]) for item in items) + max(0, len(items) - 1)

    def duration(items: list[dict]) -> float:
        return items[-1]["end"] - items[0]["start"] if items else 0.0

    def overlap_from(items: list[dict]) -> list[dict]:
        overlap: list[dict] = []
        for previous in reversed(items[1:]):
            proposed = [previous, *overlap]
            if duration(proposed) > config.overlap_seconds:
                break
            overlap = proposed
        return overlap

    def flush() -> None:
        text = " ".join(item["text"] for item in current).strip()
        if len(text) >= MIN_CHUNK_LENGTH:
            chunk = {
                "text": text,
                "chunk_index": len(chunks),
                "content_hash": _content_hash(text),
                "start_seconds": round(current[0]["start"], 3),
                "end_seconds": round(current[-1]["end"], 3),
                "timestamp": _timestamp(current[0]["start"]),
                "extraction_method": "youtube_transcript",
            }
            if video_id:
                chunk["timestamp_url"] = (
                    f"https://www.youtube.com/watch?v={video_id}"
                    f"&t={max(0, int(current[0]['start']))}s"
                )
            chunks.append(chunk)

    for unit in units:
        proposed_chars = size(current) + len(unit["text"]) + (1 if current else 0)
        proposed_seconds = (
            unit["end"] - current[0]["start"] if current else unit["end"] - unit["start"]
        )
        reached_soft_target = current and (
            size(current) >= config.target_chars
            or duration(current) >= config.target_seconds
        )
        exceeds_hard_limit = current and (
            proposed_chars > config.max_chars
            or proposed_seconds > config.max_seconds
        )
        if reached_soft_target or exceeds_hard_limit:
            flush()
            current = overlap_from(current)
        current.append(unit)
    if current:
        flush()
    return chunks


def _transcript_quality(snippets, video_duration: float | None = None) -> dict:
    """Compute scalar diagnostics for deciding whether captions are usable."""
    cleaned = [_clean_snippet(snippet.text) for snippet in snippets]
    cleaned = [text for text in cleaned if text]
    combined = " ".join(cleaned)
    coverage_end = max(
        (float(snippet.start + snippet.duration) for snippet in snippets),
        default=0.0,
    )
    letters = [char for char in combined if char.isalpha()]
    devanagari = sum("\u0900" <= char <= "\u097f" for char in letters)
    latin = sum(("a" <= char.lower() <= "z") for char in letters)
    repeated = len(cleaned) - len({text.casefold() for text in cleaned})
    return {
        "transcript_snippet_count": len(cleaned),
        "transcript_word_count": len(combined.split()),
        "transcript_character_count": len(combined),
        "transcript_coverage_seconds": round(coverage_end, 3),
        "transcript_coverage_ratio": (
            round(min(coverage_end / video_duration, 1.0), 4)
            if video_duration
            else None
        ),
        "transcript_repeated_snippet_ratio": (
            round(repeated / len(cleaned), 4) if cleaned else 0.0
        ),
        "transcript_devanagari_letter_ratio": (
            round(devanagari / len(letters), 4) if letters else 0.0
        ),
        "transcript_latin_letter_ratio": (
            round(latin / len(letters), 4) if letters else 0.0
        ),
    }


def _source_name(title: str, video_id: str) -> str:
    return f"YouTube: {title} [{video_id}]"


_UNSAFE_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def _transcript_path(title: str, video_id: str) -> Path:
    """Readable, filesystem-safe name; the video ID keeps it unique."""
    safe_title = _UNSAFE_FILENAME.sub(" ", title)
    safe_title = re.sub(r"\s+", " ", safe_title).strip(" .")[:100].rstrip(" .")
    name = f"{safe_title} [{video_id}].txt" if safe_title and safe_title != video_id else f"{video_id}.txt"
    return Path(YOUTUBE_TRANSCRIPTS_DIR) / name


def _save_transcript_file(
    fetched: FetchedTranscript, *, title: str, video_id: str, source_url: str,
) -> Path:
    """Write the transcript as a readable .txt: a short header, then timed lines."""
    lines = [
        f"Title: {title}",
        f"Video: {source_url}",
        f"Transcript source: {fetched.provider}",
        f"Language: {fetched.language_code or 'unknown'}"
        + (" (auto-generated)" if fetched.is_generated else ""),
        "",
    ]
    for snippet in fetched.snippets:
        text = _clean_snippet(snippet.text)
        if text:
            lines.append(f"[{_timestamp(float(snippet.start))}] {text}")

    path = _transcript_path(title, video_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Drop an older file for this video saved under a previous title.
    older = [*path.parent.glob(f"*[[]{video_id}[]].txt"), path.parent / f"{video_id}.txt"]
    for old in older:
        if old != path and old.exists():
            old.unlink()
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _video_metadata(info: dict, playlist: dict | None) -> dict:
    video_id = str(info.get("id") or "")
    url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}"
    metadata = {
        "video_id": video_id,
        "video_title": info.get("title") or video_id,
        "channel_name": info.get("channel") or info.get("uploader") or "unknown",
        "channel_id": info.get("channel_id") or info.get("uploader_id"),
        "duration_seconds": info.get("duration"),
        "upload_date": info.get("upload_date"),
        "source_url": url,
    }
    if playlist:
        metadata.update({
            "playlist_id": playlist.get("id"),
            "playlist_title": playlist.get("title"),
            "playlist_index": info.get("playlist_index"),
            "playlist_url": playlist.get("webpage_url"),
        })
    return metadata


def _index_video(
    info: dict,
    playlist: dict | None = None,
    owner_id: str | None = None,
    *,
    refresh: bool = False,
) -> VideoResult:
    """Fetch, save, chunk and index one video.

    ``refresh`` re-fetches a video that is already indexed (for example to
    write its transcript file). Unchanged chunks keep their stored vectors, so
    a refresh with identical captions costs no embedding calls.
    """
    video_id = str(info.get("id") or "")
    title = str(info.get("title") or video_id or "Unknown video")
    if not video_id:
        raise ValueError("YouTube returned a video without an ID.")
    if not refresh and is_keyed_document_indexed(video_id, "youtube", owner_id):
        return VideoResult(video_id, title, "already_indexed")

    fetched = _fetch_transcript(video_id)
    chunks = _transcript_chunks(fetched.snippets, video_id=video_id)
    if not chunks:
        raise ValueError("The selected transcript did not contain usable text.")

    # Without yt-dlp the title is only the video ID; a transcript API may know better.
    if title == video_id and fetched.title:
        title = fetched.title
    duration = info.get("duration") or fetched.duration_seconds
    metadata = _video_metadata({**info, "title": title, "duration": duration}, playlist)
    # Saved before embedding, so the text can be checked even if indexing fails.
    saved = _save_transcript_file(
        fetched, title=title, video_id=video_id, source_url=metadata["source_url"],
    )
    _logger.info("Saved transcript to %s", saved)
    metadata.update({
        "transcript_provider": fetched.provider,
        "transcript_language": fetched.language,
        "transcript_language_code": fetched.language_code,
        "transcript_is_generated": fetched.is_generated,
        **_transcript_quality(fetched.snippets, duration),
    })
    count = index_chunks(
        chunks,
        _source_name(title, video_id),
        "youtube",
        document_key=video_id,
        source_metadata=metadata,
        owner_id=owner_id,
    )
    return VideoResult(video_id, title, "indexed", count)


def ingest_youtube(url: str, owner_id: str | None = None, *, refresh: bool = False) -> dict:
    """Index a YouTube video, playlist, or channel and return a structured report.

    ``refresh=True`` re-fetches videos that are already indexed instead of
    skipping them (see ``_index_video``).
    """
    from yt_dlp import YoutubeDL

    url = validate_youtube_url(url)
    is_channel = channel_videos_url(url) is not None
    options = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
        "ignoreerrors": True,
    }
    if is_channel:
        # The Videos tab lists newest first, so this keeps the latest uploads.
        options["playlist_items"] = f"1:{CHANNEL_VIDEO_LIMIT}"
    info = None
    lookup_error: Exception | None = None
    try:
        with YoutubeDL(options) as ydl:
            raw = _retry_youtube_request(
                lambda: ydl.extract_info(url, download=False),
                context="Retrieving YouTube source metadata",
            )
            info = ydl.sanitize_info(raw) if raw else None
    except Exception as exc:  # usually YouTube blocking a cloud server's IP
        lookup_error = exc
    if not info:
        # A single video needs only its ID: the transcript sources do the rest.
        # Playlists and channels cannot be listed without YouTube access.
        video_id = _single_video_id(url)
        if not video_id:
            raise ValueError(
                "YouTube metadata could not be retrieved for this URL. If this "
                "server is blocked by YouTube, playlists and channels cannot be "
                "listed; add their videos one at a time instead."
            ) from lookup_error
        _logger.warning(
            "yt-dlp could not read %s (%s); indexing it as a single video by ID.",
            url,
            type(lookup_error).__name__ if lookup_error else "no metadata",
        )
        info = {
            "id": video_id,
            "title": video_id,
            "webpage_url": f"https://www.youtube.com/watch?v={video_id}",
        }

    is_playlist = info.get("_type") in {"playlist", "multi_video"}
    entries = list(info.get("entries") or []) if is_playlist else [info]
    if not entries:
        raise ValueError("The playlist contains no accessible videos.")

    results: list[VideoResult] = []
    for entry in entries:
        if not entry:
            results.append(VideoResult("unknown", "Unavailable video", "skipped", reason="Unavailable or private"))
            continue
        try:
            results.append(
                _index_video(
                    entry, info if is_playlist else None, owner_id=owner_id, refresh=refresh,
                )
            )
        except Exception as exc:
            results.append(VideoResult(
                str(entry.get("id") or "unknown"),
                str(entry.get("title") or "Unknown video"),
                "skipped",
                reason=str(exc),
            ))

    indexed = [result for result in results if result.status == "indexed"]
    skipped = [result for result in results if result.status == "skipped"]
    already = [result for result in results if result.status == "already_indexed"]
    if not indexed and not already:
        reasons = "; ".join(result.reason or "unknown error" for result in skipped[:3])
        raise RuntimeError(f"No videos were indexed. {reasons}")
    return {
        "source_type": "channel" if is_channel else ("playlist" if is_playlist else "video"),
        "playlist_id": info.get("id") if is_playlist else None,
        "playlist_title": info.get("title") if is_playlist else None,
        "videos_total": len(results),
        "videos_indexed": len(indexed),
        "videos_already_indexed": len(already),
        "videos_skipped": len(skipped),
        "chunks_indexed": sum(result.chunks_indexed for result in indexed),
        "results": [result.__dict__ for result in results],
    }
