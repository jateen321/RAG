"""Match machine-readable answer citations to validated source metadata."""

from __future__ import annotations

import re


_INLINE_CITATION = re.compile(
    r"(?:⟦([^⟦⟧\n]+)⟧|\[\[([^\[\]\n]+)\]\]|\[([^\[\]\n]+)\])"
)
_CITATION_CONTENT = re.compile(
    r"^(.+),\s*(?:(?:(?:Page|पृष्ठ|पेज)\s+(\d+)"
    r"(?:\s*/\s*(?:Page|पृष्ठ|पेज)\s+\2)?|Document section\s+(\d+))"
    r"|Timestamp\s+(\d{1,2}:\d{2}(?::\d{2})?)|(Web))$",
    re.IGNORECASE,
)


# A numbered citation as the prompt asks for it: "⟦3⟧". Gemini also combines
# numbers despite the rule ("⟦1, 3⟧", "⟦2-4⟧"), so lists and ranges are read too.
_NUMBERED_CITATION = re.compile(r"⟦\s*(\d+(?:\s*(?:,|-|–)\s*\d+)*)\s*⟧")
# Markers side by side, separated by spaces only.
_CITATION_RUN = re.compile(r"⟦[^⟦⟧\n]+⟧(?:[ \t]*⟦[^⟦⟧\n]+⟧)+")
_NUMBER_PART = re.compile(r"(\d+)(?:\s*(?:-|–)\s*(\d+))?")


def _canonical_citation(source: dict) -> str:
    """Return the self-describing "⟦source, locator⟧" form for one passage.

    It must round-trip through ``_matches`` here and ``citedSources`` in the
    frontend, so it uses their "name, locator" comma form, not the " · "
    separator of the prompt's passage labels.
    """
    name = source.get("source")
    if source.get("source_type") == "youtube":
        locator = f"Timestamp {source.get('timestamp') or '0:00'}"
    elif source.get("source_type") in {"text", "markdown"}:
        locator = f"Document section {source.get('page')}"
    else:
        locator = f"Page {source.get('page')}"
    return f"⟦{name}, {locator}⟧"


def resolve_numbered_citations(
    answer: str, sources: list[dict],
) -> tuple[str, list[dict]]:
    """Rewrite "⟦n⟧" citations into "⟦source, locator⟧" for passage n.

    Returns the rewritten answer and the cited passages in citation order. The
    label alone cannot tell two chunks of one page apart (60% of indexed book
    pages hold several), so the caller needs this list to keep exactly the cited
    ones. Neighbouring markers that become the same label are merged into one.

    A passage number only means something next to the list the prompt numbered,
    and that list is filtered and reordered after generation. Rewriting at once,
    while ``sources`` is still in prompt order, stores citations that stay
    correct on reload and when the answer is sent back as conversation history.
    A number outside 1..len(sources) stays visible as written, so an invented
    citation is never shown as verified evidence.
    """
    cited: dict[int, None] = {}

    def rewrite(token: re.Match) -> str:
        markers = []
        for part in _NUMBER_PART.finditer(token.group(1)):
            start = int(part.group(1))
            end = int(part.group(2) or start)
            numbers = range(start, end + 1) if start <= end <= len(sources) else [start, end]
            for number in dict.fromkeys(numbers):
                if 1 <= number <= len(sources):
                    cited[number - 1] = None
                    markers.append(_canonical_citation(sources[number - 1]))
                else:
                    markers.append(f"⟦{number}⟧")
        return " ".join(markers)

    text = _NUMBERED_CITATION.sub(rewrite, answer or "")
    text = _CITATION_RUN.sub(
        lambda run: " ".join(dict.fromkeys(re.findall(r"⟦[^⟦⟧\n]+⟧", run.group()))),
        text,
    )
    return text, [sources[i] for i in cited]


def _normalized_name(value: object) -> str:
    return str(value or "").strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _source_key(source: dict) -> tuple:
    chunk_id = source.get("chunk_id")
    if chunk_id:
        return ("chunk", chunk_id)
    return (
        "location",
        _normalized_name(source.get("source")),
        source.get("page"),
        source.get("timestamp"),
        source.get("source_url"),
    )


def _matches(content: str, source: dict) -> bool:
    match = _CITATION_CONTENT.fullmatch(content.strip())
    if not match:
        return False
    cited_name = _normalized_name(match.group(1))
    source_names = {
        _normalized_name(source.get(field))
        for field in ("source", "video_title", "citation_label")
        if source.get(field)
    }
    if cited_name not in source_names:
        return False

    cited_page = match.group(2) or match.group(3)
    cited_timestamp = match.group(4)
    cited_web = bool(match.group(5))
    if cited_web:
        return source.get("source_type") == "web"
    if cited_timestamp:
        return source.get("timestamp") == cited_timestamp
    try:
        return int(cited_page) == int(source.get("page"))
    except (TypeError, ValueError):
        return False


def align_answer_sources(
    answer: str,
    current_sources: list[dict] | None,
    historical_sources: list[dict] | None = None,
) -> list[dict]:
    """Return validated sources in citation order.

    Current retrieval results take precedence when both current and historical
    metadata describe the same citation. Every current source on a cited page is
    kept, because an answer can cite two chunks of one page; historical sources
    were not chosen for this answer, so only the first match is taken. If no
    citation can be matched, retain the current results so an uncited answer
    still has supporting evidence.
    """
    current = list(current_sources or [])
    historical = list(historical_sources or [])
    aligned = []
    seen = set()
    for token in _INLINE_CITATION.finditer(answer or ""):
        content = next(group for group in token.groups() if group is not None)
        matches = [source for source in current if _matches(content, source)]
        if not matches:
            matches = [source for source in historical if _matches(content, source)][:1]
        for source in matches:
            key = _source_key(source)
            if key not in seen:
                aligned.append(source)
                seen.add(key)
    return aligned or current
