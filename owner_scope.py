"""Which corpus owners a request may read, as Chroma filters and checks.

Write paths (indexing, de-duplication, deletion) always name exactly one owner.
Read paths may name several: a signed-in user reads the shared corpus plus
their own uploads. ``None`` means "no owner filter" and is only used by the
local command-line tools.
"""

from __future__ import annotations

from collections.abc import Iterable

OwnerScope = str | Iterable[str] | None


def owner_ids(scope: OwnerScope) -> tuple[str, ...] | None:
    """Normalize a scope to a de-duplicated tuple, or None for unfiltered."""
    if scope is None:
        return None
    if isinstance(scope, str):
        return (scope,)
    ids = tuple(dict.fromkeys(scope))
    if not ids:
        # An empty list would silently match nothing; that is always a bug.
        raise ValueError("An owner scope must name at least one owner.")
    return ids


def owner_where(scope: OwnerScope) -> dict | None:
    """Return the Chroma ``where`` clause for a scope, or None for unfiltered."""
    ids = owner_ids(scope)
    if ids is None:
        return None
    if len(ids) == 1:
        return {"owner_id": ids[0]}
    return {"owner_id": {"$in": list(ids)}}


def owner_allowed(scope: OwnerScope, owner_id: str | None) -> bool:
    """True when a row owned by ``owner_id`` is visible within ``scope``."""
    ids = owner_ids(scope)
    return ids is None or owner_id in ids
