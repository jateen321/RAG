"""Keep original documents (PDF, TXT, Markdown) in a private S3 bucket.

Without DOCUMENTS_BUCKET the app keeps using the local ``data/`` folder, so
development and tests need no AWS account. This module never decides who may
read a document: callers must check that before asking for a link.
"""

import hashlib
import logging
import shutil
import unicodedata
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath

from config import (
    AWS_REGION,
    DOCUMENT_URL_TTL_S,
    DOCUMENTS_BUCKET,
    SHARED_CORPUS_OWNER_ID,
)

logger = logging.getLogger(__name__)

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}
_MAX_KEY_BYTES = 1024  # S3's own limit; a Devanagari letter takes 3 bytes


class DocumentExistsError(Exception):
    """A different upload already holds this name; it is never overwritten."""


class DocumentStorageError(RuntimeError):
    """S3 could not be used. The message is safe to show; the cause is logged."""


@contextmanager
def _s3_errors(action: str):
    """Turn AWS errors, which can name the bucket and role, into a plain one."""
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        yield
    except (BotoCoreError, ClientError) as exc:
        logger.exception("S3 %s failed", action)
        raise DocumentStorageError(
            "Document storage is unavailable. Please try again."
        ) from exc


def document_key(source_name: str, owner_id: str) -> str:
    """Return the S3 key for one owner's document.

    Shared and private files have separate prefixes, and the owner is hashed as
    in ``tenant_data_root``. ``X`` and ``data/X`` name the same file there, so
    they share a key here too.
    """
    if not owner_id:
        raise ValueError("A document owner is required.")
    parts = source_name.split("/")
    if parts[0] == "data":
        parts = parts[1:]
    if (
        not parts
        or any(part in {"", ".", ".."} for part in parts)
        or "\\" in source_name
        # Not str.isprintable(): it also rejects the joiners inside Hindi words.
        or any(unicodedata.category(char) == "Cc" for char in source_name)
    ):
        raise ValueError("Invalid document path.")
    if PurePosixPath(parts[-1]).suffix.lower() not in CONTENT_TYPES:
        raise ValueError("Only PDF, TXT, and Markdown files can be stored.")

    if owner_id == SHARED_CORPUS_OWNER_ID:
        prefix = "shared"
    else:
        prefix = "users/" + hashlib.sha256(owner_id.encode("utf-8")).hexdigest()
    key = "/".join([prefix, *parts])
    if len(key.encode("utf-8")) > _MAX_KEY_BYTES:
        raise ValueError("The document path is too long.")
    return key


class S3DocumentStore:
    """Save, link to, and delete documents in one bucket."""

    def __init__(self, bucket: str, client) -> None:
        self.bucket = bucket
        self._client = client

    def save(self, path: Path, key: str) -> None:
        """Upload a local file, refusing to replace one already stored."""
        from botocore.exceptions import ClientError

        with Path(path).open("rb") as body, _s3_errors("save"):
            try:
                self._client.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=body,
                    ContentType=CONTENT_TYPES[PurePosixPath(key).suffix.lower()],
                    # S3 itself checks this, so two uploads at the same moment
                    # cannot both pass, as they could with exists() then save().
                    IfNoneMatch="*",
                )
            except ClientError as exc:
                if _status(exc) in {409, 412}:
                    raise DocumentExistsError(key) from exc
                raise

    def exists(self, key: str) -> bool:
        """Signing a link never contacts S3, so check before handing one out."""
        from botocore.exceptions import ClientError

        with _s3_errors("lookup"):
            try:
                self._client.head_object(Bucket=self.bucket, Key=key)
            except ClientError as exc:
                # Only 404 means missing. A 403 is a permission mistake and must
                # not look like "document not found".
                if _status(exc) == 404:
                    return False
                raise
        return True

    def download(self, key: str, path: Path) -> None:
        """Copy a stored document to a new local file."""
        with _s3_errors("download"), Path(path).open("xb") as output:
            response = self._client.get_object(Bucket=self.bucket, Key=key)
            shutil.copyfileobj(response["Body"], output, 1024 * 1024)

    def temporary_url(self, key: str) -> str:
        """Return a link to this one file. Anyone holding it can read the file
        until it expires, so the caller must have checked access first."""
        with _s3_errors("link"):
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=DOCUMENT_URL_TTL_S,
            )

    def delete(self, key: str) -> None:
        """Delete a document; one that is already gone is not an error."""
        with _s3_errors("delete"):
            self._client.delete_object(Bucket=self.bucket, Key=key)


def _status(exc) -> int | None:
    return exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")


@lru_cache(maxsize=1)
def get_document_store() -> S3DocumentStore | None:
    """Return the configured store, or None when documents stay on local disk."""
    if not DOCUMENTS_BUCKET:
        return None
    import boto3
    from botocore.config import Config

    # No keys here: boto3 finds the server's IAM role, or `aws login` on a Mac.
    client = boto3.client(
        "s3",
        region_name=AWS_REGION,
        # Links must name the bucket's region. The global address can redirect,
        # and a redirect to another host breaks the signature.
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )
    return S3DocumentStore(DOCUMENTS_BUCKET, client)
