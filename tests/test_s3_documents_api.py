"""Upload, open and delete with S3 on. The bucket is a dictionary: no AWS calls."""

import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
import auth
from document_storage import DocumentExistsError, DocumentStorageError, document_key

SHARED = api.SHARED_CORPUS_OWNER_ID
USER = auth.AuthenticatedUser(uid="user-a", email="a@example.com", is_admin=False)
OTHER = auth.AuthenticatedUser(uid="user-b", email="b@example.com", is_admin=False)
ADMIN = auth.AuthenticatedUser(uid="admin", email="c@example.com", is_admin=True)
PAGES = [{"page": 1, "text": "Study notes", "method": "text"}]


class FakeStore:
    def __init__(self):
        self.files, self.broken = {}, set()

    def _use(self, action):
        if action in self.broken:
            raise DocumentStorageError("Document storage is unavailable. Please try again.")

    def save(self, path, key):
        self._use("save")
        if key in self.files:
            raise DocumentExistsError(key)
        self.files[key] = Path(path).read_bytes()

    def exists(self, key):
        self._use("exists")
        return key in self.files

    def download(self, key, path):
        self._use("download")
        Path(path).write_bytes(self.files[key])

    def temporary_url(self, key):
        return f"https://bucket.example/{key}?signature=x"

    def delete(self, key):
        self._use("delete")
        self.files.pop(key, None)


class AllowAllLimiter:
    @asynccontextmanager
    async def admit(self, identity, *, rates=(), concurrency=()):
        yield


class S3ApiTestCase(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        data_dir = tempfile.TemporaryDirectory()
        self.addCleanup(data_dir.cleanup)
        self.data_dir = Path(data_dir.name)
        for patcher in (
            patch.object(api, "get_document_store", return_value=self.store),
            patch.object(api, "get_rate_limiter", return_value=AllowAllLimiter()),
            patch.object(api, "DATA_DIR", data_dir.name),
            patch.object(api, "FIREBASE_PROJECT_ID", "test-project"),
            patch.object(auth, "FIREBASE_PROJECT_ID", "test-project"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(api.app.dependency_overrides.clear)
        self.client = TestClient(api.app, follow_redirects=False, raise_server_exceptions=False)
        self.sign_in(USER)

    def sign_in(self, user):
        api.app.dependency_overrides[auth.get_current_user] = lambda: user
        api.app.dependency_overrides[auth.get_optional_user] = lambda: user


class UploadTests(S3ApiTestCase):
    def upload(self, *, name="notes.txt", content=b"Study notes", extract=None, index=None,
               indexed=False, in_library=(), **data):
        self.seen = {}

        def fake_extract(path, on_progress=None):
            self.seen.update(path=path, content=path.read_bytes(), stored_early=bool(self.store.files))
            if extract is not None:
                return extract()
            return PAGES

        def fake_index(pages, source, source_type, **kwargs):
            self.seen.update(source=source, stored_before_index=dict(self.store.files),
                             file_readable=kwargs["file_path"].is_file())
            return index() if index is not None else 2

        stats = {"documents": [{"source": source} for source in in_library]}
        with (
            patch.object(api, "_extract_document", side_effect=fake_extract),
            patch("indexer.is_document_indexed", return_value=indexed),
            patch("indexer.index_document", side_effect=fake_index),
            patch("indexer.get_stats", return_value=stats),
        ):
            response = self.client.post(
                "/upload", files={"file": (name, content, "text/plain")}, data=data)
        if "path" in self.seen:
            self.assertFalse(self.seen["path"].parent.exists(), "temporary folder left behind")
        self.assertEqual(list(self.data_dir.rglob("*")), [], "written to local data/")
        return response

    def test_file_is_stored_privately_before_indexing(self):
        response = self.upload(relative_path="हिंदी/notes.txt")
        key = document_key("हिंदी/notes.txt", USER.uid)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.store.files, {key: b"Study notes"})
        self.assertIn(key, self.seen["stored_before_index"])
        self.assertFalse(self.seen["stored_early"])
        self.assertTrue(self.seen["file_readable"])
        self.assertEqual(self.seen["path"].name, "notes.txt")  # the OCR cache needs this
        self.assertFalse(response.json()["used_existing_file"])

    def test_admin_upload_goes_to_the_shared_library(self):
        self.sign_in(ADMIN)
        self.assertEqual(self.upload().status_code, 201)
        self.assertEqual(list(self.store.files), ["shared/notes.txt"])

    def test_failed_indexing_removes_the_stored_file(self):
        def fail():
            raise RuntimeError("embedding quota")
        self.assertEqual(self.upload(index=fail).status_code, 503)
        self.assertEqual(self.store.files, {})

    def test_unreadable_document_is_never_stored(self):
        self.assertEqual(self.upload(extract=lambda: []).status_code, 422)
        self.assertEqual(self.store.files, {})

    def test_stored_file_is_reused_and_survives_a_failure(self):
        key = document_key("notes.txt", USER.uid)
        self.store.files[key] = b"original"

        def fail():
            raise RuntimeError("embedding quota")
        self.assertEqual(self.upload(content=b"new", index=fail).status_code, 503)
        self.assertEqual(self.seen["content"], b"original")
        self.assertEqual(self.store.files, {key: b"original"})
        self.assertTrue(self.upload(content=b"new").json()["used_existing_file"])

    def test_losing_a_race_keeps_the_other_uploads_file(self):
        key = document_key("notes.txt", USER.uid)

        def other_upload_wins():
            self.store.files[key] = b"theirs"
            return PAGES
        self.assertEqual(self.upload(extract=other_upload_wins).status_code, 409)
        self.assertEqual(self.store.files, {key: b"theirs"})
        self.assertNotIn("source", self.seen)  # never indexed

    def test_duplicate_text_leaves_no_unused_file(self):
        self.assertEqual(self.upload(index=lambda: 0).status_code, 201)
        self.assertEqual(self.store.files, {})

    def test_reuploading_a_missing_file_repairs_its_link(self):
        self.upload(index=lambda: 0, in_library=["data/notes.txt"])
        self.assertEqual(list(self.store.files), [document_key("notes.txt", USER.uid)])

    def test_already_indexed_is_refused_and_not_stored(self):
        self.assertEqual(self.upload(indexed=True).status_code, 409)
        self.assertEqual(self.store.files, {})

    def test_storage_outage_is_a_503_and_nothing_is_indexed(self):
        self.store.broken = {"save"}
        response = self.upload()
        self.assertEqual(response.status_code, 503)
        self.assertIn("storage is unavailable", response.json()["detail"])
        self.assertNotIn("source", self.seen)


class OpenTests(S3ApiTestCase):
    def test_own_file_redirects_to_a_temporary_link(self):
        key = document_key("a b/notes.txt", USER.uid)
        self.store.files[key] = b"mine"
        response = self.client.get("/documents/a%20b/notes.txt")
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertTrue(response.headers["location"].startswith("https://bucket.example/users/"))

    def test_another_user_or_guest_gets_404(self):
        self.store.files[document_key("notes.txt", USER.uid)] = b"mine"
        private = document_key("notes.txt", USER.uid)
        for user in (OTHER, ADMIN, None):
            self.sign_in(user)
            for path in ("notes.txt", private, f"data/{private}"):
                with self.subTest(user=user, path=path[:12]):
                    self.assertEqual(self.client.get(f"/documents/{path}").status_code, 404)

    def test_guest_opens_a_shared_file(self):
        self.store.files["shared/book.pdf"] = b"%PDF"
        self.sign_in(None)
        for name in ("book.pdf", "data/book.pdf"):
            response = self.client.get(f"/documents/{name}")
            self.assertEqual(response.headers["location"], "https://bucket.example/shared/book.pdf?signature=x")

    def test_own_file_wins_over_a_shared_one(self):
        key = document_key("notes.txt", USER.uid)
        self.store.files.update({key: b"mine", "shared/notes.txt": b"shared"})
        self.assertIn(key, self.client.get("/documents/notes.txt").headers["location"])

    def test_file_only_on_local_disk_still_opens(self):
        (self.data_dir / "book.txt").write_text("local")
        self.assertEqual(self.client.get("/documents/book.txt").text, "local")

    def test_storage_outage_is_not_reported_as_missing(self):
        self.store.broken = {"exists"}
        self.assertEqual(self.client.get("/documents/notes.txt").status_code, 503)


class DeleteTests(S3ApiTestCase):
    def delete(self, remaining=()):
        stats = {"documents": [{"source": source} for source in remaining]}
        with patch("indexer.remove_document", return_value=3), patch("indexer.get_stats", return_value=stats):
            return self.client.delete("/documents/notes.txt")

    def test_private_file_is_removed_and_others_are_kept(self):
        mine, theirs = (document_key("notes.txt", uid) for uid in (USER.uid, OTHER.uid))
        self.store.files.update({mine: b"1", theirs: b"2", "shared/notes.txt": b"3"})
        self.assertTrue(self.delete().json()["file_removed"])
        self.assertEqual(set(self.store.files), {theirs, "shared/notes.txt"})

    def test_file_used_by_another_name_is_kept(self):
        self.store.files[document_key("notes.txt", USER.uid)] = b"1"
        self.assertFalse(self.delete(remaining=["data/notes.txt"]).json()["file_removed"])
        self.assertEqual(len(self.store.files), 1)

    def test_shared_file_is_kept(self):
        self.sign_in(ADMIN)
        self.store.files["shared/notes.txt"] = b"3"
        self.assertFalse(self.delete().json()["file_removed"])
        self.assertIn("shared/notes.txt", self.store.files)

    def test_user_is_told_when_the_file_could_not_be_deleted(self):
        self.store.files[document_key("notes.txt", USER.uid)] = b"1"
        self.store.broken = {"delete"}
        with self.assertLogs("api", "ERROR"):
            response = self.delete()
        self.assertEqual(response.status_code, 503)
        self.assertIn("could not be deleted", response.json()["detail"])


class TestSafety(unittest.TestCase):
    def test_tests_never_use_a_real_bucket(self):
        import config
        self.assertEqual(config.DOCUMENTS_BUCKET, "")


if __name__ == "__main__":
    unittest.main()
