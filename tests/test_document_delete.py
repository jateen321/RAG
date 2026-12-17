"""DELETE /documents/{source}: who may delete what, and what happens to files."""

import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import api
import auth
import indexer

USER = auth.AuthenticatedUser(uid="ordinary-user", email="u@example.com", is_admin=False)
ADMIN = auth.AuthenticatedUser(uid="admin-user", email="a@example.com", is_admin=True)


class AllowAllLimiter:
    @asynccontextmanager
    async def admit(self, identity, *, rates=(), concurrency=()):
        yield


class DeleteDocumentRouteTests(unittest.TestCase):
    def setUp(self):
        limiter = patch.object(api, "get_rate_limiter", return_value=AllowAllLimiter())
        limiter.start()
        self.addCleanup(limiter.stop)

    def tearDown(self):
        api.app.dependency_overrides.clear()

    def _as(self, user):
        api.app.dependency_overrides[auth.get_current_user] = lambda: user
        api.app.dependency_overrides[auth.get_optional_user] = lambda: user

    def test_guest_cannot_delete(self):
        with patch("indexer.remove_document") as remove:
            response = TestClient(api.app).delete("/documents/CIL.pdf")
        self.assertEqual(response.status_code, 401)
        remove.assert_not_called()

    def test_user_deletes_only_from_their_own_corpus(self):
        self._as(USER)
        with (
            patch("indexer.remove_document", return_value=3) as remove,
            patch.object(api, "_remove_private_upload", return_value=False),
        ):
            response = TestClient(api.app).delete("/documents/notes.txt")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["chunks_removed"], 3)
        remove.assert_called_once_with("notes.txt", "ordinary-user")

    def test_user_cannot_reach_a_shared_document(self):
        # In the user's own scope the shared book does not exist: 404, and the
        # shared corpus (or an unfiltered None scope) is never asked.
        self._as(USER)
        with patch("indexer.remove_document", return_value=0) as remove:
            response = TestClient(api.app).delete("/documents/CIL.pdf")
        self.assertEqual(response.status_code, 404)
        remove.assert_called_once_with("CIL.pdf", "ordinary-user")

    def test_admin_delete_targets_shared_corpus_and_keeps_the_file(self):
        self._as(ADMIN)
        with tempfile.TemporaryDirectory() as data_dir:
            shared_file = Path(data_dir) / "CIL.pdf"
            shared_file.write_bytes(b"%PDF-1.4")
            with (
                patch.object(api, "DATA_DIR", data_dir),
                patch("indexer.remove_document", return_value=64) as remove,
            ):
                # "CIL.pdf" and "data/CIL.pdf" resolve to this one file.
                response = TestClient(api.app).delete("/documents/CIL.pdf")
            self.assertTrue(shared_file.exists())
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["file_removed"])
        remove.assert_called_once_with("CIL.pdf", api.SHARED_CORPUS_OWNER_ID)


class PrivateUploadFileTests(unittest.TestCase):
    def _private_file(self, data_dir: str) -> Path:
        path = api._tenant_data_root(USER.uid) / "notes.txt"
        path.parent.mkdir(parents=True)
        path.write_text("private")
        return path

    def test_unused_private_file_is_removed(self):
        with tempfile.TemporaryDirectory() as data_dir, \
                patch.object(api, "DATA_DIR", data_dir), \
                patch.object(api, "FIREBASE_PROJECT_ID", "test-project"):
            path = self._private_file(data_dir)
            with patch("indexer.get_stats", return_value={"documents": []}):
                self.assertTrue(api._remove_private_upload("notes.txt", USER.uid))
            self.assertFalse(path.exists())

    def test_file_still_used_by_another_indexed_name_is_kept(self):
        with tempfile.TemporaryDirectory() as data_dir, \
                patch.object(api, "DATA_DIR", data_dir), \
                patch.object(api, "FIREBASE_PROJECT_ID", "test-project"):
            path = self._private_file(data_dir)
            remaining = {"documents": [{"source": "data/notes.txt"}]}
            with patch("indexer.get_stats", return_value=remaining):
                self.assertFalse(api._remove_private_upload("notes.txt", USER.uid))
            self.assertTrue(path.exists())

    def test_without_per_user_folders_no_file_is_touched(self):
        with tempfile.TemporaryDirectory() as data_dir, \
                patch.object(api, "DATA_DIR", data_dir), \
                patch.object(api, "FIREBASE_PROJECT_ID", None):
            path = Path(data_dir) / "notes.txt"
            path.write_text("shared")
            self.assertFalse(api._remove_private_upload("notes.txt", USER.uid))
            self.assertTrue(path.exists())


class HealthDeletableFlagTests(unittest.TestCase):
    STATS = {"total_chunks": 2, "documents": [
        {"source": "CIL.pdf", "chunks": 1, "owner_ids": [api.SHARED_CORPUS_OWNER_ID]},
        {"source": "notes.txt", "chunks": 1, "owner_ids": ["ordinary-user"]},
    ]}

    def tearDown(self):
        api.app.dependency_overrides.clear()

    def _health(self, user):
        api.app.dependency_overrides[auth.get_optional_user] = lambda: user
        stats = {**self.STATS, "documents": [dict(d) for d in self.STATS["documents"]]}
        with patch("indexer.get_stats", return_value=stats):
            return TestClient(api.app).get("/health").json()["documents"]

    def test_user_may_delete_only_own_uploads_and_never_sees_owner_ids(self):
        docs = self._health(USER)
        self.assertEqual([d["deletable"] for d in docs], [False, True])
        self.assertTrue(all("owner_ids" not in d for d in docs))

    def test_admin_may_delete_shared_documents(self):
        self.assertEqual([d["deletable"] for d in self._health(ADMIN)], [True, False])

    def test_guest_may_delete_nothing(self):
        self.assertEqual([d["deletable"] for d in self._health(None)], [False, False])


class RemoveDocumentOwnerFilterTests(unittest.TestCase):
    def test_delete_is_filtered_by_owner_not_only_document_id(self):
        collection = Mock()
        collection.get.return_value = {"ids": ["c1", "c2"]}
        with (
            patch.object(indexer, "_get_collection", return_value=collection),
            patch.object(indexer, "_find_document_id", return_value="doc-1"),
        ):
            self.assertEqual(indexer.remove_document("CIL.pdf", "owner-a"), 2)
        expected = {"$and": [{"document_id": "doc-1"}, {"owner_id": "owner-a"}]}
        collection.delete.assert_called_once_with(where=expected)

    def test_unscoped_cli_delete_is_unchanged(self):
        collection = Mock()
        collection.get.return_value = {"ids": ["c1"]}
        with (
            patch.object(indexer, "_get_collection", return_value=collection),
            patch.object(indexer, "_find_document_id", return_value="doc-1"),
        ):
            indexer.remove_document("CIL.pdf")
        collection.delete.assert_called_once_with(where={"document_id": "doc-1"})


if __name__ == "__main__":
    unittest.main()
