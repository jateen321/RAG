"""Live upload progress: page counts while reading, passage counts while embedding.

Everything slow (OCR backend, embeddings, Chroma) is stubbed, so these run
offline and spend nothing.
"""

import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

import api
import indexer
import ocr_engine
from auth import AuthenticatedUser, get_current_user, get_optional_user

TEST_USER = AuthenticatedUser(uid="progress-user", is_admin=True)


class UploadProgressApiTests(unittest.TestCase):
    def setUp(self):
        api.app.dependency_overrides[get_current_user] = lambda: TEST_USER
        api.app.dependency_overrides[get_optional_user] = lambda: TEST_USER
        self.client = TestClient(api.app)

    def tearDown(self):
        api.app.dependency_overrides.clear()
        api._upload_progress.clear()

    def test_progress_is_recorded_while_upload_runs_then_cleared(self):
        seen = []
        key = (TEST_USER.uid, "job-12345678")

        def snapshot():
            seen.append(dict(api._upload_progress[key]))

        def fake_extract(path, on_progress=None):
            for done in range(4):
                on_progress("reading", done, 3)
                snapshot()
            return [{"page": 1, "text": "Study notes", "method": "direct"}]

        def fake_index(*args, on_progress=None, **kwargs):
            on_progress("embedding", 2, 5)
            snapshot()
            return 5

        with (
            tempfile.TemporaryDirectory() as data_dir,
            patch.object(api, "DATA_DIR", data_dir),
            patch.object(api, "_extract_document", side_effect=fake_extract),
            patch("indexer.is_document_indexed", return_value=False),
            patch("indexer.index_document", side_effect=fake_index),
        ):
            response = self.client.post(
                "/upload",
                files={"file": ("book.pdf", b"%PDF-1.4", "application/pdf")},
                data={"job_id": "job-12345678"},
            )

        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(seen, [
            {"stage": "reading", "done": 0, "total": 3},
            {"stage": "reading", "done": 1, "total": 3},
            {"stage": "reading", "done": 2, "total": 3},
            {"stage": "reading", "done": 3, "total": 3},
            {"stage": "embedding", "done": 2, "total": 5},
        ])
        # Finished uploads leave nothing behind, so polling now gets 404.
        self.assertEqual(self.client.get("/upload/progress/job-12345678").status_code, 404)

    def test_progress_endpoint_returns_only_the_callers_job(self):
        api._set_upload_progress((TEST_USER.uid, "job-aaaaaaaa"), "reading", 37, 120)
        api._set_upload_progress(("someone-else", "job-bbbbbbbb"), "reading", 1, 2)

        mine = self.client.get("/upload/progress/job-aaaaaaaa")
        theirs = self.client.get("/upload/progress/job-bbbbbbbb")

        self.assertEqual(mine.status_code, 200)
        self.assertEqual(mine.json(), {"stage": "reading", "done": 37, "total": 120})
        self.assertEqual(theirs.status_code, 404)

    def test_upload_rejects_malformed_job_id(self):
        with tempfile.TemporaryDirectory() as data_dir, patch.object(api, "DATA_DIR", data_dir):
            response = self.client.post(
                "/upload",
                files={"file": ("book.pdf", b"%PDF-1.4", "application/pdf")},
                data={"job_id": "../../etc"},
            )
        self.assertEqual(response.status_code, 400)


class OcrPageProgressTests(unittest.TestCase):
    def test_reports_every_ocr_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = f"{tmp}/blank.pdf"
            doc = pymupdf.open()
            for _ in range(3):
                doc.new_page()  # no text layer -> routed to OCR
            doc.save(pdf_path)
            doc.close()

            calls = []
            with (
                patch.object(ocr_engine, "OCR_MAX_WORKERS", 1),
                patch.object(ocr_engine, "_prepare_page", lambda page: b"png"),
                patch.dict(ocr_engine._OCR_BACKENDS, {ocr_engine.OCR_BACKEND: lambda data: "read"}),
            ):
                pages = ocr_engine.extract_text_from_pdf(
                    pdf_path, on_progress=lambda *args: calls.append(args),
                )

        self.assertEqual(len(pages), 3)
        self.assertEqual(calls, [
            ("reading", 0, 3), ("reading", 1, 3), ("reading", 2, 3), ("reading", 3, 3),
        ])


class EmbeddingProgressTests(unittest.TestCase):
    def test_reports_passages_after_each_batch(self):
        collection = MagicMock()
        collection.count.return_value = 0
        collection.get.return_value = {"ids": [], "metadatas": []}
        chunks = [{"text": f"passage {i}", "chunk_index": i} for i in range(5)]
        calls = []

        with (
            patch.object(indexer, "_get_collection", return_value=collection),
            patch.object(indexer, "_embed_batch", side_effect=lambda batch: [[0.0]] * len(batch)),
            patch.object(indexer, "EMBED_BATCH_SIZE", 2),
            patch.object(indexer, "_pace_delay", 0),
        ):
            indexer.index_chunks(
                chunks, "book.pdf", "pdf",
                on_progress=lambda *args: calls.append(args),
            )

        self.assertEqual(calls, [
            ("embedding", 0, 5), ("embedding", 2, 5), ("embedding", 4, 5), ("embedding", 5, 5),
        ])


if __name__ == "__main__":
    unittest.main()
