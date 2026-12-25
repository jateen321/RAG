"""S3 document storage: keys, links and error handling. No network or AWS login."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, unquote, urlsplit

import boto3
from botocore.config import Config
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

import document_storage as storage
from api import _tenant_data_root
from config import SHARED_CORPUS_OWNER_ID as SHARED


def fake_client():
    # Dummy credentials: requests are stubbed, and signing a link is offline.
    return boto3.client(
        "s3", region_name="ap-south-1",
        aws_access_key_id="test", aws_secret_access_key="test",
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )


class DocumentKeyTests(unittest.TestCase):
    def test_shared_and_private_files_have_separate_prefixes(self):
        user_hash = hashlib.sha256(b"user-a").hexdigest()
        self.assertEqual(storage.document_key("a/b.pdf", SHARED), "shared/a/b.pdf")
        self.assertEqual(storage.document_key("a/b.pdf", "user-a"), f"users/{user_hash}/a/b.pdf")

    def test_owner_hash_matches_the_local_folder(self):
        with patch("api.FIREBASE_PROJECT_ID", "project"):
            folder = _tenant_data_root("user-a").name
        self.assertEqual(storage.document_key("b.pdf", "user-a"), f"users/{folder}/b.pdf")

    def test_two_users_never_share_a_key(self):
        self.assertNotEqual(
            storage.document_key("b.pdf", "user-a"), storage.document_key("b.pdf", "user-b")
        )

    def test_shared_name_cannot_reach_a_private_prefix(self):
        private = storage.document_key("b.pdf", "user-a")
        self.assertEqual(storage.document_key(private, SHARED), f"shared/{private}")

    def test_data_prefix_names_the_same_file(self):
        self.assertEqual(
            storage.document_key("data/b.pdf", SHARED), storage.document_key("b.pdf", SHARED)
        )

    def test_hindi_names_are_kept_exactly_including_joiners(self):
        for name in ("उपनिषद/ईशावास्य.pdf", "क्\u200dष.pdf", "A & B (1).pdf"):
            with self.subTest(name=name):
                self.assertEqual(storage.document_key(name, SHARED), f"shared/{name}")

    def test_unsafe_names_are_rejected(self):
        for name in ("", "data", "../b.pdf", "a/../b.pdf", "/b.pdf", "a//b.pdf", "./b.pdf",
                     "a\\b.pdf", "a\nb.pdf", "a\x00.pdf", "b.html", "b", "अ" * 400 + ".pdf"):
            with self.subTest(name=name[:20]), self.assertRaises(ValueError):
                storage.document_key(name, SHARED)

    def test_an_owner_is_required(self):
        with self.assertRaises(ValueError):
            storage.document_key("b.pdf", "")


class S3DocumentStoreTests(unittest.TestCase):
    def setUp(self):
        self.client = fake_client()
        self.stub = Stubber(self.client)
        self.stub.activate()
        self.addCleanup(self.stub.deactivate)
        self.store = storage.S3DocumentStore("test-bucket", self.client)

    def _save(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "upload.tmp"
            path.write_bytes(b"content")
            self.store.save(path, "shared/b.pdf")

    def test_save_never_overwrites_and_sets_the_type(self):
        self.stub.add_response("put_object", {}, {
            "Bucket": "test-bucket", "Key": "shared/b.pdf", "Body": ANY,
            "ContentType": "application/pdf", "IfNoneMatch": "*",
        })
        self._save()
        self.stub.assert_no_pending_responses()

    def test_save_reports_a_name_that_is_taken(self):
        for code, http in (("PreconditionFailed", 412), ("ConditionalRequestConflict", 409)):
            with self.subTest(code=code):
                self.stub.add_client_error("put_object", code, http_status_code=http)
                with self.assertRaises(storage.DocumentExistsError):
                    self._save()

    def test_save_does_not_hide_other_errors(self):
        self.stub.add_client_error("put_object", "AccessDenied", http_status_code=403)
        with self.assertLogs("document_storage", "ERROR"), \
                self.assertRaisesRegex(storage.DocumentStorageError, "^Document storage is unavailable"):
            self._save()

    def test_exists(self):
        self.stub.add_response("head_object", {}, {"Bucket": "test-bucket", "Key": "shared/b.pdf"})
        self.assertTrue(self.store.exists("shared/b.pdf"))
        self.stub.add_client_error("head_object", "404", http_status_code=404)
        self.assertFalse(self.store.exists("shared/b.pdf"))

    def test_a_permission_error_is_not_reported_as_missing(self):
        self.stub.add_client_error("head_object", "403", http_status_code=403)
        with self.assertLogs("document_storage", "ERROR"), \
                self.assertRaises(storage.DocumentStorageError):
            self.store.exists("shared/b.pdf")

    def test_download_copies_the_file(self):
        body = StreamingBody(io.BytesIO(b"stored"), 6)
        self.stub.add_response("get_object", {"Body": body}, {"Bucket": "test-bucket", "Key": "shared/b.pdf"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "b.pdf"
            self.store.download("shared/b.pdf", path)
            self.assertEqual(path.read_bytes(), b"stored")

    def test_delete(self):
        self.stub.add_response("delete_object", {}, {"Bucket": "test-bucket", "Key": "shared/b.pdf"})
        self.store.delete("shared/b.pdf")
        self.stub.assert_no_pending_responses()

    def test_link_is_regional_signed_and_expires(self):
        url = urlsplit(self.store.temporary_url("shared/उपनिषद/a & b.pdf"))
        query = parse_qs(url.query)
        self.assertEqual(url.scheme, "https")
        self.assertEqual(url.netloc, "test-bucket.s3.ap-south-1.amazonaws.com")
        self.assertEqual(unquote(url.path), "/shared/उपनिषद/a & b.pdf")
        self.assertEqual(query["X-Amz-Expires"], [str(storage.DOCUMENT_URL_TTL_S)])
        self.assertIn("X-Amz-Signature", query)


class ConfiguredStoreTests(unittest.TestCase):
    def setUp(self):
        storage.get_document_store.cache_clear()
        self.addCleanup(storage.get_document_store.cache_clear)

    def test_no_bucket_means_local_disk(self):
        with patch.object(storage, "DOCUMENTS_BUCKET", ""):
            self.assertIsNone(storage.get_document_store())

    def test_a_bucket_name_turns_s3_on(self):
        with patch.object(storage, "DOCUMENTS_BUCKET", "test-bucket"), \
                patch("boto3.client", return_value=fake_client()) as client:
            self.assertEqual(storage.get_document_store().bucket, "test-bucket")
        self.assertEqual(client.call_args.kwargs["region_name"], "ap-south-1")


if __name__ == "__main__":
    unittest.main()
