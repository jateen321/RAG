import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import chromadb

import conversation_store as storage
from owner_scope import owner_allowed, owner_ids, owner_where


class OwnerScopeTests(unittest.TestCase):
    def test_single_owner_uses_an_equality_filter(self):
        self.assertEqual(owner_where("shared"), {"owner_id": "shared"})

    def test_several_owners_use_an_in_filter_without_duplicates(self):
        self.assertEqual(
            owner_where(("shared", "user-a", "shared")),
            {"owner_id": {"$in": ["shared", "user-a"]}},
        )

    def test_no_scope_means_no_filter(self):
        self.assertIsNone(owner_where(None))
        self.assertTrue(owner_allowed(None, "anyone"))

    def test_empty_scope_is_rejected_instead_of_matching_nothing(self):
        with self.assertRaises(ValueError):
            owner_ids([])

    def test_rows_outside_the_scope_are_not_allowed(self):
        self.assertTrue(owner_allowed(("shared", "user-a"), "user-a"))
        self.assertFalse(owner_allowed(("shared", "user-a"), "user-b"))
        self.assertFalse(owner_allowed("shared", None))

    def test_chroma_in_filter_returns_shared_and_own_rows_only(self):
        client = chromadb.EphemeralClient()
        collection = client.create_collection(f"scope-{uuid.uuid4().hex}")
        collection.add(
            ids=["shared-1", "user-a-1", "user-b-1"],
            embeddings=[[1.0, 0.0], [0.9, 0.1], [0.95, 0.05]],
            documents=["shared", "mine", "someone else's"],
            metadatas=[
                {"owner_id": "shared"},
                {"owner_id": "user-a"},
                {"owner_id": "user-b"},
            ],
        )

        result = collection.query(
            query_embeddings=[[1.0, 0.0]],
            n_results=3,
            where=owner_where(("shared", "user-a")),
        )

        self.assertEqual(sorted(result["ids"][0]), ["shared-1", "user-a-1"])


class PreAuthConversationMigrationTests(unittest.TestCase):
    def test_only_pre_auth_rows_move_to_the_legacy_admin(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "conversations.db"
            connection = sqlite3.connect(database)
            connection.execute(
                "CREATE TABLE conversations (id TEXT PRIMARY KEY, owner_id TEXT, "
                "title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            connection.executemany(
                "INSERT INTO conversations VALUES (?, ?, 't', 'now', 'now')",
                [
                    ("old-single", "single-user"),
                    ("old-cli", "local-user"),
                    ("other-user", "firebase-user-b"),
                ],
            )
            connection.commit()
            connection.close()

            with patch.object(storage, "LEGACY_ADMIN_UID", "firebase-admin"):
                with storage._database(database) as migrated:
                    owners = dict(
                        migrated.execute("SELECT id, owner_id FROM conversations")
                    )

        self.assertEqual(owners["old-single"], "firebase-admin")
        self.assertEqual(owners["old-cli"], "firebase-admin")
        self.assertEqual(owners["other-user"], "firebase-user-b")


if __name__ == "__main__":
    unittest.main()
