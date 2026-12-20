import tempfile
import unittest
from unittest import mock
import uuid

import chromadb

import bm25_index


class TokenizeTests(unittest.TestCase):
    def test_hindi_words_stay_whole(self):
        # re's \w would give ['ह', 'न', 'द', 'प', 'रब', 'धन'] here.
        self.assertEqual(bm25_index.tokenize("हिन्दी प्रबंधन"), ["हिन्दी", "प्रबंधन"])

    def test_case_and_punctuation_are_ignored(self):
        self.assertEqual(
            bm25_index.tokenize("Management Trainee, (UR)। धर्म॥"),
            ["management", "trainee", "ur", "धर्म"],
        )

    def test_zero_width_characters_do_not_split_a_word(self):
        self.assertEqual(bm25_index.tokenize("धर्\u200cम"), ["धर्म"])


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.index = bm25_index.build(
            {
                "notice": "Recruitment of Management Trainees. Upper age limit 30 years.",
                "marriage": "The right age for marriage is discussed at length here.",
                "gita": "कर्म करो फल की चिंता मत करो",
            },
            {"notice": "shared", "marriage": "shared", "gita": "user-a"},
        )

    def test_rare_exact_terms_beat_a_common_word(self):
        ranked = bm25_index.search(self.index, "Management Trainee age limit", 3)
        self.assertEqual(ranked[0][0], "notice")

    def test_chunks_without_any_query_word_are_not_returned(self):
        ids = [cid for cid, _ in bm25_index.search(self.index, "marriage", 3)]
        self.assertEqual(ids, ["marriage"])

    def test_hindi_query_matches_hindi_chunk(self):
        ids = [cid for cid, _ in bm25_index.search(self.index, "कर्म क्या है", 3)]
        self.assertEqual(ids, ["gita"])

    def test_owner_scope_hides_other_owners_chunks(self):
        self.assertEqual(bm25_index.search(self.index, "कर्म", 3, owner_id="shared"), [])

    def test_multi_owner_scope_sees_shared_and_own_chunks(self):
        ids = {cid for cid, _ in bm25_index.search(
            self.index, "कर्म age", 3, owner_id=("shared", "user-a"),
        )}
        self.assertEqual(ids, {"notice", "marriage", "gita"})

    def test_empty_query_returns_nothing(self):
        self.assertEqual(bm25_index.search(self.index, "?!", 3), [])


class CollectionCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        client = chromadb.PersistentClient(path=self.tmp.name)
        self.collection = client.create_collection(f"t{uuid.uuid4().hex}")
        self.collection.add(
            ids=["a", "b", "c"],
            documents=["alpha beta", "beta gamma", "gamma delta"],
            metadatas=[{"owner_id": "shared"}] * 3,
            embeddings=[[0.0, 1.0]] * 3,
        )
        bm25_index.invalidate()

    def tearDown(self):
        bm25_index.invalidate()
        self.tmp.cleanup()

    def test_batched_load_reads_every_chunk(self):
        with mock.patch.object(bm25_index, "BM25_LOAD_BATCH", 2):
            index = bm25_index.build_from_collection(self.collection)
        self.assertEqual(index.n_docs, 3)
        self.assertEqual(index.source_count, 3)

    def test_count_change_triggers_rebuild(self):
        first = bm25_index.get_index(self.collection)
        self.assertIs(bm25_index.get_index(self.collection), first)
        self.collection.delete(ids=["c"])
        second = bm25_index.get_index(self.collection)
        self.assertIsNot(second, first)
        self.assertNotIn("c", second.term_freqs)

    def test_invalidate_catches_a_same_count_change(self):
        first = bm25_index.get_index(self.collection)
        self.collection.update(ids=["a"], documents=["omega"], embeddings=[[1.0, 0.0]])
        self.assertIs(bm25_index.get_index(self.collection), first)  # count unchanged
        bm25_index.invalidate()
        rebuilt = bm25_index.get_index(self.collection)
        self.assertIn("omega", rebuilt.term_freqs["a"])


if __name__ == "__main__":
    unittest.main()
