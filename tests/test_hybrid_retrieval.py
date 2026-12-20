"""Hybrid retrieval: BM25 + vector candidates, owner isolation, weighted RRF."""

import tempfile
import unittest
from unittest.mock import Mock, patch

import chromadb

import bm25_index
import retrieval_pipeline
import retriever

QUERY_VECTOR = [1.0, 0.0]


def chunk(chunk_id: str, distance: float = 0.2) -> dict:
    return {"chunk_id": chunk_id, "text": chunk_id, "distance": distance}


class RetrieveCandidatesTests(unittest.TestCase):
    """retrieve_candidates against a real, temporary Chroma collection."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.client = chromadb.PersistentClient(path=self.tmp.name)
        self.collection = self.client.create_collection(
            retriever.COLLECTION_NAME, metadata={"hnsw:space": "cosine"},
        )
        self.collection.add(
            ids=["notice", "private", "other"],
            documents=[
                "Recruitment of Management Trainees, upper age limit 30.",
                "My private notes on the Management Trainee exam.",
                "A chapter about horses and elephants.",
            ],
            metadatas=[
                {"owner_id": "shared", "source_name": "CIL.pdf", "page_number": 7},
                {"owner_id": "user-b", "source_name": "notes.pdf", "page_number": 1},
                {"owner_id": "shared", "source_name": "arth.pdf", "page_number": 2},
            ],
            embeddings=[[0.0, 1.0], [0.6, 0.8], [1.0, 0.0]],
        )
        bm25_index.invalidate()
        self.patches = [
            patch.object(retriever.chromadb, "PersistentClient", return_value=self.client),
            patch.object(
                retriever._client.models, "embed_content",
                return_value=Mock(embeddings=[Mock(values=QUERY_VECTOR)]),
            ),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        bm25_index.invalidate()
        self.tmp.cleanup()

    def ids(self, chunks):
        return [c["chunk_id"] for c in chunks]

    def test_keyword_match_is_found_even_when_vectors_rank_it_last(self):
        vector, bm25 = retriever.retrieve_candidates("Management Trainee", 3, owner_id="shared")
        self.assertEqual(self.ids(vector), ["other", "notice"])  # by vector, notice is far
        self.assertEqual(self.ids(bm25), ["notice"])

    def test_another_owners_chunk_is_never_returned(self):
        vector, bm25 = retriever.retrieve_candidates(
            "Management Trainee", 3, owner_id=("shared", "user-a"),
        )
        self.assertNotIn("private", self.ids(vector) + self.ids(bm25))

    def test_stale_bm25_index_cannot_return_a_deleted_chunk(self):
        bm25_index.get_index(self.collection)  # cache holds "notice"
        # Delete one chunk and add one, so the count (the staleness check) is unchanged.
        self.collection.delete(ids=["notice"])
        self.collection.add(
            ids=["new"], documents=["unrelated"], embeddings=[[1.0, 0.0]],
            metadatas=[{"owner_id": "shared"}],
        )
        _, bm25 = retriever.retrieve_candidates("Management Trainee", 3, owner_id="shared")
        self.assertEqual(bm25, [])

    def test_bm25_hits_carry_the_real_cosine_distance(self):
        _, bm25 = retriever.retrieve_candidates("Management Trainee", 3, owner_id="shared")
        self.assertAlmostEqual(bm25[0]["distance"], 1.0)  # [1,0] vs [0,1]: orthogonal
        self.assertGreater(bm25[0]["bm25_score"], 0)
        self.assertEqual((bm25[0]["source"], bm25[0]["page"]), ("CIL.pdf", 7))


class WeightedFusionTests(unittest.TestCase):
    def test_no_weights_keeps_the_original_behavior(self):
        lists = [[chunk("a"), chunk("b")], [chunk("b"), chunk("c")]]
        self.assertEqual(
            [c["chunk_id"] for c in retrieval_pipeline.reciprocal_rank_fusion(lists)],
            ["b", "a", "c"],
        )

    def test_weight_lets_one_list_outrank_the_other(self):
        lists = [[chunk("a")], [chunk("z")]]
        fused = retrieval_pipeline.reciprocal_rank_fusion(lists, weights=[1.0, 2.0])
        self.assertEqual([c["chunk_id"] for c in fused], ["z", "a"])

    def test_mismatched_weights_raise(self):
        with self.assertRaises(ValueError):
            retrieval_pipeline.reciprocal_rank_fusion([[chunk("a")]], weights=[1.0, 1.0])


class RetrieveHybridTests(unittest.TestCase):
    def test_fuses_cuts_to_top_k_and_records_each_sides_rank(self):
        vector = [chunk("v1", 0.1), chunk("both", 0.2), chunk("v3", 0.3)]
        bm25 = [chunk("both", 0.2), chunk("k2", 0.9)]
        with patch.object(
            retrieval_pipeline, "retrieve_candidates", return_value=(vector, bm25),
        ) as fetch:
            result = retrieval_pipeline.retrieve_hybrid("q", top_k=2, candidate_k=30)
        fetch.assert_called_once_with("q", 30, owner_id=None)
        self.assertEqual([c["chunk_id"] for c in result], ["both", "v1"])
        self.assertEqual((result[0]["vector_rank"], result[0]["bm25_rank"]), (2, 1))
        self.assertEqual((result[1]["vector_rank"], result[1]["bm25_rank"]), (1, None))

    def test_candidate_depth_is_never_below_top_k(self):
        with patch.object(
            retrieval_pipeline, "retrieve_candidates", return_value=([], []),
        ) as fetch:
            retrieval_pipeline.retrieve_hybrid("q", top_k=8, candidate_k=3)
        self.assertEqual(fetch.call_args.args[1], 8)


if __name__ == "__main__":
    unittest.main()
