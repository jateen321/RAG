"""Scoring-logic tests for evaluate.py.

The retriever is stubbed out, so these run offline and cost no embedding quota.
They exist because the v2 schema changed how a "hit" is defined in three ways
(source lists, match modes, inverted unanswerable scoring) and a silent
mis-scoring would look like a retrieval result rather than a harness bug.
"""

import sys
import types
import unittest
from unittest.mock import patch

_fake = types.ModuleType("retriever")
_STORE: dict[str, list[dict]] = {}
_fake.retrieve = lambda q, top_k=None: _STORE.get(q, [])[:top_k]
_previous_retriever = sys.modules.get("retriever")
sys.modules["retriever"] = _fake
try:
    import evaluate as E  # noqa: E402
finally:
    if _previous_retriever is None:
        sys.modules.pop("retriever", None)
    else:
        sys.modules["retriever"] = _previous_retriever


def chunk(source, page, distance=0.2):
    return {"source": source, "page": page, "distance": distance, "text": "x"}


class ExpectedSourcesTests(unittest.TestCase):
    def test_list_matches_either_duplicate_spelling(self):
        # Three documents are indexed under both 'X.pdf' and 'data/X.pdf'.
        q = {"match": "page", "expected_sources": ["X.pdf", "data/X.pdf"],
             "expected_pages": [7]}
        self.assertEqual(E._rank_expected_source(q, [chunk("data/X.pdf", 7)]), 1)

    def test_v1_singular_key_still_supported(self):
        self.assertEqual(E._expected_sources({"expected_source": "Y.pdf"}), ["Y.pdf"])


class MatchModeTests(unittest.TestCase):
    def test_source_mode_ignores_meaningless_page_number(self):
        # Every .txt chunk carries page_number=1, so page equality proves nothing.
        q = {"match": "source", "expected_sources": ["M.txt"], "expected_pages": []}
        self.assertEqual(E._rank_expected_source(q, [chunk("M.txt", 1)]), 1)

    def test_page_mode_rejects_wrong_page(self):
        q = {"match": "page", "expected_sources": ["X.pdf"], "expected_pages": [7]}
        self.assertIsNone(E._rank_expected_source(q, [chunk("X.pdf", 99)]))

    def test_per_source_pages_do_not_leak_across_books(self):
        # The answer is on page 362 of book A and page 66 of a different book B.
        q = {"match": "page", "expected_sources": ["A.pdf", "B.pdf"],
             "expected_pages": [362], "expected_pages_by_source": {"B.pdf": [66]}}
        self.assertEqual(E._rank_expected_source(q, [chunk("B.pdf", 66)]), 1)
        self.assertEqual(E._rank_expected_source(q, [chunk("A.pdf", 362)]), 1)
        # Page 66 of A and page 362 of B answer nothing: neither may count.
        self.assertIsNone(E._rank_expected_source(q, [chunk("A.pdf", 66)]))
        self.assertIsNone(E._rank_expected_source(q, [chunk("B.pdf", 362)]))

    def test_rank_is_one_based_position(self):
        q = {"match": "source", "expected_sources": ["M.txt"], "expected_pages": []}
        self.assertEqual(
            E._rank_expected_source(q, [chunk("Other.pdf", 3), chunk("M.txt", 1)]), 2
        )

    def test_none_mode_never_claims_a_hit(self):
        q = {"match": "none", "expected_sources": [], "expected_pages": []}
        self.assertIsNone(E._rank_expected_source(q, [chunk("Any.pdf", 1)]))


class RefusalDetectionTests(unittest.TestCase):
    def test_detects_english_and_hindi_refusals(self):
        for text in ("The provided context does not contain this information.",
                     "दिए गए संदर्भ में इसकी जानकारी नहीं है।",
                     "पर्याप्त जानकारी नहीं है।"):
            self.assertTrue(E._is_refusal(text), text)

    def test_does_not_flag_ordinary_answers(self):
        for text in ("Registration opens on 12-05-2026 (CIL.pdf, Page 1).",
                     "गीता का रचनाकाल पांच सहस्र वर्ष पूर्व माना जाता है।"):
            self.assertFalse(E._is_refusal(text), text)


class UnanswerableScoringTests(unittest.TestCase):
    def test_unanswerable_rows_leave_the_hit_rate_denominator(self):
        _STORE.clear()
        _STORE["good"] = [chunk("X.pdf", 7)]
        _STORE["bad"] = [chunk("Noise.pdf", 1)]
        dataset = [
            {"id": "a", "language": "en", "category": "factual", "match": "page",
             "question": "good", "expected_sources": ["X.pdf"],
             "expected_pages": [7], "answer_keywords": []},
            {"id": "u", "language": "en", "category": "unanswerable", "match": "none",
             "question": "bad", "expected_sources": [], "expected_pages": [],
             "answer_keywords": []},
        ]
        report = E.evaluate(dataset, top_k=5)
        summary = report["summary"]
        self.assertEqual(summary["scored_questions"], 1)
        self.assertEqual(summary["unanswerable_questions"], 1)
        # Would be 0.5 if the unanswerable row were counted as a miss.
        self.assertEqual(summary["retrieval_hit_rate"], 1.0)
        row = next(r for r in report["results"] if r["id"] == "u")
        self.assertIsNone(row["retrieval_hit"])


def text_chunk(source, page, text):
    return {"source": source, "page": page, "distance": 0.2, "text": text}


class EvidenceRecallTests(unittest.TestCase):
    def test_single_evidence_falls_back_to_the_evidence_field(self):
        q = {"evidence": "a father should protect"}
        self.assertEqual(E._evidence_set(q), ["a father should protect"])
        self.assertEqual(E._evidence_set({"evidence": ""}), [])

    def test_right_page_but_different_passage_does_not_count(self):
        # The manu-02 case: page 66 came back, but its chunk is verse 82,
        # not verse 84 that holds the answer. Page match says hit; this must not.
        q = {"evidence": "(84) A father should protect"}
        chunks = [text_chunk("B.pdf", 66, "(82) Women should keep the household")]
        self.assertEqual(E._evidence_recall(q, chunks), (0, 1))

    def test_partial_recall_counts_each_passage_once(self):
        q = {"evidence_set": ["first fall", "second fall", "the reason"]}
        chunks = [text_chunk("M.txt", 1, "... the first fall ..."),
                  text_chunk("M.txt", 1, "... the first fall again, and the reason ...")]
        self.assertEqual(E._evidence_recall(q, chunks), (2, 3))

    def test_whitespace_differences_do_not_cause_a_miss(self):
        q = {"evidence": "nor let your attachment be to inaction"}
        chunks = [text_chunk("G.pdf", 65, "nor let your\nattachment  be to\tinaction.")]
        self.assertEqual(E._evidence_recall(q, chunks), (1, 1))

    def test_summary_reports_overall_and_multi_passage_subset(self):
        _STORE.clear()
        _STORE["single"] = [text_chunk("X.pdf", 7, "the answer is here")]
        _STORE["multi"] = [text_chunk("Y.pdf", 1, "part one only")]
        base = {"language": "en", "category": "factual", "match": "page",
                "expected_pages": [7, 1], "answer_keywords": []}
        dataset = [
            {**base, "id": "s", "question": "single", "expected_sources": ["X.pdf"],
             "evidence": "the answer is here"},
            {**base, "id": "m", "question": "multi", "expected_sources": ["Y.pdf"],
             "evidence": "part one", "evidence_set": ["part one", "part two"]},
        ]
        summary = E.evaluate(dataset, top_k=5)["summary"]
        self.assertEqual(summary["mean_evidence_recall"], 0.75)   # (1.0 + 0.5) / 2
        self.assertEqual(summary["all_evidence_hit_rate"], 0.5)
        self.assertEqual(summary["multi_passage_questions"], 1)
        self.assertEqual(summary["mean_evidence_recall_multi"], 0.5)
        self.assertEqual(summary["all_evidence_hit_rate_multi"], 0.0)
        # The page-level metric is untouched: both questions hit their page.
        self.assertEqual(summary["retrieval_hit_rate"], 1.0)


class RetrievalModeTests(unittest.TestCase):
    def test_pipeline_mode_uses_adaptive_retrieve_context(self):
        expected = [chunk("X.pdf", 7)]
        fake_pipeline = types.ModuleType("retrieval_pipeline")
        fake_pipeline.retrieve_context = lambda question: {"chunks": expected}
        with patch.dict(sys.modules, {"retrieval_pipeline": fake_pipeline}):
            chunks = E._retrieve_chunks("question", top_k=2, retrieval_mode="pipeline")
        self.assertIs(chunks, expected)

    def test_hybrid_mode_records_which_side_found_the_hit(self):
        hit = {**chunk("X.pdf", 7), "vector_rank": None, "bm25_rank": 1}
        miss = {**chunk("Y.pdf", 1), "vector_rank": 1, "bm25_rank": None}
        fake_pipeline = types.ModuleType("retrieval_pipeline")
        fake_pipeline.retrieve_hybrid = lambda question, top_k: [miss, hit][:top_k]
        question = {"id": "q", "language": "en", "question": "q",
                    "expected_sources": ["X.pdf"], "expected_pages": [7]}
        with patch.dict(sys.modules, {"retrieval_pipeline": fake_pipeline}):
            row = E.evaluate([question], top_k=2, retrieval_mode="hybrid")["results"][0]
        self.assertEqual(row["route"], "hybrid")
        self.assertEqual((row["first_relevant_rank"], row["first_relevant_found_by"]), (2, "bm25"))

    def test_found_by_is_none_outside_hybrid(self):
        self.assertIsNone(E._found_by(chunk("X.pdf", 7)))
        self.assertEqual(E._found_by({"vector_rank": 3, "bm25_rank": 2}), "both")

    def test_unknown_retrieval_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown retrieval mode"):
            E._retrieve_chunks("question", top_k=5, retrieval_mode="other")


if __name__ == "__main__":
    unittest.main()
