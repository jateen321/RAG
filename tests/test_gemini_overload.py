"""Gemini 503 'model overloaded' must not turn a question into a generic 500.

Seen on the AWS VM (FINDINGS §67): one 503 at query planning, reranking or
answer generation failed the whole /ask request.
"""

import unittest
from unittest.mock import MagicMock, patch

from google.genai import errors

import llm_client
import rag_engine
import retrieval_pipeline


def _overloaded() -> errors.ServerError:
    return errors.ServerError(
        503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}
    )


class RetryClientTest(unittest.TestCase):
    def test_retry_client_retries_server_errors_only(self):
        with patch("llm_client.genai.Client") as client_class:
            llm_client.get_client(retry=True)
        retry = client_class.call_args.kwargs["http_options"].retry_options
        self.assertEqual(retry.attempts, 4)
        self.assertIn(503, retry.http_status_codes)
        self.assertNotIn(429, retry.http_status_codes)

    def test_default_client_has_no_sdk_retries(self):
        # The indexer and OCR run their own retry loops on this client.
        with patch("llm_client.genai.Client") as client_class:
            llm_client.get_client()
        self.assertNotIn("http_options", client_class.call_args.kwargs)


class SoftFailureTest(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.client.models.generate_content.side_effect = _overloaded()
        patcher = patch.object(retrieval_pipeline, "_client", self.client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_query_planning_falls_back_to_original_question(self):
        with patch.object(retrieval_pipeline, "QUERY_REWRITE_ENABLED", True), \
             patch.object(retrieval_pipeline, "QUERY_REWRITE_MAX_QUERIES", 3):
            queries = retrieval_pipeline.generate_queries("How do I plan my day?", [])
        self.assertEqual(queries, ["How do I plan my day?"])

    def test_reranking_falls_back_to_fused_order(self):
        candidates = [{"text": f"passage {i}", "source": "a.pdf", "page": i} for i in range(5)]
        with patch.object(retrieval_pipeline, "RERANK_ENABLED", True):
            selected = retrieval_pipeline.rerank_candidates(
                "question", candidates, minimum_chunks=2, maximum_chunks=4,
            )
        self.assertEqual(selected, candidates[:2])


class HonestErrorTest(unittest.TestCase):
    def test_overloaded_model_becomes_busy_message(self):
        with self.assertRaisesRegex(RuntimeError, "AI model is busy"):
            rag_engine._quota_guard(_overloaded())

    def test_quota_message_unchanged(self):
        with self.assertRaisesRegex(RuntimeError, "quota/rate limit"):
            rag_engine._quota_guard(errors.ClientError(429, {"error": {"code": 429}}))

    def test_other_client_errors_propagate(self):
        bad_request = errors.ClientError(400, {"error": {"code": 400}})
        with self.assertRaises(errors.ClientError):
            rag_engine._quota_guard(bad_request)


if __name__ == "__main__":
    unittest.main()
