"""Quota handling in indexer._embed_batch (FINDINGS §68).

The Gemini free tier reports its per-minute AND per-day embedding caps under the
same metric name, so the window can only be told apart from the wording. These
fakes copy the real 2026-12-16 payloads; no network is used.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import indexer

METRIC = "generativelanguage.googleapis.com/embed_content_free_tier_requests"


def _message(limit: int, window: str, retry: str) -> str:
    return (
        "You exceeded your current quota, please check your plan and billing "
        "details. For more information on this error, head to: "
        "https://aistudio.google.com/docs/rate-limits. To monitor your current "
        "usage, head to: https://aistudio.google.com/rate-limit. \n* Quota "
        f"exceeded for metric: {METRIC}, limit: {limit}, model: "
        f"gemini-embedding-1.0, description: Embed content requests per {window} "
        "limit exceeded on Free Tier. See "
        f"https://aistudio.google.com/docs/rate-limits.\nPlease retry in {retry}."
    )


class FakeQuotaError(Exception):
    """Shaped like google.genai.errors.APIError: .code plus the JSON on .details."""

    def __init__(self, message: str, retry_delay: str | None):
        # A bland str() so detection has to come from the payload itself.
        super().__init__("429 RESOURCE_EXHAUSTED")
        self.code = 429
        details = [
            {"@type": "type.googleapis.com/google.rpc.Help",
             "links": [{"description": "Learn more about Gemini API quotas",
                        "url": "https://aistudio.google.com/docs/rate-limits"}]},
            # Same metric name for both windows, and deliberately no quotaId:
            # the truncated log never showed one, so don't rely on it.
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaMetric": METRIC}]},
        ]
        if retry_delay is not None:
            details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": retry_delay})
        self.details = {"error": {"code": 429, "message": message,
                                  "status": "RESOURCE_EXHAUSTED",
                                  "details": details}}


def per_minute_error(retry_delay="16s"):
    return FakeQuotaError(_message(100, "minute", "16.0s"), retry_delay)


def per_day_error(retry_delay="65179s"):
    return FakeQuotaError(_message(1000, "day", "18h6m19.1s"), retry_delay)


def unknown_wording_error(retry_delay):
    return FakeQuotaError("Quota exceeded. Please try again later.", retry_delay)


def embed_ok(n=1):
    return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])] * n)


class QuotaDetectionTests(unittest.TestCase):
    """_is_daily_quota on its own, so each path is proven separately."""

    def test_per_day_wording_is_daily_even_without_a_retry_hint(self):
        # No RetryInfo here, so ONLY the "per day" wording can trigger this.
        info = indexer._quota_info(per_day_error(retry_delay=None))
        self.assertEqual(info["metric"], METRIC)  # the name alone says nothing
        self.assertTrue(indexer._is_daily_quota(info))

    def test_per_minute_wording_is_not_daily(self):
        info = indexer._quota_info(per_minute_error())
        self.assertEqual(info["metric"], METRIC)
        self.assertEqual(info["retry_after"], 16.0)
        self.assertFalse(indexer._is_daily_quota(info))

    def test_huge_retry_hint_counts_as_a_long_window(self):
        info = indexer._quota_info(unknown_wording_error("65179s"))
        self.assertTrue(indexer._is_daily_quota(info))

    def test_metric_name_with_per_day_still_detected(self):
        self.assertTrue(indexer._is_daily_quota(
            {"metric": "x/embed_requests_per_day", "retry_after": None, "text": []}))


class EmbedBatchRetryTests(unittest.TestCase):
    def setUp(self):
        # _pace_penalise / _quota_reported are module globals; don't leak them.
        saved = (indexer._pace_delay, indexer._pace_ok_streak, indexer._quota_reported)

        def restore():
            (indexer._pace_delay, indexer._pace_ok_streak,
             indexer._quota_reported) = saved

        self.addCleanup(restore)
        indexer._quota_reported = True  # keep the payload dump out of test output

        self.client = MagicMock()
        patcher = patch.object(indexer, "_client", self.client)
        patcher.start()
        self.addCleanup(patcher.stop)

        sleeper = patch.object(indexer.time, "sleep")
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)

    def test_daily_cap_fails_fast_without_sleeping(self):
        self.client.models.embed_content.side_effect = per_day_error()

        with self.assertRaises(RuntimeError) as ctx:
            indexer._embed_batch(["text"])

        self.assertIn("Daily embedding quota exhausted", str(ctx.exception))
        self.assertEqual(self.client.models.embed_content.call_count, 1)
        self.sleep.assert_not_called()

    def test_per_minute_cap_waits_the_server_hint_then_succeeds(self):
        self.client.models.embed_content.side_effect = [per_minute_error(), embed_ok()]

        vectors = indexer._embed_batch(["text"])

        self.assertEqual(vectors, [[0.1, 0.2]])
        self.sleep.assert_called_once_with(16.0)
        self.assertEqual(self.client.models.embed_content.call_count, 2)

    def test_no_single_sleep_exceeds_the_cap(self):
        # Unknown wording, and a hint long enough to be over the sleep cap but
        # short enough not to be treated as a daily window: the sleep is clamped.
        self.client.models.embed_content.side_effect = [
            unknown_wording_error("200s"), embed_ok()]

        indexer._embed_batch(["text"])

        self.sleep.assert_called_once_with(indexer._MAX_RETRY_SLEEP_S)
        self.assertLess(indexer._MAX_RETRY_SLEEP_S, 200)


if __name__ == "__main__":
    unittest.main()
