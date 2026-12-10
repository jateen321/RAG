"""Google Cloud Vision OCR backend: authentication choice and in-band retry.

The Vision client is replaced with a fake, so these run offline and spend nothing.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import ocr_engine


def _response(text="", error=""):
    return SimpleNamespace(
        error=SimpleNamespace(message=error),
        full_text_annotation=SimpleNamespace(text=text),
    )


class VisionClientAuthTests(unittest.TestCase):
    def setUp(self):
        ocr_engine._vision_client = None

    def tearDown(self):
        ocr_engine._vision_client = None

    def test_api_key_is_passed_as_client_option(self):
        with (
            patch.object(ocr_engine, "GOOGLE_VISION_API_KEY", "test-key"),
            patch("google.cloud.vision.ImageAnnotatorClient") as client_class,
        ):
            ocr_engine._get_vision_client()
        client_class.assert_called_once_with(client_options={"api_key": "test-key"})

    def test_without_key_falls_back_to_default_credentials(self):
        with (
            patch.object(ocr_engine, "GOOGLE_VISION_API_KEY", None),
            patch("google.cloud.vision.ImageAnnotatorClient") as client_class,
        ):
            ocr_engine._get_vision_client()
        client_class.assert_called_once_with()

    def test_client_is_built_once_and_reused(self):
        with (
            patch.object(ocr_engine, "GOOGLE_VISION_API_KEY", "test-key"),
            patch("google.cloud.vision.ImageAnnotatorClient") as client_class,
        ):
            first = ocr_engine._get_vision_client()
            second = ocr_engine._get_vision_client()
        self.assertIs(first, second)
        client_class.assert_called_once()


class VisionInBandErrorTests(unittest.TestCase):
    def test_error_reported_in_response_is_retried(self):
        # Vision reports some transient failures on the RESPONSE instead of
        # raising; those must still go through the retry loop.
        client = MagicMock()
        client.document_text_detection.side_effect = [
            _response(error="The service is currently unavailable."),
            _response(text="  पाठ एक  "),
        ]
        with (
            patch.object(ocr_engine, "_get_vision_client", return_value=client),
            patch.object(ocr_engine.time, "sleep"),
        ):
            text = ocr_engine._ocr_with_google_vision(b"png")

        self.assertEqual(text, "पाठ एक")
        self.assertEqual(client.document_text_detection.call_count, 2)

    def test_failure_message_names_the_key_but_never_its_value(self):
        client = MagicMock()
        client.document_text_detection.return_value = _response(error="API key not valid.")
        with (
            patch.object(ocr_engine, "GOOGLE_VISION_API_KEY", "secret-value-123"),
            patch.object(ocr_engine, "_get_vision_client", return_value=client),
            patch.object(ocr_engine.time, "sleep"),
            self.assertRaises(RuntimeError) as raised,
        ):
            ocr_engine._ocr_with_google_vision(b"png")

        self.assertIn("GOOGLE_VISION_API_KEY", str(raised.exception))
        self.assertNotIn("secret-value-123", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
