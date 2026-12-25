"""OCR.space backend: request shape, image size fitting, and error classification.

HTTP is replaced with fake responses, so these run offline and use no quota.
"""

import base64
import io
import random
import unittest
from unittest.mock import patch

import httpx
from PIL import Image

import ocr_engine

URL = "https://api.ocr.space/parse/image"


def _reply(status=200, body=None, text=None):
    request = httpx.Request("POST", URL)
    if text is not None:
        return httpx.Response(status, text=text, request=request)
    return httpx.Response(status, json=body, request=request)


def _ok(text="पाठ एक\r\nदूसरी पंक्ति\r\n"):
    return _reply(body={
        "ParsedResults": [{"ParsedText": text, "FileParseExitCode": 1}],
        "OCRExitCode": 1,
        "IsErroredOnProcessing": False,
    })


def _png(width=40, height=40, noisy=False) -> bytes:
    img = Image.new("L", (width, height), 255)
    if noisy:  # random pixels compress badly as PNG
        rng = random.Random(7)
        img.putdata([rng.randrange(256) for _ in range(width * height)])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class OcrSpaceTestCase(unittest.TestCase):
    def setUp(self):
        patches = [
            patch.object(ocr_engine, "OCR_SPACE_API_KEY", "test-key"),
            patch.object(ocr_engine, "OCR_SPACE_URL", URL),
            patch.object(ocr_engine, "OCR_SPACE_ENGINE", "2"),
            patch.object(ocr_engine, "OCR_SPACE_MAX_BYTES", 1024 * 1024),
            patch.object(ocr_engine.time, "sleep"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)


class RequestTests(OcrSpaceTestCase):
    def test_sends_key_header_engine_and_png_data_uri(self):
        png = _png()
        with patch.object(ocr_engine.httpx, "post", return_value=_ok()) as post:
            text = ocr_engine._ocr_with_ocr_space(png)

        self.assertEqual(text, "पाठ एक\nदूसरी पंक्ति")  # \r\n normalised, stripped
        kwargs = post.call_args.kwargs
        self.assertEqual(post.call_args.args[0], URL)
        self.assertEqual(kwargs["headers"], {"apikey": "test-key"})
        self.assertEqual(kwargs["data"]["OCREngine"], "2")
        self.assertEqual(
            kwargs["data"]["base64Image"],
            "data:image/png;base64," + base64.b64encode(png).decode(),
        )

    def test_missing_key_fails_without_calling_the_api(self):
        with (
            patch.object(ocr_engine, "OCR_SPACE_API_KEY", None),
            patch.object(ocr_engine.httpx, "post") as post,
            self.assertRaisesRegex(RuntimeError, "OCR_SPACE_API_KEY is not set"),
        ):
            ocr_engine._ocr_with_ocr_space(_png())
        post.assert_not_called()


class ImageSizeTests(OcrSpaceTestCase):
    def test_small_png_is_sent_unchanged(self):
        png = _png()
        self.assertEqual(ocr_engine._fit_for_ocr_space(png), (png, "image/png"))

    def test_oversize_png_is_reencoded_as_jpeg_under_the_limit(self):
        png = _png(300, 300, noisy=True)
        limit = len(png) // 2
        with patch.object(ocr_engine, "OCR_SPACE_MAX_BYTES", limit):
            image, mime = ocr_engine._fit_for_ocr_space(png)
        self.assertEqual(mime, "image/jpeg")
        self.assertLessEqual(len(image), limit)

    def test_image_that_cannot_fit_is_a_permanent_error(self):
        with (
            patch.object(ocr_engine, "OCR_SPACE_MAX_BYTES", 10),
            self.assertRaises(ocr_engine._PermanentOCRError),
        ):
            ocr_engine._fit_for_ocr_space(_png(300, 300, noisy=True))


class ErrorClassificationTests(OcrSpaceTestCase):
    def test_rejected_key_is_not_retried_and_never_leaks_the_key(self):
        with (
            patch.object(ocr_engine, "OCR_SPACE_API_KEY", "secret-value-123"),
            patch.object(ocr_engine.httpx, "post",
                         return_value=_reply(403, text="The API key is invalid or not provided.")) as post,
            self.assertRaises(ocr_engine._PermanentOCRError) as raised,
        ):
            ocr_engine._ocr_with_ocr_space(_png())

        self.assertEqual(post.call_count, 1)
        self.assertIn("OCR_SPACE_API_KEY", str(raised.exception))
        self.assertNotIn("secret-value-123", str(raised.exception))

    def test_server_error_is_retried_then_succeeds(self):
        with patch.object(ocr_engine.httpx, "post",
                          side_effect=[_reply(503, text="busy"), _ok("ठीक")]) as post:
            self.assertEqual(ocr_engine._ocr_with_ocr_space(_png()), "ठीक")
        self.assertEqual(post.call_count, 2)

    def test_parse_timeout_in_body_is_retried(self):
        timeout = _reply(body={
            "ParsedResults": [{"ParsedText": "", "FileParseExitCode": -20}],
            "OCRExitCode": 3,
            "IsErroredOnProcessing": True,
            "ErrorMessage": ["Timed out waiting for results"],
        })
        with patch.object(ocr_engine.httpx, "post", side_effect=[timeout, _ok("ठीक")]) as post:
            self.assertEqual(ocr_engine._ocr_with_ocr_space(_png()), "ठीक")
        self.assertEqual(post.call_count, 2)

    def test_validation_error_in_body_is_permanent(self):
        invalid = _reply(body={
            "ParsedResults": [{"ParsedText": "", "FileParseExitCode": -30}],
            "OCRExitCode": 4,
            "IsErroredOnProcessing": True,
            "ErrorMessage": ["Unable to recognize the file type"],
        })
        with (
            patch.object(ocr_engine.httpx, "post", return_value=invalid) as post,
            self.assertRaisesRegex(ocr_engine._PermanentOCRError, "file type"),
        ):
            ocr_engine._ocr_with_ocr_space(_png())
        self.assertEqual(post.call_count, 1)


class TesseractBackupTests(OcrSpaceTestCase):
    """OCR.space first; Tesseract for any page it cannot do, so none is lost."""

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(ocr_engine, "_ocr_space_paused_until", 0.0))
        self.local = self.enterContext(
            patch.object(ocr_engine, "_ocr_with_tesseract", return_value="local text")
        )

    def read(self):
        return ocr_engine._OCR_BACKENDS["ocr_space"](_png())

    def test_tesseract_is_not_used_when_ocr_space_works(self):
        with patch.object(ocr_engine.httpx, "post", return_value=_ok("ठीक")):
            self.assertEqual(self.read(), "ठीक")
        self.local.assert_not_called()

    def test_daily_limit_mid_book_loses_no_page_and_stops_asking(self):
        limit = _reply(403, text="You may only perform this action upto maximum 500 number of times")
        with patch.object(ocr_engine.httpx, "post",
                          side_effect=[_ok("page one"), limit]) as post:
            pages = [self.read() for _ in range(4)]
        self.assertEqual(pages, ["page one", "local text", "local text", "local text"])
        self.assertEqual(post.call_count, 2)  # pages 3 and 4 never call it

    def test_missing_key_uses_tesseract(self):
        with patch.object(ocr_engine, "OCR_SPACE_API_KEY", ""):
            self.assertEqual(self.read(), "local text")

    def test_outage_pauses_ocr_space_then_tries_it_again(self):
        now = self.enterContext(patch.object(ocr_engine.time, "monotonic", return_value=1000.0))
        with patch.object(ocr_engine.httpx, "post", return_value=_reply(503, text="busy")) as post:
            self.assertEqual(self.read(), "local text")
            self.assertEqual(self.read(), "local text")
        self.assertEqual(post.call_count, ocr_engine.OCR_MAX_ATTEMPTS)
        now.return_value += ocr_engine._OUTAGE_PAUSE_S + 1
        with patch.object(ocr_engine.httpx, "post", return_value=_ok("ठीक")):
            self.assertEqual(self.read(), "ठीक")

    def test_one_bad_page_does_not_pause_ocr_space(self):
        bad = _reply(body={"ParsedResults": [], "OCRExitCode": 4,
                           "IsErroredOnProcessing": True, "ErrorMessage": ["bad image"]})
        with patch.object(ocr_engine.httpx, "post", side_effect=[bad, _ok("ठीक")]):
            self.assertEqual([self.read(), self.read()], ["local text", "ठीक"])

    def test_both_failing_reports_both_reasons(self):
        self.local.side_effect = OSError("tesseract is not installed")
        with (
            patch.object(ocr_engine.httpx, "post", return_value=_reply(403, text="limit")),
            self.assertRaisesRegex(RuntimeError, "OCR.space.*limit.*Tesseract.*not installed"),
        ):
            self.read()


if __name__ == "__main__":
    unittest.main()
