"""Page routing: legacy-font Hindi must go to OCR, real text must not.

Samples are real page text from the local corpus (FINDINGS §72).
"""

import unittest
from unittest.mock import patch

import text_quality
from text_quality import choose_method, page_metrics

# सम्पूर्ण-चाणक्य-नीति.pdf, page 88 text layer: Devanagari mixed with glyphs
# from a non-Unicode font map. Before the alien-letter check this was 'direct'.
LEGACY_FONT = (
    "र³ा करता है। पȱत के ȱबना वह अपने मागµ से भटक सकती है। इस संदभµ मƶ आज "
    "ȸ×čयǂ कɡ Ȯ×थȱत मƶ बƓत अंतर आया है। ȳश³ा इसका Ēमुख कारण है।"
)

UNICODE_HINDI = (
    "वे पहले वरदान में पिता की प्रसन्नता तथा अनुकूलता तथा दूसरे वर में स्वर्ग "
    "प्रदायिनी अग्निविद्या माँगते हैं । यम उन्हें दोनों वर प्रदान करते हैं।"
)

# 2015.22169.The-Dharma-Sastra-Vol1.pdf: accented transliteration is normal
# English-page content and must not be mistaken for a broken font.
ACCENTED_ENGLISH = (
    "In the afternoon of every A'mavasyá (the last day of the dark fortnight) "
    "S'râddha should be performed by the twice-born. This Sraddha is called "
    "Pindanváharyakam. Proper ingredients and worthy Bráhmaṇás being available, "
    "one should perform the ceremony; there is no limitation of time in it."
)


class ChooseMethodTest(unittest.TestCase):
    def test_legacy_font_hindi_is_sent_to_ocr(self):
        self.assertGreater(page_metrics(LEGACY_FONT)["alien"], 3)
        self.assertEqual(choose_method(LEGACY_FONT), "ocr")

    def test_unicode_hindi_stays_direct(self):
        self.assertEqual(page_metrics(UNICODE_HINDI)["alien"], 0.0)
        self.assertEqual(choose_method(UNICODE_HINDI), "direct")

    def test_accented_english_is_not_judged_by_alien(self):
        self.assertGreater(page_metrics(ACCENTED_ENGLISH)["alien"], 0)
        self.assertEqual(choose_method(ACCENTED_ENGLISH), "direct")

    def test_empty_page_goes_to_ocr(self):
        self.assertEqual(choose_method("   \n"), "ocr")



class MissingWordListTest(unittest.TestCase):
    def test_a_missing_word_list_is_reported(self):
        with (
            patch("builtins.open", side_effect=FileNotFoundError),
            self.assertLogs("text_quality", level="WARNING") as logged,
        ):
            self.assertEqual(text_quality._load_english_words(), set())
        self.assertIn("wamerican", logged.output[0])


if __name__ == "__main__":
    unittest.main()
