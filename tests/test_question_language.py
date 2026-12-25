"""Tests for choosing the answer language from the question."""

import json
import unittest
from pathlib import Path

from question_language import (
    answer_language_instruction, detect_language, requested_language,
)

DATASET = Path(__file__).parent.parent / "evaluation" / "questions_v2.json"


class DetectLanguageTests(unittest.TestCase):
    def assert_language(self, expected, *questions):
        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(detect_language(question), expected)

    def test_english_with_hindi_names_stays_english(self):
        self.assert_language(
            "english", "Hi, what is Bhagya?", "Explain nishkama karma", "Who was Ekalavya's guru?",
            "What is the meaning of त्रिपौरुषी छाया?", "Does the AAP appear in the book?",
        )

    def test_hindi_with_english_words_stays_hindi(self):
        self.assert_language(
            "hindi", "भाग्य क्या है?", "AI से जाने वाली नौकरियां कैसे बचेंगी?", "Milk पीने के फायदे बताओ",
            "कर्म का अर्थ",
        )

    def test_roman_hindi_is_hinglish(self):
        self.assert_language(
            "hinglish", "Bhagya kya hai?", "Gita ke chapter 2 mein Krishna kya advice dete hain?",
            "Dharma ka meaning batao", "explain karo karma ko", "Krishna kaun the?",
            "Is kitab mein kya likha hai?", "HAIR FALL KAISE ROKE?",
        )

    def test_words_spelled_the_same_in_both_languages_do_not_decide(self):
        self.assert_language(
            "hinglish", "is video ka summary do", "kitne pandav the", "so sakte hain kya",
        )
        self.assert_language(
            "english", "describe Arjuna's par excellence", "What is ki?", "Is Karna the eldest?", "Describe Karna",
        )

    def test_quoted_words_do_not_decide(self):
        self.assert_language("english", 'What does "kya hai" mean?', "Define 'karma ka phal'")
        self.assert_language("hindi", "\"What is karma\" का अर्थ क्या है?")

    def test_a_bare_name_is_left_undecided(self):
        self.assert_language(None, "Bhagya", "Bhagavad Gita 2.47", "?")

    def test_every_dataset_question_is_detected(self):
        names = {"en": "english", "hi": "hindi"}
        wrong = [
            item["id"] for item in json.loads(DATASET.read_text(encoding="utf-8"))
            if detect_language(item["question"]) != names[item["language"]]
        ]
        self.assertEqual(wrong, [])


class InstructionTests(unittest.TestCase):
    def test_each_language_gets_its_own_instruction(self):
        self.assertIn("ANSWER LANGUAGE: English.", answer_language_instruction("What is karma?"))
        self.assertIn("Devanagari script", answer_language_instruction("कर्म क्या है?"))
        self.assertIn("ANSWER LANGUAGE: Hinglish", answer_language_instruction("Karma kya hai?"))
        self.assertIn("language and script of the question", answer_language_instruction("Karma"))

    def test_an_explicit_request_wins(self):
        for expected, *questions in (
            ("hindi", "Explain your previous answer in Hindi.", "What is karma? Answer in Hindi",
             "Karma kya hai? Hindi mein batao", "translate the last answer to Hindi",
             "in hindi please", "What is karma? हिंदी में बताओ"),
            ("hinglish", "Tell me in hinglish which is bigger, bhagya or karma",
             "What is karma, in Hinglish?", "Can you explain it in Roman Hindi?"),
            ("english", "Karma kya hai? English me answer do", "कर्म क्या है? अंग्रेजी में बताइए",
             "कर्म क्या है? अंग्रेज़ी में उत्तर दें"),
            ("marathi", "What is karma? Reply in Marathi."),
        ):
            for question in questions:
                with self.subTest(question=question):
                    self.assertEqual(requested_language(question), expected)
        self.assertIn("LANGUAGE: Marathi.", answer_language_instruction("Reply in Marathi."))
        self.assertIn("LANGUAGE: Hindi, in", answer_language_instruction("Reply in Hindi."))

    def test_naming_a_language_is_not_always_a_request(self):
        for question in (
            "Explain the use of metaphor in Hindi poetry", "What did Gandhi write in Hindi?",
            "Which books are in English?", 'What does "answer in Hindi" mean?',
            "Hindi mein kitne swar hote hain?", "हिंदी में कितने स्वर हैं?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(requested_language(question))

    def test_no_dataset_question_is_mistaken_for_a_request(self):
        items = json.loads(DATASET.read_text(encoding="utf-8"))
        self.assertEqual([i["id"] for i in items if requested_language(i["question"])], [])


if __name__ == "__main__":
    unittest.main()
