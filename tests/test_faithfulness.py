"""Tests for the parts of the faithfulness check that code decides."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_answers as EA
from faithfulness import check_claims

PASSAGES = [
    {"source": "a.pdf", "text": "एक महीना, चालीस दिन-रात का होता है ।"},
    {"source": "b.pdf", "text": "The cow gave milk."},
]


def claim(**changes):
    return {
        "claim": "A month is forty days.", "cited": [1], "supporting": [1],
        "verdict": "supported", "quote": "चालीस दिन-रात का होता है",
        "quote_passage": 1, "reason": "", **changes,
    }


class CheckClaimsTests(unittest.TestCase):
    def check(self, **changes):
        return check_claims([claim(**changes)], PASSAGES)[0]

    def test_supported_by_its_own_citation(self):
        result = self.check()
        self.assertEqual(
            (result["faithful"], result["citation_ok"], result["quote_found"]), (True, True, True),
        )

    def test_faithful_claim_with_the_wrong_citation(self):
        result = self.check(cited=[2])
        self.assertTrue(result["faithful"])
        self.assertFalse(result["citation_ok"])

    def test_partial_and_unsupported_claims_are_not_faithful(self):
        self.assertFalse(self.check(verdict="partly")["faithful"])
        result = self.check(verdict="unsupported", supporting=[], quote="", quote_passage=0)
        self.assertFalse(result["faithful"])
        self.assertIsNone(result["quote_found"])

    def test_support_from_a_passage_that_does_not_exist_is_ignored(self):
        self.assertFalse(self.check(supporting=[9])["faithful"])

    def test_quote_must_be_in_the_named_passage_but_punctuation_may_differ(self):
        self.assertTrue(self.check(quote="चालीस दिन रात का, होता है।")["quote_found"])
        self.assertFalse(self.check(quote_passage=2)["quote_found"])
        self.assertFalse(self.check(quote="तीस दिन-रात का होता है")["quote_found"])
        self.assertFalse(self.check(quote="")["quote_found"])


class JudgeRunTests(unittest.TestCase):
    def test_declined_answers_are_skipped(self):
        answers = {
            "q1": {"question": "?", "raw": "A ⟦1⟧.", "insufficient": False, "passages": PASSAGES},
            "q2": {"question": "?", "raw": "Not found.", "insufficient": True, "passages": PASSAGES},
        }
        items = EA.answers_to_judge([{"id": "q1"}, {"id": "q2"}, {"id": "q3"}], answers)
        self.assertEqual([item["id"] for item in items], ["q1"])

    def test_resumes_and_judges_a_changed_answer_again(self):
        items = [
            {"id": f"q{n}", "question": "?", "raw": f"A{n} ⟦1⟧.", "passages": PASSAGES}
            for n in (1, 2)
        ]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(EA, "judge_answer", return_value=[claim()]) as judged, \
                contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "judgements.json"
            EA.judge(items, path, pace_s=0)
            EA.judge(items, path, pace_s=0)
            self.assertEqual(judged.call_count, 2)
            items[1]["raw"] = "A new answer ⟦1⟧."
            EA.judge(items, path, pace_s=0)
            self.assertEqual(judged.call_count, 3)


if __name__ == "__main__":
    unittest.main()
