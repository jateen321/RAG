"""Resume and scoring tests for evaluate_answers.py. Gemini is never called."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import evaluate_answers as EA
import rag_engine

SETTINGS = {"model": "m", "prompt": "p", "top_k": 5, "retrieval_mode": "direct"}


def question(number, **extra):
    return {
        "id": f"q{number}", "question": f"Question {number}?", "language": "en",
        "category": "factual", "difficulty": "easy", "expected_sources": ["book.pdf"],
        "expected_pages": [7], "match": "page", **extra,
    }


def row(text, raw, insufficient=False, passages=None):
    return {
        "question": text, "raw": raw, "insufficient": insufficient,
        "passages": passages or [
            {"chunk_id": "a", "source": "book.pdf", "page": 7, "source_type": "pdf"},
            {"chunk_id": "b", "source": "book.pdf", "page": 7, "source_type": "pdf"},
            {"chunk_id": "c", "source": "other.pdf", "page": 1, "source_type": "pdf"},
        ],
    }


class GenerateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "answers.json"
        self.questions = [question(n) for n in range(1, 6)]

    def run_generate(self, answer, settings=SETTINGS):
        # One worker, so the order of calls and failures is predictable.
        with patch.object(EA, "answer_question", side_effect=answer) as mocked, \
                patch.object(EA._run_resumable, "__defaults__", (1,)), \
                contextlib.redirect_stdout(io.StringIO()):
            complete = EA.generate(self.questions, self.path, settings, pace_s=0)
        return complete, [call.args[0] for call in mocked.call_args_list]

    def test_quota_failure_keeps_saved_answers_and_a_rerun_resumes(self):
        def quota_after_two(text, *_):
            if text in ("Question 1?", "Question 2?"):
                return row(text, "A ⟦1⟧.")
            raise RuntimeError("quota")

        complete, asked = self.run_generate(quota_after_two)
        self.assertFalse(complete)
        self.assertEqual(len(asked), 4)  # stops after two failures in a row
        self.assertEqual(set(json.loads(self.path.read_text())), {"q1", "q2"})

        complete, asked = self.run_generate(lambda text, *_: row(text, "A ⟦1⟧."))
        self.assertTrue(complete)
        self.assertEqual(asked, ["Question 3?", "Question 4?", "Question 5?"])

    def test_one_bad_reply_does_not_stop_the_run(self):
        def one_failure(text, *_):
            if text == "Question 2?":
                raise RuntimeError("malformed")
            return row(text, "A ⟦1⟧.")

        complete, asked = self.run_generate(one_failure)
        self.assertFalse(complete)
        self.assertEqual(len(asked), 5)
        self.assertEqual(set(EA.load_answers(self.path)), {"q1", "q3", "q4", "q5"})

    def test_answers_from_another_prompt_are_not_mixed_in(self):
        self.run_generate(lambda text, *_: row(text, "A ⟦1⟧."))
        with self.assertRaisesRegex(ValueError, "different model, prompt"):
            self.run_generate(lambda text, *_: row(text, "B"), {**SETTINGS, "prompt": "new"})

    def test_a_reworded_question_is_answered_again(self):
        self.run_generate(lambda text, *_: row(text, "A ⟦1⟧."))
        self.questions[0]["question"] = "Question 1, reworded?"
        _, asked = self.run_generate(lambda text, *_: row(text, "A ⟦1⟧."))
        self.assertEqual(asked, ["Question 1, reworded?"])


class RouteTests(unittest.TestCase):
    """The test must search the way the app does, unless told otherwise."""

    def run_main(self, *arguments):
        with patch.object(EA.sys, "argv", ["evaluate_answers.py", "generate", *arguments]), \
                patch.object(EA, "load_dataset", return_value=[question(1)]), \
                patch.object(EA, "generate", return_value=True) as generate:
            self.assertEqual(EA.main(), 0)
        _, _, settings, pace = generate.call_args.args
        return settings, pace

    def test_by_default_the_app_chooses_route_and_passage_count(self):
        settings, pace = self.run_main()
        self.assertEqual(settings["retrieval_mode"], "adaptive")
        self.assertIsNone(settings["top_k"])
        self.assertLessEqual(3 * 60 / pace, 15)  # three requests a question, 15 a minute

    def test_a_forced_route_keeps_the_settings_of_earlier_runs(self):
        settings, pace = self.run_main("--retrieval-mode", "direct")
        self.assertEqual(set(settings), {"model", "prompt", "top_k", "retrieval_mode"})
        self.assertEqual((settings["top_k"], settings["retrieval_mode"], pace), (5, "direct", 5))

    def test_explicit_count_and_pace_win(self):
        settings, pace = self.run_main("--top-k", "7", "--pace", "2")
        self.assertEqual((settings["top_k"], pace), (7, 2))

    def test_changing_a_router_rule_changes_the_settings(self):
        before = EA.current_settings(None, "adaptive")
        with patch("config.ADAPTIVE_MIN_MARGIN", 0.0):
            self.assertNotEqual(EA.current_settings(None, "adaptive"), before)

    def test_the_route_taken_is_saved_and_reported(self):
        passages = row("", "")["passages"]
        reply = {"raw_answer": "Fact ⟦1⟧.", "insufficient_information": False}
        with patch.object(EA, "_retrieve_result",
                          return_value={"chunks": passages, "route": "expanded"}) as search, \
                patch.object(rag_engine, "ask_with_sources", return_value=reply):
            saved = EA.answer_question("Question 1?", None, "adaptive")
        search.assert_called_once_with("Question 1?", None, "adaptive")
        self.assertEqual(saved["route"], "expanded")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            EA.print_report(EA.score([question(1)], {"q1": saved}))
        self.assertIn("Search route: expanded 1", output.getvalue())


class ParallelRunTests(unittest.TestCase):
    def test_all_results_are_saved_with_several_workers(self):
        items = [{"id": f"q{n}"} for n in range(20)]
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "rows.json"
            complete = EA._run_resumable(
                items, path, {}, lambda row, item: True,
                lambda item: {"answer": item["id"]}, pace_s=0, workers=4,
            )
            rows = EA.load_answers(path)
        self.assertTrue(complete)
        self.assertEqual({key: row["answer"] for key, row in rows.items()},
                         {item["id"]: item["id"] for item in items})


class ScoreTests(unittest.TestCase):
    def score_one(self, raw, insufficient=False, **extra):
        item = question(1, **extra)
        return EA.score([item], {"q1": row(item["question"], raw, insufficient)})

    def test_expected_citation_scores_without_problems(self):
        report = self.score_one("Fact ⟦1⟧ ⟦2⟧.")
        self.assertEqual(report["counts"]["cites_expected_easy"], 1)
        self.assertEqual(report["problems"], {})

    def test_wrong_place_invented_number_and_no_citation_are_reported(self):
        self.assertIn("cites only unexpected places", self.score_one("Fact ⟦3⟧.")["problems"])
        invented = self.score_one("Fact ⟦9⟧.")
        self.assertEqual(invented["counts"]["valid_citations"], 0)
        self.assertIn("citation matches no passage", invented["problems"])
        self.assertIn("answered with no valid citation", self.score_one("Fact.")["problems"])

    def test_refusals_are_scored_both_ways(self):
        unanswerable = {"category": "unanswerable", "expected_sources": [], "match": "none"}
        self.assertEqual(
            self.score_one("Not found.", True, **unanswerable)["counts"]["unanswerable_declined"], 1,
        )
        self.assertIn(
            "answered an unanswerable question",
            self.score_one("Fact ⟦1⟧.", **unanswerable)["problems"],
        )
        self.assertIn(
            "declined, right place retrieved", self.score_one("Not found.", True)["problems"],
        )

    def test_answer_language_ignores_source_names(self):
        self.assertEqual(self.score_one("Fact ⟦1⟧.")["counts"]["same_language"], 1)
        self.assertIn("answered in the other language", self.score_one("यह तथ्य है ⟦1⟧।")["problems"])

    def test_scoring_detects_a_dropped_same_page_passage(self):
        with patch.object(EA, "align_answer_sources", side_effect=lambda t, c, h: c[:1]):
            report = self.score_one("Fact ⟦1⟧ ⟦2⟧.")
        self.assertIn("cited passage missing from sources", report["problems"])


class RawAnswerTests(unittest.TestCase):
    def test_raw_answer_is_returned_only_when_asked_for(self):
        retrieval = {
            "chunks": [{"text": "T", "page": 1, "source": "a.pdf", "distance": 0.1}],
            "queries": [], "raw_candidate_count": 1, "unique_candidate_count": 1,
            "rerank_candidate_count": 0, "timings": {},
        }
        model = Mock()
        model.models.generate_content.return_value = SimpleNamespace(
            text='{"answer": "A ⟦1⟧.", "insufficient_information": false}'
        )
        with patch.object(rag_engine, "_client", model):
            plain = rag_engine.ask_with_sources("Q?", retrieval_result=retrieval)
            with_raw = rag_engine.ask_with_sources(
                "Q?", retrieval_result=retrieval, include_raw=True,
            )
        self.assertNotIn("raw_answer", plain)
        self.assertEqual(with_raw["raw_answer"], "A ⟦1⟧.")


if __name__ == "__main__":
    unittest.main()
