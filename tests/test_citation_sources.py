"""Regression tests for citation/source alignment across follow-up turns."""

import tempfile
import unittest
from pathlib import Path

from citation_sources import align_answer_sources, resolve_numbered_citations
from conversation_memory import needs_contextualization
from conversation_store import get_conversation, get_recent_history, record_exchange


class CitationSourceAlignmentTests(unittest.TestCase):
    def test_historical_sources_replace_unrelated_follow_up_retrieval(self):
        current = [{
            "chunk_id": "milk",
            "source": "YouTube: Milk lesson [abc]",
            "timestamp": "16:46",
            "source_type": "youtube",
        }]
        historical = [
            {
                "chunk_id": "health-page",
                "page": 228,
                "source": "सम्पूर्ण-चाणक्य-नीति.pdf",
                "source_type": "pdf",
            },
            {
                "chunk_id": "health-video",
                "source": "YouTube: Health vlog [xyz]",
                "video_title": "Health vlog",
                "timestamp": "8:30",
                "source_type": "youtube",
            },
        ]
        answer = (
            "स्वास्थ्य सलाह ⟦सम्पूर्ण-चाणक्य-नीति.pdf, पृष्ठ 228 / Page 228⟧ "
            "और अभ्यास ⟦Health vlog, Timestamp 8:30⟧।"
        )

        self.assertEqual(
            [source["chunk_id"] for source in align_answer_sources(answer, current, historical)],
            ["health-page", "health-video"],
        )

    def test_current_sources_remain_when_answer_has_no_matchable_citation(self):
        current = [{"chunk_id": "current", "source": "book.pdf", "page": 1}]

        self.assertEqual(align_answer_sources("Answer without a citation.", current), current)

    def test_language_only_instruction_is_a_context_dependent_follow_up(self):
        history = [{"role": "user", "parts": [{"text": "How can I improve my health?"}]}]

        self.assertTrue(needs_contextualization("explain in hindia", history))

    def test_stored_follow_up_recovers_cited_sources_from_prior_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "conversations.sqlite3"
            source = {
                "chunk_id": "health-page",
                "page": 228,
                "source": "health.pdf",
                "source_type": "pdf",
            }
            conversation_id = record_exchange(
                database,
                None,
                "How can I improve my health?",
                "Advice ⟦health.pdf, Page 228⟧.",
                [source],
                0.1,
            )
            record_exchange(
                database,
                conversation_id,
                "explain in hindia",
                "सलाह ⟦health.pdf, पृष्ठ 228 / Page 228⟧।",
                [{
                    "chunk_id": "unrelated",
                    "source": "milk-video",
                    "timestamp": "16:46",
                    "source_type": "youtube",
                }],
                0.1,
            )

            conversation = get_conversation(database, conversation_id)
            self.assertEqual(
                [item["chunk_id"] for item in conversation["exchanges"][1]["sources"]],
                ["health-page"],
            )
            history = get_recent_history(database, conversation_id)
            self.assertEqual(history[1]["sources"], [source])


NUMBERED_SOURCES = [
    {"chunk_id": "pdf", "source": "panchatantra.pdf", "page": 82, "source_type": "pdf"},
    {"chunk_id": "txt", "source": "notes.md", "page": 4, "source_type": "markdown"},
    {
        "chunk_id": "video",
        "source": "YouTube: Milk lesson [abc]",
        "timestamp": "16:46",
        "source_type": "youtube",
    },
]


class NumberedCitationTests(unittest.TestCase):
    def test_each_source_type_becomes_its_canonical_label(self):
        answer, _ = resolve_numbered_citations("A ⟦1⟧. B ⟦2⟧. C ⟦3⟧.", NUMBERED_SOURCES)

        self.assertEqual(
            answer,
            "A ⟦panchatantra.pdf, Page 82⟧. B ⟦notes.md, Document section 4⟧. "
            "C ⟦YouTube: Milk lesson [abc], Timestamp 16:46⟧.",
        )

    def test_rewritten_citations_round_trip_through_alignment(self):
        answer, _ = resolve_numbered_citations("Fact ⟦3⟧ then ⟦1⟧.", NUMBERED_SOURCES)

        self.assertEqual(
            [source["chunk_id"] for source in align_answer_sources(answer, NUMBERED_SOURCES)],
            ["video", "pdf"],
        )

    def test_lists_and_ranges_expand_to_one_marker_per_passage(self):
        self.assertEqual(
            resolve_numbered_citations("⟦1, 3⟧", NUMBERED_SOURCES)[0],
            "⟦panchatantra.pdf, Page 82⟧ ⟦YouTube: Milk lesson [abc], Timestamp 16:46⟧",
        )
        self.assertEqual(
            resolve_numbered_citations("⟦1-2⟧", NUMBERED_SOURCES)[0],
            "⟦panchatantra.pdf, Page 82⟧ ⟦notes.md, Document section 4⟧",
        )

    def test_out_of_range_number_stays_visible_and_unverified(self):
        answer, _ = resolve_numbered_citations("Claim ⟦2, 9⟧ and ⟦0⟧.", NUMBERED_SOURCES)

        self.assertEqual(answer, "Claim ⟦notes.md, Document section 4⟧ ⟦9⟧ and ⟦0⟧.")
        self.assertEqual(
            [source["chunk_id"] for source in align_answer_sources(answer, NUMBERED_SOURCES)],
            ["txt"],
        )

    def test_named_legacy_citation_is_left_untouched(self):
        answer = "Old ⟦panchatantra.pdf, पृष्ठ 82 / Page 82⟧."

        self.assertEqual(resolve_numbered_citations(answer, NUMBERED_SOURCES)[0], answer)

    def test_the_exact_cited_chunk_wins_over_another_on_the_same_page(self):
        same_page = [
            {"chunk_id": "top", "source": "book.pdf", "page": 7, "source_type": "pdf"},
            {"chunk_id": "bottom", "source": "book.pdf", "page": 7, "source_type": "pdf"},
        ]
        answer, ordered = resolve_numbered_citations("Fact ⟦2⟧.", same_page)

        self.assertEqual(
            [source["chunk_id"] for source in align_answer_sources(answer, ordered)],
            ["bottom"],
        )

    def test_two_cited_chunks_of_one_page_are_both_kept(self):
        page = [
            {"chunk_id": name, "source": "book.pdf", "page": 7, "source_type": "pdf"}
            for name in ("a", "b", "uncited")
        ]
        answer, cited = resolve_numbered_citations("Fact ⟦2⟧ ⟦1⟧.", page)
        aligned = align_answer_sources(answer, cited, page)

        self.assertEqual(answer, "Fact ⟦book.pdf, Page 7⟧.")
        self.assertEqual([source["chunk_id"] for source in aligned], ["b", "a"])
        # Reloading a conversation aligns the stored list again.
        self.assertEqual(align_answer_sources(answer, aligned), aligned)

    def test_hour_long_video_timestamp_round_trips(self):
        video = [{
            "chunk_id": "late", "source": "YouTube: Lecture [x]",
            "timestamp": "1:00:22", "source_type": "youtube",
        }, {"chunk_id": "other", "source": "book.pdf", "page": 1}]
        answer, ordered = resolve_numbered_citations("Fact ⟦1⟧.", video)

        self.assertEqual(
            [source["chunk_id"] for source in align_answer_sources(answer, ordered)],
            ["late"],
        )

    def test_devanagari_digits_are_read(self):
        self.assertEqual(
            resolve_numbered_citations("तथ्य ⟦१⟧।", NUMBERED_SOURCES)[0],
            "तथ्य ⟦panchatantra.pdf, Page 82⟧।",
        )


if __name__ == "__main__":
    unittest.main()
