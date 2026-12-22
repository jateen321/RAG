import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import indexer
import rag_engine
import retriever


class ExactChunkLookupTests(unittest.TestCase):
    def test_get_chunk_returns_text_only_for_the_requested_source(self):
        collection = Mock()
        collection.get.return_value = {
            "ids": ["doc_p0002_c003"],
            "documents": ["The complete cited paragraph."],
            "metadatas": [
                {
                    "source_name": "book.pdf",
                    "source_type": "pdf",
                    "page_number": 2,
                    "chunk_index": 3,
                }
            ],
        }
        with patch.object(indexer, "_get_collection", return_value=collection):
            passage = indexer.get_chunk("doc_p0002_c003", "BOOK.PDF")
            mismatch = indexer.get_chunk("doc_p0002_c003", "other.pdf")

        self.assertEqual(passage["text"], "The complete cited paragraph.")
        self.assertEqual(passage["page_number"], 2)
        self.assertIsNone(mismatch)

    def test_get_chunk_returns_none_for_an_unknown_id(self):
        collection = Mock()
        collection.get.return_value = {
            "ids": [],
            "documents": [],
            "metadatas": [],
        }
        with patch.object(indexer, "_get_collection", return_value=collection):
            self.assertIsNone(indexer.get_chunk("missing", "book.pdf"))

    def test_legacy_citation_resolves_only_one_exact_preview_match(self):
        preview = "The complete cited paragraph."
        collection = Mock()
        collection.get.return_value = {
            "ids": ["doc_p0002_c003", "doc_p0002_c004"],
            "documents": [preview, "A different paragraph."],
            "metadatas": [
                {
                    "source_name": "book.pdf",
                    "source_type": "pdf",
                    "page_number": 2,
                    "chunk_index": 3,
                },
                {
                    "source_name": "book.pdf",
                    "source_type": "pdf",
                    "page_number": 2,
                    "chunk_index": 4,
                },
            ],
        }
        with (
            patch.object(indexer, "_find_document_id", return_value="doc"),
            patch.object(indexer, "_get_collection", return_value=collection),
        ):
            passage = indexer.get_chunk_by_citation("book.pdf", 2, preview)

        self.assertEqual(passage["chunk_id"], "doc_p0002_c003")
        self.assertEqual(passage["text"], preview)
        collection.get.assert_called_once_with(
            where={
                "$and": [
                    {"document_id": "doc"},
                    {"page_number": 2},
                ]
            },
            include=["documents", "metadatas"],
        )

    def test_legacy_citation_refuses_ambiguous_preview_matches(self):
        preview = "Repeated text"
        collection = Mock()
        collection.get.return_value = {
            "ids": ["first", "second"],
            "documents": [preview, preview],
            "metadatas": [
                {"source_name": "book.pdf", "page_number": 2},
                {"source_name": "book.pdf", "page_number": 2},
            ],
        }
        with (
            patch.object(indexer, "_find_document_id", return_value="doc"),
            patch.object(indexer, "_get_collection", return_value=collection),
        ):
            passage = indexer.get_chunk_by_citation("book.pdf", 2, preview)

        self.assertIsNone(passage)


class CitationIdentityTests(unittest.TestCase):
    def test_retriever_exposes_the_stable_chroma_chunk_id(self):
        embedding_client = Mock()
        embedding_client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1, 0.2])]
        )
        collection = Mock()
        collection.count.return_value = 1
        collection.query.return_value = {
            "ids": [["doc_p0002_c003"]],
            "documents": [["The complete cited paragraph."]],
            "metadatas": [[{
                "source_name": "book.pdf",
                "source_type": "pdf",
                "page_number": 2,
            }]],
            "distances": [[0.12]],
        }
        chroma_client = Mock()
        chroma_client.get_collection.return_value = collection

        with (
            patch.object(retriever, "_client", embedding_client),
            patch.object(
                retriever.chromadb,
                "PersistentClient",
                return_value=chroma_client,
            ),
        ):
            result = retriever.retrieve("question", top_k=1)

        self.assertEqual(result[0]["chunk_id"], "doc_p0002_c003")

    def test_rag_response_preserves_the_retrieved_chunk_id(self):
        chunk = {
            "chunk_id": "doc_p0002_c003",
            "text": "The complete cited paragraph.",
            "page": 2,
            "source": "book.pdf",
            "distance": 0.12,
            "source_type": "pdf",
        }
        model_client = Mock()
        model_client.models.generate_content.return_value = SimpleNamespace(
            text='{"answer":"Answer","insufficient_information":false}'
        )
        retrieval = {
            "chunks": [chunk], "queries": ["question"],
            "raw_candidate_count": 1, "unique_candidate_count": 1,
            "rerank_candidate_count": 1, "timings": {},
        }
        with (
            patch.object(rag_engine, "retrieve_context", return_value=retrieval),
            patch.object(rag_engine, "_client", model_client),
        ):
            result = rag_engine.ask_with_sources("question", top_k=1)

        self.assertEqual(result["sources"][0]["chunk_id"], "doc_p0002_c003")

    def test_prompt_image_is_sent_as_a_generation_part(self):
        chunk = {
            "chunk_id": "doc_p0002_c003",
            "text": "The complete cited paragraph.",
            "page": 2,
            "source": "book.pdf",
            "distance": 0.12,
            "source_type": "pdf",
        }
        model_client = Mock()
        model_client.models.generate_content.return_value = SimpleNamespace(
            text='{"answer":"Image-aware answer","insufficient_information":false}'
        )
        retrieval = {
            "chunks": [chunk], "queries": ["Explain this diagram"],
            "raw_candidate_count": 1, "unique_candidate_count": 1,
            "rerank_candidate_count": 1, "timings": {},
        }
        with (
            patch.object(rag_engine, "retrieve_context", return_value=retrieval),
            patch.object(rag_engine, "_client", model_client),
        ):
            rag_engine.ask_with_sources(
                "Explain this diagram",
                image_data=b"image bytes",
                image_mime_type="image/png",
            )

        request = model_client.models.generate_content.call_args.kwargs
        user_content = request["contents"][-1]
        self.assertEqual(user_content.parts[1].inline_data.mime_type, "image/png")
        self.assertEqual(user_content.parts[1].inline_data.data, b"image bytes")


class PromptLanguageContractTests(unittest.TestCase):
    CHUNKS = [{"source": "book.pdf", "page": 1, "text": "भाग्य का अर्थ"}]

    def test_the_language_line_comes_after_the_passages_and_question(self):
        for question, expected in (
            ("Hi, what is Bhagya?", "ANSWER LANGUAGE: English."),
            ("भाग्य क्या है?", "ANSWER LANGUAGE: Hindi, in Devanagari"),
            ("Bhagya kya hai?", "ANSWER LANGUAGE: Hinglish"),
        ):
            with self.subTest(question=question):
                message = rag_engine._build_user_message(self.CHUNKS, question)
                self.assertGreater(message.index(expected), message.index(question))
                self.assertGreater(message.index(expected), message.index("भाग्य का अर्थ"))

    def test_the_answer_field_asks_for_citations(self):
        # Without this, 7 of 20 repeated answers had no citation (FINDINGS §91).
        answer = rag_engine._ANSWER_SCHEMA["properties"]["answer"]
        self.assertIn("⟦1⟧", answer["description"])

    def test_rule_3_defers_to_the_language_line(self):
        self.assertIn('Follow the "ANSWER LANGUAGE" line', rag_engine.SYSTEM_PROMPT)
        self.assertIn('Follow the "ANSWER LANGUAGE" line', rag_engine.WEB_SEARCH_PROMPT)


class BlankAnswerTests(unittest.TestCase):
    @staticmethod
    def response(answer, insufficient):
        return SimpleNamespace(text=json.dumps(
            {"answer": answer, "insufficient_information": insufficient},
        ))

    def test_a_blank_refusal_is_said_in_the_answer_language(self):
        for question, expected in (
            ("What is insulin?", "do not contain enough"), ("इंसुलिन क्या है?", "पर्याप्त जानकारी नहीं"),
            ("Insulin kya hai?", "kaafi jankari nahi"), ("What is insulin? Answer in Hindi.", "पर्याप्त"),
            ("Insulin", "do not contain enough"),
        ):
            with self.subTest(question=question):
                answer, insufficient = rag_engine._document_answer(
                    self.response(" ", True), question,
                )
                self.assertIn(expected, answer)
                self.assertTrue(insufficient)

    def test_a_blank_answer_that_claims_to_be_sufficient_is_still_an_error(self):
        with self.assertRaises(RuntimeError):
            rag_engine._document_answer(self.response("", False), "What is insulin?")


class PromptCitationContractTests(unittest.TestCase):
    def test_citations_use_one_passage_number_each(self):
        prompt = rag_engine.SYSTEM_PROMPT

        self.assertIn("4. <citation_rules>", prompt)
        self.assertIn('written exactly as "⟦3⟧"', prompt)
        self.assertIn("exactly one number inside each", prompt)
        self.assertIn("Never use a number that no supplied passage has", prompt)
        self.assertIn("The numbers belong to the current question only", prompt)
        self.assertIn('copy that message\'s "⟦source, locator⟧" citation exactly', prompt)
        self.assertIn('Do not use "[1]"', prompt)

    def test_passages_are_numbered_for_answers_but_not_for_images(self):
        chunks = [
            {"text": "First", "page": 1, "source": "a.pdf"},
            {"text": "Second", "page": 2, "source": "b.pdf"},
        ]

        prompt = rag_engine._build_user_message(chunks, "Question?")
        self.assertIn("⟦1⟧ [a.pdf · पृष्ठ 1 / Page 1]:\nFirst", prompt)
        self.assertIn("⟦2⟧ [b.pdf · पृष्ठ 2 / Page 2]:\nSecond", prompt)
        self.assertNotIn("⟦1⟧", rag_engine.image_prompt_for_context("Draw it", chunks))

    def test_numbered_answer_is_returned_with_named_citations(self):
        chunks = [
            {"chunk_id": f"c{page}", "text": "Text", "page": page,
             "source": "book.pdf", "distance": 0.1, "source_type": "pdf"}
            for page in (5, 6, 7)
        ]
        retrieval = {
            "chunks": chunks, "queries": ["q"], "raw_candidate_count": 3,
            "unique_candidate_count": 3, "rerank_candidate_count": 0, "timings": {},
        }
        model = Mock()
        model.models.generate_content.return_value = SimpleNamespace(
            text='{"answer": "A ⟦3⟧. B ⟦1⟧.", "insufficient_information": false}'
        )
        with patch.object(rag_engine, "_client", model):
            result = rag_engine.ask_with_sources("Question?", retrieval_result=retrieval)

        self.assertEqual(result["answer"], "A ⟦book.pdf, Page 7⟧. B ⟦book.pdf, Page 5⟧.")
        self.assertEqual([s["chunk_id"] for s in result["sources"]], ["c7", "c5"])


if __name__ == "__main__":
    unittest.main()
