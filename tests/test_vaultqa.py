import ast
import json
import os
import re
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

import rag


def _load_app_helpers():
    """Load pure helper functions from app.py without executing top-level UI code."""
    with open(os.path.join(os.path.dirname(__file__), "..", "app.py"), encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    wanted = {"_sanitize_filename", "_unique_path", "_serialize_docs"}
    ns = {"os": os, "re": re}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module([node], type_ignores=[]), "app.py", "exec"), ns)
    return ns


class TestTextAndScoring(unittest.TestCase):
    def test_clean_text(self):
        raw = "  Title\x00   here  \n\n\n\n   Line   two\t\t3  "
        self.assertEqual(rag._clean_text(raw), "Title here\n\nLine two 3")

    def test_l2_sq_to_similarity(self):
        self.assertAlmostEqual(rag._l2_sq_to_similarity(0.0), 1.0)
        self.assertAlmostEqual(rag._l2_sq_to_similarity(1.0), 0.5)
        self.assertAlmostEqual(rag._l2_sq_to_similarity(2.0), 0.0)
        self.assertEqual(rag._l2_sq_to_similarity(-0.5), 1.0)
        self.assertEqual(rag._l2_sq_to_similarity(3.0), 0.0)

    def test_strip_repeated_lines_removes_boilerplate_only(self):
        pages = [
            "CONFIDENTIAL HEADER\nUnique content on page 1\nPage footer\nGroup 12",
            "CONFIDENTIAL HEADER\nUnique content on page 2\nPage footer",
            "CONFIDENTIAL HEADER\nUnique content on page 3\nPage footer",
            "CONFIDENTIAL HEADER\nUnique content on page 4\nPage footer",
            "CONFIDENTIAL HEADER\nUnique content on page 5\nPage footer\nGroup 12",
        ]
        cleaned = rag._strip_repeated_lines(pages)
        for c in cleaned:
            self.assertNotIn("CONFIDENTIAL HEADER", c)
            self.assertNotIn("Page footer", c)
        self.assertIn("Group 12", cleaned[0])
        self.assertIn("Group 12", cleaned[4])
        self.assertIn("Unique content on page 3", cleaned[2])


class TestChunkingAndDedup(unittest.TestCase):
    def test_adaptive_chunking_slide_and_dedup(self):
        docs = [
            Document(page_content="Intro slide", metadata={"source": "deck.pdf", "page": 0}),
            Document(page_content="Intro   slide", metadata={"source": "deck.pdf", "page": 1}),
            Document(page_content="Second slide details", metadata={"source": "deck.pdf", "page": 2}),
        ]
        chunks = rag._chunk_documents(docs)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(c.metadata["chunk_type"] == "slide" for c in chunks))

    def test_adaptive_chunking_dense_prose(self):
        text = (
            "Paragraph one about clean energy and emissions. " * 25
            + "\n\n## Section Two\n"
            + "Paragraph two covering recycling and waste sorting. " * 25
        )
        chunks = rag._chunk_documents(
            [Document(page_content=text, metadata={"source": "report.pdf", "page": 0})]
        )
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.metadata["chunk_type"] == "prose" for c in chunks))

    def test_dedupe_near_duplicates(self):
        d1 = Document(
            page_content="Individuals should minimize electricity wastage and switch off appliances when unused.",
            metadata={"source": "a.pdf", "page": 0},
        )
        d2 = Document(
            page_content="Individuals should minimize electricity wastage and switch off appliances when unused today.",
            metadata={"source": "a.pdf", "page": 1},
        )
        d3 = Document(
            page_content="Cycling and walking are green transportation practices for short trips.",
            metadata={"source": "a.pdf", "page": 2},
        )
        deduped = rag._dedupe_near_duplicates([d1, d2, d3], threshold=0.80)
        self.assertEqual([d.metadata["page"] for d in deduped], [0, 2])


class TestRewriteHeuristic(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"role": "user", "content": "How can individuals prevent air pollution?"},
            {"role": "assistant", "content": "Use public transport."},
        ]

    def test_no_history_skips_rewrite(self):
        self.assertFalse(rag._needs_rewrite("And water?", []))

    def test_followups_trigger_rewrite(self):
        for q in [
            "What about water?",
            "And solid waste?",
            "Why is it important?",
            "Tell me more about those practices.",
            "More details",
        ]:
            self.assertTrue(rag._needs_rewrite(q, self.history), f"Expected rewrite for: {q}")

    def test_standalone_skips_rewrite(self):
        for q in [
            "Who prepared this presentation?",
            "What is this document about?",
            "What are the preventive measures for water pollution?",
            "Summarize the solid waste guidelines in the report.",
        ]:
            self.assertFalse(rag._needs_rewrite(q, self.history), f"Expected skip for: {q}")


class TestIndexManifest(unittest.TestCase):
    def test_index_is_stale_checks_version_and_files(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = os.path.join(td, "data")
            idx_root = os.path.join(td, "idx")
            os.makedirs(data_dir)
            pdf_path = os.path.join(data_dir, "sample.pdf")
            with open(pdf_path, "wb") as f:
                f.write(b"%PDF-1.4 sample")

            with patch.object(rag, "DATA_DIR", data_dir), patch.object(rag, "INDEX_ROOT", idx_root):
                self.assertFalse(rag.index_exists("nomic-embed-text:latest"))
                self.assertFalse(rag.index_is_stale("nomic-embed-text:latest"))

                mdir = rag.index_path("nomic-embed-text:latest")
                os.makedirs(mdir)
                open(os.path.join(mdir, "index.faiss"), "wb").close()

                # Missing manifest -> stale
                self.assertTrue(rag.index_is_stale("nomic-embed-text:latest"))

                # Matching manifest -> fresh
                with open(rag._manifest_file("nomic-embed-text:latest"), "w") as f:
                    json.dump(rag._expected_manifest("nomic-embed-text:latest"), f)
                self.assertFalse(rag.index_is_stale("nomic-embed-text:latest"))

                # Outdated version -> stale
                stale_manifest = rag._expected_manifest("nomic-embed-text:latest")
                stale_manifest["version"] -= 1
                with open(rag._manifest_file("nomic-embed-text:latest"), "w") as f:
                    json.dump(stale_manifest, f)
                self.assertTrue(rag.index_is_stale("nomic-embed-text:latest"))


class TestHybridDocumentFilter(unittest.TestCase):
    def _mock_store(self):
        docs = [
            Document(page_content="Solar heaters conserve electricity.", metadata={"source": "energy.pdf", "page": 0}),
            Document(page_content="Solar panels reduce fossil fuel usage.", metadata={"source": "energy.pdf", "page": 1}),
            Document(page_content="Recycle plastic and segregate waste.", metadata={"source": "waste.pdf", "page": 0}),
        ]
        bm25 = BM25Okapi([rag._tokenize(d.page_content) for d in docs])
        keys = [rag._doc_key(d) for d in docs]
        fake_faiss = MagicMock()

        def fake_search(query, k=4, filter=None, fetch_k=20):
            out = []
            for d in docs:
                if filter is None or filter(d.metadata):
                    out.append((d, 0.4))
            return out[:k]

        fake_faiss.similarity_search_with_score.side_effect = fake_search
        return rag.HybridStore(faiss_db=fake_faiss, docs=docs, bm25=bm25, doc_keys=keys)

    def test_indexed_sources(self):
        store = self._mock_store()
        self.assertEqual(rag.indexed_sources(store), ["energy.pdf", "waste.pdf"])

    def test_hybrid_retrieve_filters_by_source(self):
        store = self._mock_store()
        res = rag._hybrid_retrieve("solar waste", store, k=5, use_rerank=False, sources=["waste.pdf"])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].metadata["source"], "waste.pdf")

    def test_ask_empty_sources_message(self):
        store = self._mock_store()
        stream, matched, rejected = rag.ask("solar", store, "phi4-mini:latest", sources=[])
        self.assertIn("No documents selected", "".join(stream))
        self.assertEqual(matched, [])
        self.assertEqual(rejected, [])


class TestAppHelpersAndSmoke(unittest.TestCase):
    def test_sanitize_filename_and_unique_path(self):
        helpers = _load_app_helpers()
        sanitize = helpers["_sanitize_filename"]
        unique_path = helpers["_unique_path"]

        self.assertEqual(sanitize("../../secret/report?.pdf"), "report.pdf")
        self.assertEqual(sanitize("my:bad*file<name>.PDF"), "my_bad_file_name.pdf")
        self.assertEqual(sanitize("   ...   .pdf"), "document.pdf")
        self.assertEqual(sanitize("plain_name.txt"), "plain_name.pdf")
        self.assertEqual(sanitize(r"C:\Users\foo\notes (1).pdf"), "notes (1).pdf")

        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "report.pdf"), "w").close()
            open(os.path.join(td, "report_1.pdf"), "w").close()
            _, final = unique_path(td, "report.pdf")
            self.assertEqual(final, "report_2.pdf")

    def test_serialize_docs_preserves_full_text_and_metadata(self):
        helpers = _load_app_helpers()
        long_text = "A" * 520
        doc = Document(
            page_content=long_text,
            metadata={"source": "data/test.pdf", "page": 3, "similarity": 0.77, "ref": 2, "match_type": "hybrid"},
        )
        ser = helpers["_serialize_docs"]([doc])[0]
        self.assertEqual(len(ser["text"]), 520)
        self.assertEqual(ser["source"], "test.pdf")
        self.assertEqual(ser["page"], 4)
        self.assertEqual(ser["ref"], 2)
        self.assertEqual(ser["match_type"], "hybrid")

    def test_streamlit_apptest_smoke(self):
        from streamlit.testing.v1 import AppTest
        app_file = os.path.join(os.path.dirname(__file__), "..", "app.py")
        at = AppTest.from_file(app_file, default_timeout=30).run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual([e.value for e in at.error], [])


if __name__ == "__main__":
    unittest.main()
