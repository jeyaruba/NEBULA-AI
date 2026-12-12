"""
Offline tests - they need NO internet and NO Groq API key.

Run from the project folder with:
    python -m unittest discover -s tests -v
"""

import io
import os
import unittest

# Make sure the project root is importable when run from anywhere.
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src import config
from src.llm_utils import count_tokens, friendly_error, trim_history
from src.pdf_loader import load_pdf, load_pdfs
from src.rag_chain import build_inputs, format_context, retrieve, stream_answer
from src.vector_store import build_vector_store, split_documents


def make_pdf(pages):
    """Build a tiny valid PDF in memory. `pages` is a list of text strings."""
    objects = []  # each item is the body bytes of one PDF object (1-based ids)
    n = len(pages)
    # 1 = catalog, 2 = page tree, 3 = font, then (page, content) pairs
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content_id = 5 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 3 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode() if text else b""
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


def fake_upload(name, data):
    """Mimic Streamlit's UploadedFile (a BytesIO with a name)."""
    f = io.BytesIO(data)
    f.name = name
    return f


class PdfTests(unittest.TestCase):
    def test_extracts_text_and_pages(self):
        docs, warning = load_pdf(fake_upload("a.pdf", make_pdf(["Hello apples", "Second page bananas"])))
        self.assertIsNone(warning)
        self.assertEqual(len(docs), 2)
        self.assertIn("apples", docs[0].page_content)
        self.assertEqual(docs[1].metadata, {"source": "a.pdf", "page": 2})

    def test_empty_pdf_gives_warning(self):
        docs, warning = load_pdf(fake_upload("blank.pdf", make_pdf([""])))
        self.assertEqual(docs, [])
        self.assertIn("no extractable text", warning)

    def test_invalid_pdf_gives_warning(self):
        docs, warning = load_pdf(fake_upload("bad.pdf", b"this is not a pdf"))
        self.assertEqual(docs, [])
        self.assertIn("bad.pdf", warning)

    def test_mixed_files(self):
        files = [
            fake_upload("good.pdf", make_pdf(["Good content here"])),
            fake_upload("bad.pdf", b"garbage"),
        ]
        docs, warnings = load_pdfs(files)
        self.assertEqual(len(docs), 1)
        self.assertEqual(len(warnings), 1)

    def test_file_can_be_read_twice(self):
        f = fake_upload("a.pdf", make_pdf(["Repeatable text"]))
        self.assertEqual(len(load_pdf(f)[0]), 1)
        self.assertEqual(len(load_pdf(f)[0]), 1)


class RagTests(unittest.TestCase):
    def setUp(self):
        pages = [
            "The capital of France is Paris.",
            "Bananas are rich in potassium.",
            "Python is a programming language.",
        ]
        docs, _ = load_pdf(fake_upload("facts.pdf", make_pdf(pages)))
        self.chunks = split_documents(docs)
        self.store = build_vector_store(self.chunks, DeterministicFakeEmbedding(size=64))

    def test_chunking_keeps_metadata(self):
        self.assertTrue(all(c.metadata["source"] == "facts.pdf" for c in self.chunks))

    def test_long_text_is_split(self):
        from langchain_core.documents import Document
        long_doc = Document(page_content="word " * 1000, metadata={"source": "x", "page": 1})
        self.assertGreater(len(split_documents([long_doc])), 1)

    def test_retrieval_returns_k_chunks(self):
        self.assertEqual(len(retrieve(self.store, "capital of France", k=2)), 2)

    def test_k_larger_than_index_is_safe(self):
        self.assertEqual(len(retrieve(self.store, "anything", k=50)), len(self.chunks))

    def test_empty_chunks_raise(self):
        with self.assertRaises(ValueError):
            build_vector_store([], DeterministicFakeEmbedding(size=8))

    def test_full_chain_with_fake_llm(self):
        docs = retrieve(self.store, "capital of France", k=2)
        inputs, tokens = build_inputs("What is the capital of France?", docs, [])
        self.assertIn("facts.pdf", format_context(docs))
        self.assertGreater(tokens, 0)
        answer = "".join(stream_answer(FakeListChatModel(responses=["Paris."]), inputs))
        self.assertTrue(answer)


class ContextWindowTests(unittest.TestCase):
    def test_count_tokens(self):
        self.assertEqual(count_tokens(""), 0)
        self.assertGreater(count_tokens("Hello, I am building a Groq AI chatbot."), 3)
        count_tokens("text with <|endoftext|> inside")  # must not crash

    def test_old_messages_are_dropped_first(self):
        history = [
            {"role": "user", "content": "old " * 200},
            {"role": "assistant", "content": "old reply " * 200},
            {"role": "user", "content": "recent question"},
            {"role": "assistant", "content": "recent answer"},
        ]
        kept = trim_history(history, token_budget=60)
        self.assertEqual([m.content for m in kept], ["recent question", "recent answer"])

    def test_zero_budget_keeps_nothing(self):
        self.assertEqual(trim_history([{"role": "user", "content": "hi"}], 0), [])

    def test_bad_history_items_are_skipped(self):
        history = [{"role": "system", "content": "x"}, {"role": "user", "content": None}]
        self.assertEqual(trim_history(history, 1000), [])


class ErrorMessageTests(unittest.TestCase):
    def test_invalid_key_message(self):
        import httpx
        from groq import AuthenticationError
        response = httpx.Response(401, request=httpx.Request("POST", "https://api.groq.com"))
        message = friendly_error(AuthenticationError("bad", response=response, body=None))
        self.assertIn("API key", message)

    def test_connection_error_message(self):
        import httpx
        from groq import APIConnectionError
        error = APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))
        self.assertIn("internet", friendly_error(error))

    def test_unknown_error_message(self):
        self.assertIn("boom", friendly_error(RuntimeError("boom")))


class ConfigTests(unittest.TestCase):
    def test_placeholder_key_is_rejected(self):
        os.environ["GROQ_API_KEY"] = config.PLACEHOLDER_KEY
        self.assertIsNone(config.get_api_key())
        os.environ["GROQ_API_KEY"] = '  "gsk_realkey"  '
        self.assertEqual(config.get_api_key(), "gsk_realkey")
        os.environ.pop("GROQ_API_KEY")
        self.assertIsNone(config.get_api_key())


if __name__ == "__main__":
    unittest.main()
