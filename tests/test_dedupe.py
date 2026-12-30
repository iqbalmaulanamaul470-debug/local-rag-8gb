import unittest

from local_rag_8gb.dedupe import content_hash, dedupe_chunks, normalize_text


class DedupeTests(unittest.TestCase):
    def test_exact_duplicate_removed(self):
        chunks = [
            {"text": "  Hello   world\n\n\n", "metadata": {"source": "a"}},
            {"text": "Hello world", "metadata": {"source": "b"}},
        ]
        out, removed = dedupe_chunks(chunks)
        self.assertEqual(len(out), 1)
        self.assertEqual(removed, 1)

    def test_normalize_text(self):
        self.assertEqual(normalize_text("A\r\nB\n\nC"), "A\nB\n\nC")


if __name__ == "__main__":
    unittest.main()
