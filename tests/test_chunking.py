import unittest

from local_rag_8gb.chunking import adaptive_chunks


class ChunkingTests(unittest.TestCase):
    def test_long_text_produces_chunks(self):
        text = "\n\n".join(["Ini paragraf contoh yang cukup panjang." * 20] * 30)
        chunks = adaptive_chunks(text, "test.md", target_tokens=200, max_tokens=400, min_tokens=80, overlap_tokens=40)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(c["text"].strip() for c in chunks))
        self.assertEqual([c["metadata"]["chunk_index"] for c in chunks], list(range(len(chunks))))

    def test_markdown_sections_are_kept_together(self):
        text = "# Bagian A\n\n" + ("Konten A " * 40) + "\n\n# Bagian B\n\n" + ("Konten B " * 40)
        chunks = adaptive_chunks(text, "test.md", target_tokens=300, max_tokens=600, min_tokens=100, overlap_tokens=50)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any("Bagian A" in c["text"] for c in chunks))
        self.assertTrue(any("Bagian B" in c["text"] for c in chunks))


if __name__ == "__main__":
    unittest.main()
