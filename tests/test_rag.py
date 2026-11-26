import tempfile
import unittest
from pathlib import Path

from rag_core import build_retriever


class RetrieverTests(unittest.TestCase):
    def test_retriever_returns_the_most_relevant_document(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "retrieval.md").write_text(
                "Embeddings represent text as vectors for similarity search.",
                encoding="utf-8",
            )
            (directory / "graphs.md").write_text(
                "LangGraph workflows use state, nodes, and edges.",
                encoding="utf-8",
            )

            retriever = build_retriever(directory)
            results = retriever.invoke("embeddings vectors similarity")

        self.assertEqual(results[0].metadata["source"], "retrieval.md")


if __name__ == "__main__":
    unittest.main()
