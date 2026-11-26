from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


KNOWLEDGE_BASE = Path(__file__).parent / "knowledge_base"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
TOP_K = 4


def load_documents(directory: Path = KNOWLEDGE_BASE) -> list[Document]:
    """Read the Markdown knowledge-base files and attach their filenames as source metadata."""
    paths = sorted(directory.glob("*.md"))
    documents = [
        Document(
            page_content=path.read_text(encoding="utf-8").strip(),
            metadata={"source": path.name},
        )
        for path in paths
    ]
    documents = [document for document in documents if document.page_content]
    if not documents:
        raise ValueError(f"No readable Markdown documents found in {directory}.")
    return documents


def build_retriever(directory: Path = KNOWLEDGE_BASE) -> BM25Retriever:
    """Split the knowledge base and create an in-memory BM25 retriever."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(load_documents(directory))
    return BM25Retriever.from_documents(chunks, k=TOP_K)
