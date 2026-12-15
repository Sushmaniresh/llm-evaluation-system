"""Step 2: embed the chunks and put them in a vector store.

InMemoryVectorStore keeps everything in RAM, which is fine for one small PDF.
A production system would use a real vector database (Pinecone, pgvector...).
"""
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from rag.file_reader import extract_paragraphs

load_dotenv()

PDF_PATH = "pdfs/Penguins_ACL.pdf"
EMBEDDING_MODEL = "text-embedding-3-large"


@lru_cache(maxsize=1)
def get_vector_store() -> InMemoryVectorStore:
    """Build the index once and reuse it (lru_cache), instead of re-embedding on every import."""
    store = InMemoryVectorStore(OpenAIEmbeddings(model=EMBEDDING_MODEL))
    chunks = extract_paragraphs(PDF_PATH)
    store.add_texts(texts=chunks)
    print(f"Indexed {len(chunks)} chunks from {PDF_PATH}")
    return store
