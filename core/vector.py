import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHROMA_DIR = "vector_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Free local embedding model from HuggingFace


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})


def build_vector(transcript: str) -> Chroma:
    """
    Index one transcript in a collection of its own, so chat never retrieves
    text from a different video. Processing the same video again reuses it.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
    chunks = splitter.split_text(transcript)
    digest = hashlib.sha256(transcript.encode("utf-8")).hexdigest()[:32]
    return Chroma.from_documents(
        documents=[Document(page_content=chunk) for chunk in chunks],
        ids=[f"{digest}-{i}" for i in range(len(chunks))],
        embedding=get_embeddings(),
        collection_name=f"transcript-{digest}",
        persist_directory=CHROMA_DIR,
    )


def vector_retriever(vector_store: Chroma, k: int = 5):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
