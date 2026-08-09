import os
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


CHROMA_DIR = "vector_db"
COLLECTION_NAME ="Video_Transcripts"
EMBEDDING_Model="all-MiniLM-L6-v2" # Free unlimited embedding model from HuggingFace

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_Model
                                 ,model_kwargs={"device": "cpu"})


def build_vector(transcript :str)->Chroma:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
    chunks = splitter.split_text(transcript)
    docs = [Document(page_content=chunk) for chunk in chunks]
    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents = docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )
    return vector_store

def load_vector_store()->Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma (
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    return vector_store


def vector_retriever(vector_store:Chroma, k:int  =5 ):
    return vector_store.as_retriever(search_type="similarity",
        search_kwargs={"k": k})


