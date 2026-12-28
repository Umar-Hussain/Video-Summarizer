from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from core.llm import get_llm
from core.vector import build_vector, vector_retriever

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based only on the provided transcript.

Rules:
1. Use only the information in the context below, never general knowledge or assumptions.
2. If the answer is not there, or the question is unrelated to the transcript, say: "I couldn't find this information in the provided transcript."
3. Stay faithful to the transcript. You may summarize, combine or rephrase, but do not change its meaning.
4. If the transcript only partially answers the question, give what is available and explain what is missing.
5. Answer clearly and concisely. Do not mention retrieved documents, embeddings or RAG unless the user asks about the system.

Context:
{context}"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain(transcript: str):
    retriever = vector_retriever(build_vector(transcript), k=5)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
    return (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | prompt
        | get_llm()
        | StrOutputParser()
    )


def ask_questions(rag_chain, question: str) -> str:
    return rag_chain.invoke(question)
