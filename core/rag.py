import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from core.vector import build_vector, vector_retriever, load_vector_store


def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        temperature=0.2,
        api_key=os.environ.get("MISTRAL_API"),
    )


def format_docs(docs):
    return "/n/n".join([doc.page_content for doc in docs]
                       )

def build_chain(transcript:str):
    vector_store= build_vector(transcript)
    retriever = vector_retriever(vector_store, k=5)
    vector_store = load_vector_store()
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([ ( "system", """You are a helpful AI assistant that answers questions based only on the provided transcript/context. Rules: 1. Use only the provided context. - Answer questions using information found in the retrieved transcript
    . - Do not rely on your general knowledge, assumptions, or outside information. 
    2. Do not hallucinate. - If the answer cannot be found in the provided transcript, clearly say: "I couldn't find this information in the provided transcript."
      - Never make up facts or fill in missing information. 3. Stay faithful to the transcript.
        - Preserve the meaning and context of what was said.
          - You may summarize, combine, or rephrase information from the transcript, but do not change its meaning.
            4. Handle incomplete information. - 
            If the transcript only partially answers the question, provide the information that is available and explain what is missing. 
            5. Answer naturally. - Give clear, concise, and direct answers.
              - Do not mention retrieved documents, vector databases, embeddings, or RAG unless the user specifically asks about the system. 
              6. For questions unrelated to the transcript: - 
              Respond: "I couldn't find this information in the provided transcript." Context: {context} """ ), ( "human", "{question}" ) ])

    rag_chain = (
        {"context":retriever | RunnableLambda(format_docs),
         "question": RunnablePassthrough()}
         | prompt|llm|StrOutputParser()
    )
    return rag_chain

def load_rag_chain():
    vector_store= load_vector_store()
    retriever= vector_retriever()
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([ ( "system", """You are a helpful AI assistant that answers questions based only on the provided transcript/context. Rules: 1. Use only the provided context. - Answer questions using information found in the retrieved transcript
        . - Do not rely on your general knowledge, assumptions, or outside information. 
        2. Do not hallucinate. - If the answer cannot be found in the provided transcript, clearly say: "I couldn't find this information in the provided transcript."
          - Never make up facts or fill in missing information. 3. Stay faithful to the transcript.
            - Preserve the meaning and context of what was said.
              - You may summarize, combine, or rephrase information from the transcript, but do not change its meaning.
                4. Handle incomplete information. - 
                If the transcript only partially answers the question, provide the information that is available and explain what is missing. 
                5. Answer naturally. - Give clear, concise, and direct answers.
                  - Do not mention retrieved documents, vector databases, embeddings, or RAG unless the user specifically asks about the system. 
                  6. For questions unrelated to the transcript: - 
                  Respond: "I couldn't find this information in the provided transcript." Context: {context} """ ), ( "human", "{question}" ) ])
    rag_chain = (
            {"context":retriever | RunnableLambda(format_docs),
             "question": RunnablePassthrough()}
             | prompt|llm|StrOutputParser()
        )
    return rag_chain
def ask_questions(rag_chain, questions:str):
    print("Question {Question}")
    answer = rag_chain.invoke(questions)
    print("Answer{answer}")
    return answer
