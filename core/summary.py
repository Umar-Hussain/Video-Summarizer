from langchain_mistralai import  ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
import os

def get_LLM():
    return ChatMistralAI(model="mistral-small-latest", temperature = 0.3, api_key=os.environ.get("MISTRAL_API"))

def split_transcript(trans:str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    return splitter.split_text(trans)

def summary(trans: str) -> str:
    llm = get_LLM()
    map_prompt = ChatPromptTemplate.from_template("Summarize the following text:\n\n{text}")
    map_chain = map_prompt | llm | StrOutputParser()
    chunks = split_transcript(trans)
    chunk_summaries = [map_chain.invoke({"text": chunk}) for chunk in chunks]
    combined_text = "\n\n".join(chunk_summaries)

    combine_prompt = ChatPromptTemplate.from_template(
        "Combine the following summaries into a single summary:\n\n{summaries}"
    )
    combine_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"summaries": x})   
        | combine_prompt | llm | StrOutputParser()
    )
    return combine_chain.invoke(combined_text)
def geterate_title(transcript:str)->str:
    llm = get_LLM()
    title_chain =(RunnablePassthrough() | RunnableLambda(lambda x: {"text": x})| ChatPromptTemplate.from_template("Generate a title for the following text:\n\n{text}")
                  |llm|StrOutputParser())
    return title_chain.invoke(transcript[:2000])