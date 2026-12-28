import os

from langchain_mistralai import ChatMistralAI


def get_llm(temperature: float = 0.2) -> ChatMistralAI:
    api_key = os.environ.get("MISTRAL_API")
    if not api_key:
        raise RuntimeError("MISTRAL_API is not set. Add your Mistral API key to the .env file.")
    return ChatMistralAI(model="mistral-small-latest", temperature=temperature, api_key=api_key)
