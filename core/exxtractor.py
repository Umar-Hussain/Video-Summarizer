from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
# We will mainly extract actions, decisions and questions.


def get_LLM():
    return ChatMistralAI(
        model="mistral-small-latest",
        temperature=0.2,
        api_key=os.environ.get("MISTRAL_API"),
    )


def build_chain(sys_prompt: str):
    llm = get_LLM()
    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages(
            [("system", sys_prompt), ("human", "{text}")]
        )
        | llm
        | StrOutputParser()
    )


def extract_actions(transcript: str) -> str:
    sys_prompt = (
        "You are an assistant that extracts action items from meeting transcripts.\n\n"
        "For each action item found, extract:\n"
        "- Task: a clear, concise description of the action\n"
        "- Owner: who is responsible for it (write 'Unassigned' if not specified)\n"
        "- Deadline: the due date if mentioned (write 'None mentioned' if not specified)\n\n"
        "Format your response as a numbered list, one entry per action, using this exact structure:\n\n"
        "1. Task: <description>\n"
        "   Owner: <name or 'Unassigned'>\n"
        "   Deadline: <date or 'None mentioned'>\n\n"
        "If there are no action items in the transcript, respond only with: 'No action items found.'"
    )
    chain = build_chain(sys_prompt)
    return chain.invoke(transcript)


def extract_decisions(transcript: str) -> str:
    sys_prompt = (
        "You are an assistant that extracts decisions made during meeting transcripts.\n\n"
        "For each decision found, extract:\n"
        "- Decision: what was decided\n"
        "- Made by: who made or proposed the decision (write 'Unclear' if not specified)\n"
        "- Context: a brief note on why the decision was made, if mentioned\n\n"
        "Format your response as a numbered list, one entry per decision, using this exact structure:\n\n"
        "1. Decision: <description>\n"
        "   Made by: <name or 'Unclear'>\n"
        "   Context: <brief reason or 'Not specified'>\n\n"
        "If there are no decisions in the transcript, respond only with: 'No decisions found.'"
    )
    chain = build_chain(sys_prompt)
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    sys_prompt = (
        "You are an assistant that extracts questions raised during meeting transcripts.\n\n"
        "For each question found, extract:\n"
        "- Question: the question asked (paraphrase concisely if needed)\n"
        "- Asked by: who raised it\n"
        "- Directed to: who should answer it (write 'Unclear' if not specified)\n"
        "- Status: 'Answered' if it was resolved in the transcript, otherwise 'Open'\n\n"
        "Format your response as a numbered list, one entry per question, using this exact structure:\n\n"
        "1. Question: <question text>\n"
        "   Asked by: <name>\n"
        "   Directed to: <name or 'Unclear'>\n"
        "   Status: <Answered/Open>\n\n"
        "Group all 'Open' questions under an 'Open Questions' summary at the end if there is more than one.\n"
        "If there are no questions in the transcript, respond only with: 'No questions asked.'"
    )
    chain = build_chain(sys_prompt)
    return chain.invoke(transcript)