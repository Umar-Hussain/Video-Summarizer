"""Pull action items, decisions and questions out of a transcript as structured data."""
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from core.llm import get_llm


class Action(BaseModel):
    task: str = Field(description="Clear, concise description of the action")
    owner: str = Field(default="Unassigned", description="Who is responsible, or 'Unassigned'")
    deadline: str = Field(default="None mentioned", description="Due date, or 'None mentioned'")


class Decision(BaseModel):
    decision: str = Field(description="What was decided")
    made_by: str = Field(default="Unclear", description="Who made it, or 'Unclear'")
    context: str = Field(default="Not specified", description="Brief reason, or 'Not specified'")


class Question(BaseModel):
    question: str = Field(description="The question asked, paraphrased concisely if needed")
    asked_by: str = Field(default="Unclear", description="Who raised it, or 'Unclear'")
    directed_to: str = Field(default="Unclear", description="Who should answer it, or 'Unclear'")
    status: Literal["Answered", "Open"] = Field(default="Open", description="'Answered' if the transcript resolves it")


class Actions(BaseModel):
    """Action items found in the transcript."""
    items: list[Action] = Field(default_factory=list)


class Decisions(BaseModel):
    """Decisions made in the transcript."""
    items: list[Decision] = Field(default_factory=list)


class Questions(BaseModel):
    """Questions raised in the transcript."""
    items: list[Question] = Field(default_factory=list)


def _extract(transcript: str, schema, what: str) -> list[dict]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"Extract every {what} from the transcript. Use only what is said. "
                   "Return an empty list if there are none."),
        ("human", "{text}"),
    ])
    found = (prompt | get_llm().with_structured_output(schema)).invoke({"text": transcript})
    return [item.model_dump() for item in found.items] if found else []


def extract_actions(transcript: str) -> list[dict]:
    return _extract(transcript, Actions, "action item")


def extract_decisions(transcript: str) -> list[dict]:
    return _extract(transcript, Decisions, "decision")


def extract_questions(transcript: str) -> list[dict]:
    return _extract(transcript, Questions, "question")
