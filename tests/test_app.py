"""Tests with Whisper, Mistral and the embedding model replaced by fakes."""
import json
import wave
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from core import extractor, pipeline, rag, summary, transcriber, vector
from core.export import items_to_markdown, to_json, to_pdf, to_text
from core.llm import get_llm
from utils.audio_processor import process_audio

RESULT = {
    "title": "Launch “plan” — Q3",
    "summary": "**Launch** moves to May… 日本",
    "actions": [{"task": "Send the budget", "owner": "Sara", "deadline": "Friday"}],
    "decisions": [],
    "questions": [{"question": "Who tests?", "asked_by": "Ali", "directed_to": "Unclear", "status": "Open"}],
    "transcript": "We talked. " * 400,
    "rag_chain": None,
}


@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setattr(vector, "CHROMA_DIR", str(tmp_path / "db"))
    monkeypatch.setattr(vector, "get_embeddings", lambda: DeterministicFakeEmbedding(size=16))


def test_each_video_has_its_own_index(index):
    first = vector.build_vector("Cats sleep all day.")
    second = vector.build_vector("Rockets reach orbit.")
    found = vector.vector_retriever(second).invoke("cats")
    assert [doc.page_content for doc in found] == ["Rockets reach orbit."]
    vector.build_vector("Cats sleep all day.")
    assert len(first.get()["ids"]) == 1


def test_chat_chain_answers_from_the_transcript(index, monkeypatch):
    seen = []

    def answer(prompt):
        seen.append(prompt.to_string())
        return "They sleep."

    monkeypatch.setattr(rag, "get_llm", lambda: RunnableLambda(answer))
    assert rag.ask_questions(rag.build_chain("Cats sleep all day."), "What do cats do?") == "They sleep."
    assert "Cats sleep all day." in seen[0] and "What do cats do?" in seen[0]


def test_extraction_returns_plain_data(monkeypatch):
    class FakeLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda _: schema(items=[{"task": "Send the budget"}]))

    monkeypatch.setattr(extractor, "get_llm", FakeLLM)
    assert extractor.extract_actions("...") == [
        {"task": "Send the budget", "owner": "Unassigned", "deadline": "None mentioned"}]


def test_summary_and_title(monkeypatch):
    monkeypatch.setattr(summary, "get_llm", lambda **_: FakeListChatModel(responses=["part", "whole"]))
    assert summary.summary("short text") == "whole"
    assert summary.generate_title("short text") == "part"


def test_missing_api_key_is_explained(monkeypatch):
    monkeypatch.delenv("MISTRAL_API", raising=False)
    with pytest.raises(RuntimeError, match="MISTRAL_API"):
        get_llm()


def test_audio_is_split_and_the_upload_is_left_alone(tmp_path):
    source = tmp_path / "talk.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1), audio.setsampwidth(2), audio.setframerate(1000)
        audio.writeframes(b"\0\0" * 1000 * 660)  # 11 minutes
    before, workdir = source.read_bytes(), tmp_path / "work"
    workdir.mkdir()
    assert [Path(p).name for p in process_audio(str(source), str(workdir))] == ["chunk_0.wav", "chunk_1.wav"]
    assert source.read_bytes() == before


def test_other_languages_are_translated(monkeypatch):
    calls = []

    class Model:
        def transcribe(self, _file, **options):
            calls.append(options)
            return {"text": " hello "}

    monkeypatch.setattr(transcriber, "load_whisper_model", lambda name: calls.append(name) or Model())
    monkeypatch.setattr(transcriber, "detect_language", lambda *_: "ur")
    assert transcriber.transcribe_audio_chunks(["a.wav", "b.wav"], "tiny") == "hello hello"
    assert calls[:2] == ["tiny", {"task": "translate", "language": "ur"}]


def test_silent_recording_fails_clearly(monkeypatch):
    monkeypatch.setattr(pipeline, "process_audio", lambda *_: [])
    with pytest.raises(ValueError, match="No speech"):
        pipeline.run_pipeline("silent.wav")


def test_exports():
    data = json.loads(to_json(RESULT))
    assert data["actions"][0]["owner"] == "Sara" and "rag_chain" not in data
    assert "1. Send the budget\n   Owner: Sara" in to_text(RESULT)
    assert "No decisions found." in to_text(RESULT)
    assert to_pdf(RESULT).startswith(b"%PDF")
    assert items_to_markdown([], "Nothing") == "Nothing"


def test_app_shows_results_and_downloads(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *args: calls.append(args) or RESULT)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.text_input[0].set_value("https://youtu.be/x").run()
    app.selectbox[0].set_value("base").run()
    next(b for b in app.button if "Process" in b.label).click().run()
    assert not app.exception and not app.error
    assert calls == [("https://youtu.be/x", "base")]
    assert any("Send the budget" in m.value for m in app.markdown)
    assert len(app.get("download_button")) == 3
