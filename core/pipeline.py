"""The full pipeline, shared by the Streamlit app and the command line."""
import tempfile

from core.extractor import extract_actions, extract_decisions, extract_questions
from core.rag import build_chain
from core.summary import generate_title, summary
from core.transcriber import transcribe_audio_chunks
from utils.audio_processor import process_audio


def run_pipeline(source: str, whisper_model: str | None = None) -> dict:
    # Downloaded and converted audio is only needed until it is transcribed.
    with tempfile.TemporaryDirectory(prefix="video-summarizer-") as workdir:
        transcript = transcribe_audio_chunks(process_audio(source, workdir), whisper_model)
    if not transcript:
        raise ValueError("No speech was found in this recording.")

    return {
        "title": generate_title(transcript),
        "transcript": transcript,
        "summary": summary(transcript),
        "actions": extract_actions(transcript),
        "decisions": extract_decisions(transcript),
        "questions": extract_questions(transcript),
        "rag_chain": build_chain(transcript),
    }
