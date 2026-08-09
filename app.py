import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.audio_proocessor import process_audio
from core.transcriber import transcribe_audio_chunks
from core.summary import summary, geterate_title
from core.exxtractor import extract_actions, extract_decisions, extract_questions
from core.rag import build_chain, ask_questions

load_dotenv()

st.set_page_config(
    page_title="AI Video Assistant with RAG",
    page_icon="🎥",
    layout="wide",
)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def detect_media_kind(source: str) -> str:
    """Return 'audio', 'video', or 'link' based on the source."""
    if source.startswith("http://") or source.startswith("https://"):
        return "video"  # YouTube URLs are treated as video
    ext = Path(source).suffix.lower()
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    return "video"  # sensible default


# ---------------------------------------------------------------------------
# Pipeline (same logic as your CLI version, unchanged)
# ---------------------------------------------------------------------------
def run_pipeline(source: str) -> dict:
    chunks = process_audio(source)
    transcript = transcribe_audio_chunks(chunks)
    title = geterate_title(transcript[:300])
    summmary = summary(transcript)
    action_items = extract_actions(transcript)
    questions = extract_questions(transcript)
    decisions = extract_decisions(transcript)
    rag_chain = build_chain(transcript)
    return {
        "title": title,
        "transcript": transcript,
        "summary": summmary,
        "actions": action_items,
        "questions": questions,
        "decisions": decisions,
        "rag_chain": rag_chain,
    }


# ---------------------------------------------------------------------------
# Session state setup
# ---------------------------------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processing" not in st.session_state:
    st.session_state.processing = False
if "media_kind" not in st.session_state:
    st.session_state.media_kind = "video"


def reset_session():
    st.session_state.result = None
    st.session_state.chat_history = []


# ---------------------------------------------------------------------------
# Sidebar — input controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎥 AI Video Assistant")
    st.caption("Turn any video or audio file into a summary, action items, and a live Q&A chat.")

    st.divider()

    input_mode = st.radio(
        "Choose input method",
        options=["YouTube URL", "Upload a video/audio file"],
        horizontal=False,
    )

    source_to_process = None
    temp_file_path = None
    detected_kind = "video"

    if input_mode == "YouTube URL":
        youtube_url = st.text_input(
            "Paste a YouTube URL",
            placeholder="https://youtu.be/xxxxxxxxxxx",
        )
        if youtube_url:
            source_to_process = youtube_url.strip()
            detected_kind = "video"

    else:
        uploaded_file = st.file_uploader(
            "Drag and drop a video or audio file",
            type=["mp4", "mov", "mkv", "avi", "webm", "mp3", "wav", "m4a"],
        )
        if uploaded_file is not None:
            suffix = Path(uploaded_file.name).suffix
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded_file.read())
            tmp.close()
            temp_file_path = tmp.name
            source_to_process = temp_file_path
            detected_kind = detect_media_kind(uploaded_file.name)

            kind_label = "🎵 Audio file" if detected_kind == "audio" else "🎬 Video file"
            st.caption(f"{kind_label} detected")

    st.divider()

    process_clicked = st.button(
        "🚀 Process",
        type="primary",
        use_container_width=True,
        disabled=source_to_process is None or st.session_state.processing,
    )

    if st.session_state.result is not None:
        if st.button("🔄 Start Over", use_container_width=True):
            reset_session()
            st.rerun()


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------
if process_clicked and source_to_process:
    reset_session()
    st.session_state.processing = True
    st.session_state.media_kind = detected_kind

    is_audio = detected_kind == "audio"
    media_word = "audio" if is_audio else "video"
    status_label = f"Processing your {media_word}..."

    with st.status(status_label, expanded=True) as status:
        try:
            if is_audio:
                st.write("🔊 Preparing your audio for analysis...")
            else:
                st.write("🎬 Extracting the audio track from your video...")

            st.write("📝 Transcribing with Whisper (local model)...")
            st.write("🧠 Generating summary, actions, decisions, and questions...")
            st.write("🔍 Indexing the content so you can chat with it...")

            result = run_pipeline(source_to_process)
            st.session_state.result = result

            status.update(
                label=f"✅ {media_word.capitalize()} processed!",
                state="complete",
                expanded=False,
            )
        except Exception as e:
            status.update(label=f"❌ {media_word.capitalize()} processing failed", state="error")
            st.error(f"Pipeline failed: {e}")
        finally:
            st.session_state.processing = False
            # Clean up temp file if one was created for an upload
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------
result = st.session_state.result

if result is None:
    st.title("🎥 AI Video Assistant with RAG")
    st.write(
        "Paste a YouTube URL or upload a video/audio file from the sidebar, "
        "then click **Process** to get a summary, action items, decisions, "
        "and an interactive chat over the content."
    )
else:
    kind = st.session_state.media_kind
    icon = "🎵" if kind == "audio" else "🎬"
    st.title(f"{icon} {result['title']}")

    tab_summary, tab_actions, tab_decisions, tab_questions, tab_text, tab_chat = st.tabs(
        ["📝 Summary", "✅ Actions", "🔑 Decisions", "❓ Questions", "📄 Full Text", "💬 Chat"]
    )

    with tab_summary:
        st.markdown(result["summary"])

    with tab_actions:
        st.markdown(result["actions"])

    with tab_decisions:
        st.markdown(result["decisions"])

    with tab_questions:
        st.markdown(result["questions"])

    with tab_text:
        label = "Full audio-to-text output" if kind == "audio" else "Full spoken content"
        st.text_area(label, result["transcript"], height=400)

    with tab_chat:
        st.caption("Ask anything about what was said — answers are grounded in the source content.")

        for role, message in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(message)

        placeholder = "Ask something about this recording..." if kind == "audio" else "Ask something about this video..."
        user_question = st.chat_input(placeholder)

        if user_question:
            st.session_state.chat_history.append(("user", user_question))
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = ask_questions(result["rag_chain"], user_question)
                    except Exception as e:
                        answer = f"Sorry, I ran into an error: {e}"
                    st.markdown(answer)

            st.session_state.chat_history.append(("assistant", answer))