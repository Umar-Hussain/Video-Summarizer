import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from core.export import SECTIONS, items_to_markdown, to_json, to_pdf, to_text
from core.pipeline import run_pipeline
from core.rag import ask_questions
from core.transcriber import WHISPER_MODELS, default_model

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
    uploaded_file = None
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
            source_to_process = uploaded_file.name
            detected_kind = detect_media_kind(uploaded_file.name)

            kind_label = "🎵 Audio file" if detected_kind == "audio" else "🎬 Video file"
            st.caption(f"{kind_label} detected")

    st.divider()

    whisper_model = st.selectbox(
        "Whisper model",
        options=WHISPER_MODELS,
        index=WHISPER_MODELS.index(default_model()) if default_model() in WHISPER_MODELS else 2,
        help="Larger models are more accurate but slower. The first use of a size downloads it.",
    )

    process_clicked = st.button(
        "🚀 Process",
        type="primary",
        width="stretch",
        disabled=source_to_process is None or st.session_state.processing,
    )

    if st.session_state.result is not None:
        if st.button("🔄 Start Over", width="stretch"):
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

    temp_file_path = None
    with st.status(status_label, expanded=True) as status:
        try:
            if uploaded_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                source_to_process = temp_file_path = tmp.name

            if is_audio:
                st.write("🔊 Preparing your audio for analysis...")
            else:
                st.write("🎬 Extracting the audio track from your video...")

            st.write("📝 Transcribing with Whisper (local model)...")
            st.write("🧠 Generating summary, actions, decisions, and questions...")
            st.write("🔍 Indexing the content so you can chat with it...")

            result = run_pipeline(source_to_process, whisper_model)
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

    pdf_col, text_col, json_col, _ = st.columns([1, 1, 1, 3])
    pdf_col.download_button("⬇ PDF", to_pdf(result), "summary.pdf", "application/pdf", width="stretch")
    text_col.download_button("⬇ Text", to_text(result), "summary.txt", "text/plain", width="stretch")
    json_col.download_button("⬇ JSON", to_json(result), "summary.json", "application/json", width="stretch")

    with tab_summary:
        st.markdown(result["summary"])

    for tab, (key, _heading, empty) in zip((tab_actions, tab_decisions, tab_questions), SECTIONS):
        with tab:
            st.markdown(items_to_markdown(result[key], empty))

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
