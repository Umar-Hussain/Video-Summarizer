# 🎥 AI Meeting & Video Assistant with RAG

Turn any video — a YouTube link or a local upload — into a searchable, chattable knowledge base. This tool transcribes the video locally, generates a structured summary (title, action items, decisions, open questions), and lets you ask follow-up questions grounded in the actual transcript via Retrieval-Augmented Generation (RAG).

> This project runs locally rather than as a hosted demo — see [Getting Started](#getting-started) to run it yourself.

---

## Why this exists

Meeting recordings, lecture videos, and long-form YouTube content are easy to record and hard to revisit. This project automates the "watch it again to find that one detail" problem: drop in a video, get a structured breakdown in a couple of minutes, and ask it questions the way you'd ask a colleague who was in the room.

## Features

- 🔗 **Two input paths** — paste a YouTube URL or drag-and-drop a local video/audio file
- 🎙️ **Local transcription** — runs Whisper on-device (`small` by default, selectable in the sidebar), so audio never leaves your machine and there's no per-minute transcription API cost
- 🌐 **Automatic translation** — non-English transcripts are translated to English so the rest of the pipeline (extraction, RAG) works over consistent text, regardless of the video's original language
- 📝 **Structured extraction** — auto-generated title, summary, action items (with owner/deadline), key decisions, and open questions — not just a wall of text
- 💬 **RAG-powered chat** — each video has its own index; ask follow-up questions and get answers grounded in the transcript, not the model's general knowledge
- 📄 **Exportable output** — download the summary, extracted items and transcript as PDF, plain text or JSON
- 🖥️ **Clean Streamlit UI** — tabbed results view (Summary / Actions / Decisions / Questions / Full Text / Chat) instead of a single scrolling wall

## How it works

```
                 ┌─────────────────┐
  YouTube URL ──▶│   yt-dlp         │──┐
                 └─────────────────┘  │
                                       ▼
  File upload ──────────────────▶ Audio chunks (pydub / ffmpeg)
                                       │
                                       ▼
                             ┌──────────────────┐
                             │  Whisper (local)  │  → Transcript
                             └──────────────────┘
                                       │
                                       ▼
                          Translate to English
                          (Whisper, if needed)
                                       │
                        ┌──────────────┼──────────────┐
                        ▼              ▼              ▼
                  Title & Summary  Actions/Decisions/  Vector store
                  (Mistral API)    Questions (Mistral)  (Chroma + HF embeddings)
                        │              │                     │
                        └──────────────┴─────────────────────┘
                                       │
                                       ▼
                     Streamlit UI — results + RAG chat + export
```

**Pipeline stages:**
1. **Ingest** — `yt-dlp` downloads audio from a YouTube URL, or an uploaded file is read directly
2. **Transcribe** — audio is chunked and transcribed locally with OpenAI's Whisper (`small` model)
3. **Translate (if needed)** — Whisper translates non-English speech directly to English so downstream extraction and RAG operate over a consistent language
4. **Extract** — the transcript is sent to Mistral (`mistral-small-latest`) with structured prompts to pull out a title, summary, action items, decisions, and open questions
5. **Index** — the transcript is embedded (HuggingFace sentence-transformers) and stored in a local Chroma vector database
6. **Chat** — user questions are answered via a RAG chain that retrieves relevant transcript chunks before generating a response, keeping answers grounded rather than hallucinated
7. **Export** — results can be saved as PDF, text or JSON for sharing outside the app

## Tech stack

| Layer | Tool |
|---|---|
| Transcription | OpenAI Whisper (local) via PyTorch |
| Video/audio ingestion | yt-dlp, pydub, ffmpeg |
| Translation | Whisper (any source language → English) |
| LLM (summarization, extraction, chat) | Mistral API (`mistral-small-latest`) via LangChain |
| Orchestration | LangChain (LCEL) |
| Embeddings | HuggingFace sentence-transformers |
| Vector store | ChromaDB |
| Export | fpdf2 |
| UI | Streamlit |

## Getting started

### Prerequisites
- Python 3.10+
- [ffmpeg](https://ffmpeg.org/download.html) installed and on your `PATH`
- A [Mistral API key](https://console.mistral.ai/)
- (Optional) A JS runtime like [Deno](https://deno.com/) — improves reliability of YouTube extraction via yt-dlp

### Installation

```bash
git clone https://github.com/Umar-Hussain/Video-Summarizer.git
cd Video-Summarizer

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Note:** `openai-whisper` and `sentence-transformers` pull in PyTorch, so the first install may take a few minutes and a few GB of disk space.

### Configuration

Create a `.env` file in the project root:

```env
MISTRAL_API=your_mistral_api_key_here
WHISPER_MODEL=small   # optional default
```

### Run it

**Streamlit UI:**
```bash
streamlit run app.py
```

**CLI version:**
```bash
python main.py
python main.py talk.mp4 --model base --export summary.pdf --no-chat
```

**Tests** (no API key, Whisper or GPU needed):
```bash
pip install -r requirements-dev.txt
pytest
```

This project is intended to be run locally rather than deployed publicly — audio stays on your machine (aside from transcript text sent to the Mistral API for summarization/extraction), and running it yourself avoids the ongoing cost of hosting a GPU-backed Whisper instance.

## Usage

1. Launch the app and choose an input method in the sidebar: paste a YouTube URL, or drag-and-drop a video/audio file
2. Click **Process** — the app downloads/reads the audio, transcribes it locally (translating to English if needed), and runs extraction in the background
3. Browse the results across tabs: Summary, Actions, Decisions, Questions, and Full Text
4. Switch to the **Chat** tab to ask follow-up questions — answers are retrieved from the transcript via RAG, not generated from general knowledge
5. Use the PDF, Text or JSON buttons if you want to share it outside the app

## Design decisions & tradeoffs

- **Local Whisper over a cloud STT API** — keeps per-video cost near zero and avoids sending raw audio to a third party, at the cost of needing local compute and a slower turnaround than a cloud API on CPU-only machines
- **`small` Whisper model** — a deliberate middle ground: meaningfully more accurate than `tiny`/`base` while still tractable on CPU
- **Mistral over OpenAI/Anthropic for extraction** — chosen for cost efficiency on high-volume structured extraction calls; swappable via `langchain-mistralai`
- **Chroma as the vector store** — lightweight, file-based, no external service required, appropriate for single-video RAG scope
- **Run-locally rather than hosted** — avoids ongoing infrastructure cost and keeps full control over where audio/transcripts are processed

## Known limitations

- Long videos (45+ min) take proportionally longer to transcribe on CPU — there's no GPU acceleration in the default local setup
- YouTube occasionally rate-limits or blocks `yt-dlp` extraction (HTTP 403) — keeping `yt-dlp` updated and using a JS runtime (Deno) mitigates this
- Structured extraction (actions/decisions/questions) quality depends on transcript quality — heavy background noise or overlapping speakers will degrade both Whisper and downstream extraction accuracy
- Output (summary, extraction, chat) is generated in English regardless of the source video's language, since the pipeline standardizes on translated English text

## Roadmap

- [ ] Speaker diarization (attribute transcript segments to speakers)
- [ ] Preserve/offer output in the original source language, not just English
- [ ] Batch/queue processing for multiple videos
