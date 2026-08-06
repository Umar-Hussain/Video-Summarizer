import os
import whisper
from dotenv import load_dotenv
load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
_whisper_model = None


def load_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        print("Loading Whisper model...")
        _whisper_model = whisper.load_model(WHISPER_MODEL)
        print(f"Whisper model '{WHISPER_MODEL}' loaded successfully.")
    return _whisper_model


def detect_language(audio_file: str) -> str:
   
    model = load_whisper_model()
    audio = whisper.load_audio(audio_file)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)
    return detected_lang


def transcribe_audio(audio_file: str) -> str:
   
    model = load_whisper_model()
    lang = detect_language(audio_file)

    if lang == "en":
        print(f"Detected language: en -> transcribing")
        result = model.transcribe(audio_file, task="transcribe", language="en")
    else:
        print(f"Detected language: {lang} -> translating to English")
        result = model.transcribe(audio_file, task="translate", language=lang)

    return result["text"]


def transcribe_audio_chunks(audio_chunks: list) -> str:
    transcriptions = ""
    for i, chunk in enumerate(audio_chunks):
        print(f"Processing chunk {i+1}/{len(audio_chunks)}: {chunk}")
        transcription = transcribe_audio(chunk)
        transcriptions += transcription + " "
    return transcriptions.strip()