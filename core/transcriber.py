import os

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large"]
_whisper_models = {}


def default_model() -> str:
    return os.getenv("WHISPER_MODEL") or "small"


def load_whisper_model(name: str | None = None):
    name = name or default_model()
    if name not in _whisper_models:
        import whisper

        print(f"Loading Whisper model '{name}'...")
        _whisper_models.clear()  # keep one model in memory at a time
        _whisper_models[name] = whisper.load_model(name)
    return _whisper_models[name]


def detect_language(audio_file: str, model) -> str:
    import whisper

    audio = whisper.pad_or_trim(whisper.load_audio(audio_file))
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    return max(probs, key=probs.get)


def transcribe_audio(audio_file: str, model_name: str | None = None) -> str:
    """Transcribe English audio; Whisper itself translates every other language to English."""
    model = load_whisper_model(model_name)
    lang = detect_language(audio_file, model)
    task = "transcribe" if lang == "en" else "translate"
    print(f"Detected language: {lang} -> {task}")
    return model.transcribe(audio_file, task=task, language=lang)["text"]


def transcribe_audio_chunks(audio_chunks: list, model_name: str | None = None) -> str:
    texts = []
    for i, chunk in enumerate(audio_chunks, start=1):
        print(f"Processing chunk {i}/{len(audio_chunks)}")
        texts.append(transcribe_audio(chunk, model_name).strip())
    return " ".join(text for text in texts if text)
