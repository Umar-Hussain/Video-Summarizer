import os

from pydub import AudioSegment

CHUNK_MINUTES = 10


def download_audio(url: str, workdir: str) -> str:
    import yt_dlp

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(workdir, "source.%(ext)s"),
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        return ydl.prepare_filename(ydl.extract_info(url, download=True))


def audio_chunks(input_file: str, workdir: str, chunk_minutes: int = CHUNK_MINUTES) -> list:
    """Write the recording to workdir as WAV files of at most chunk_minutes each."""
    audio = AudioSegment.from_file(input_file)
    step = chunk_minutes * 60 * 1000  # milliseconds
    chunks = []
    for i, start in enumerate(range(0, len(audio), step)):
        path = os.path.join(workdir, f"chunk_{i}.wav")
        audio[start:start + step].export(path, format="wav")
        chunks.append(path)
    return chunks


def process_audio(source: str, workdir: str) -> list:
    if source.startswith(("http://", "https://")):
        source = download_audio(source, workdir)
    return audio_chunks(source, workdir)
