from utils.audio_proocessor import process_audio
from core.transcriber import transcribe_audio_chunks

source = "https://youtu.be/U_iHJhxW7Sg"
chunks = process_audio(source)

transcriptions = transcribe_audio_chunks(chunks)
print(transcriptions)