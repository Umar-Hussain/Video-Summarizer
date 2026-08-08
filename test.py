import os
from dotenv import load_dotenv
load_dotenv()

from utils.audio_proocessor import process_audio
from core.transcriber import transcribe_audio_chunks
from core.summary import summary, geterate_title
from core.exxtractor import extract_actions, extract_decisions, extract_questions

source = "https://youtu.be/_Q-e_nczWqM"

print("Processing audio...")
chunks = process_audio(source)

print("Transcribing...")
transcriptions = transcribe_audio_chunks(chunks)

full_transcript = "\n".join(transcriptions) if isinstance(transcriptions, list) else transcriptions

print("\n--- TRANSCRIPT (first 1000 chars) ---")
print(full_transcript[:1000], "...\n")

print("Generating title...")
title = geterate_title(full_transcript)
print("\n--- TITLE ---\n", title)

print("Summarizing...")
summ = summary(full_transcript)
print("\n--- SUMMARY ---\n", summ)

print("Extracting actions...")
print("\n--- ACTIONS ---\n", extract_actions(full_transcript))

print("Extracting decisions...")
print("\n--- DECISIONS ---\n", extract_decisions(full_transcript))

print("Extracting questions...")
print("\n--- QUESTIONS ---\n", extract_questions(full_transcript))