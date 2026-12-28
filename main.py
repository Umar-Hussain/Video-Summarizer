from dotenv import load_dotenv
import argparse
from pathlib import Path

from core.export import SECTIONS, items_to_markdown, to_json, to_pdf, to_text
from core.pipeline import run_pipeline
from core.rag import ask_questions
from core.transcriber import WHISPER_MODELS, default_model

load_dotenv()

EXPORTERS = {".pdf": to_pdf, ".txt": to_text, ".json": to_json}


def display_results(result: dict) -> None:
    print("\n" + "=" * 60)
    print(f" Title: {result['title']}")
    print(f"\n Summary:\n{result['summary']}")
    for key, heading, empty in SECTIONS:
        print(f"\n {heading}:\n{items_to_markdown(result[key], empty)}")
    print("=" * 60)


def interactive_qa(rag_chain) -> None:
    print("\n Chat with your meeting (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print(" Goodbye!")
            break
        if not question:
            continue
        answer = ask_questions(rag_chain, question)
        print(f"\n Assistant: {answer}\n")


def main():
    parser = argparse.ArgumentParser(description="Summarize a video or audio file and chat about it.")
    parser.add_argument("source", nargs="?", help="video URL or local file path (asked for if omitted)")
    parser.add_argument("--model", choices=WHISPER_MODELS, default=default_model(), help="Whisper model size")
    parser.add_argument("--export", type=Path, metavar="FILE", help="save the result as .pdf, .txt or .json")
    parser.add_argument("--no-chat", action="store_true", help="exit after printing the result")
    args = parser.parse_args()
    if args.export and args.export.suffix.lower() not in EXPORTERS:
        parser.error("--export needs a .pdf, .txt or .json file name")

    source = args.source or input("Enter the video URL or local file path: ").strip()
    if not source:
        parser.error("no video given")

    print("\n Processing your video... this may take a moment.\n")
    try:
        result = run_pipeline(source, args.model)
    except Exception as e:
        raise SystemExit(f" Pipeline failed: {e}")

    display_results(result)
    if args.export:
        content = EXPORTERS[args.export.suffix.lower()](result)
        args.export.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        print(f" Saved to {args.export}")
    if not args.no_chat:
        interactive_qa(result["rag_chain"])


if __name__ == "__main__":
    main()
