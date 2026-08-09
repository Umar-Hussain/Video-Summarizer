from dotenv import load_dotenv
from utils.audio_proocessor import process_audio
from core.transcriber import transcribe_audio_chunks
from core.summary import summary, geterate_title
from core.exxtractor import extract_actions, extract_decisions, extract_questions
from core.rag import build_chain, ask_questions

load_dotenv()


def run_pipeline(source: str) -> dict:
    print("Started")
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


def display_results(result: dict) -> None:
    print("\n" + "=" * 60)
    print(f"🎬 Title: {result['title']}")
    print(f"\n📝 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['actions']}")
    print(f"\n🔑 Key Decisions:\n{result['decisions']}")
    print(f"\n❓ Open Questions:\n{result['questions']}")
    print("=" * 60)


def interactive_qa(rag_chain) -> None:
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_questions(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")


def main():
    print("=" * 60)
    print("🎥 AI Video Assistant with RAG")
    print("=" * 60)

    source = input("\nEnter the video URL or local file path: ").strip()

    if not source:
        print("No input provided. Exiting.")
        return

    print("\n⏳ Processing your video... this may take a moment.\n")

    try:
        result = run_pipeline(source)
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        return

    # Phase 1 — Show generated title, summary, actions, decisions, questions
    display_results(result)

    # Phase 2 — Chat with your meeting via RAG
    interactive_qa(result["rag_chain"])


if __name__ == "__main__":
    main()