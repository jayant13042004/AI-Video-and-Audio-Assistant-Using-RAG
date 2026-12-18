
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question


def run_pipeline(source: str, language: str = "english") -> dict:
    print("Starting AI Video Assistant")

    # Input validation
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source URL or file path cannot be empty.")

    if not isinstance(language, str):
        raise ValueError("Language must be a string.")

    language = language.strip().lower()

    if language not in ["english", "hinglish"]:
        raise ValueError("Language must be either 'english' or 'hinglish'.")

    # Audio processing
    try:
        chunks = process_input(source.strip())

        if not chunks:
            raise ValueError("No audio chunks were generated.")

    except Exception as e:
        raise RuntimeError(f"Audio processing failed: {e}") from e

    # Transcription
    try:
        transcript = transcribe_all(chunks, language=language)

        if not transcript or not transcript.strip():
            raise ValueError("Transcription returned empty output.")

        print(f"Raw transcription (first 300 characters): {transcript[:300]}")

    except Exception as e:
        raise RuntimeError(f"Transcription failed: {e}") from e

    # LLM processing
    try:
        title = generate_title(transcript)
        summary = summarize(transcript)

        action_item = extract_action_items(transcript)
        decisions = extract_key_decisions(transcript)
        questions = extract_questions(transcript)

    except Exception as e:
        raise RuntimeError(f"LLM processing failed: {e}") from e

    # Build RAG chain
    try:
        rag_chain = build_rag_chain(transcript)

    except Exception as e:
        raise RuntimeError(f"RAG chain creation failed: {e}") from e

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    try:
        # CLI entry point
        source = input("Enter YouTube URL or local file path: ").strip()
        language = input("Language (english/hinglish): ").strip() or "english"

        result = run_pipeline(source, language)

        print("\n" + "=" * 60)
        print(f"📌 Title: {result['title']}")
        print(f"\n📋 Summary:\n{result['summary']}")
        print(f"\n✅ Action Items:\n{result['action_items']}")
        print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
        print(f"\n❓ Open Questions:\n{result['open_questions']}")
        print("=" * 60)

        # Phase 2 — Chat with your meeting via RAG
        print("\n💬 Chat with your meeting (type 'exit' to quit)\n")

        rag_chain = result["rag_chain"]

        while True:
            question = input("You: ").strip()

            if question.lower() in ["exit", "quit", "q"]:
                print("👋 Goodbye!")
                break

            if not question:
                print("Please enter a question.")
                continue

            try:
                answer = ask_question(rag_chain, question)
                print(f"\n🤖 Assistant: {answer}\n")

            except Exception as e:
                print(f"Error answering question: {e}")
                continue

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")

    except Exception as e:
        print(f"\nError: {e}")
