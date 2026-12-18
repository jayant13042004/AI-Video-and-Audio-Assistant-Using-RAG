
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)
from core.rag_engine import build_rag_chain, ask_question


st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 AI Video & Audio Assistant")
st.write("Summarize videos, extract insights, and chat with your content.")

# Input
source = st.text_input("Enter YouTube URL or local file path")

language = st.selectbox(
    "Select language",
    ["english", "hinglish"]
)

if st.button("Analyze", type="primary"):

    if not source.strip():
        st.warning("Please enter a URL or file path.")

    else:
        try:
            with st.spinner("Processing audio..."):
                chunks = process_input(source)

            if not chunks:
                raise ValueError("No audio chunks generated.")

            with st.spinner("Transcribing audio..."):
                transcript = transcribe_all(chunks, language=language)

            if not transcript or not transcript.strip():
                raise ValueError("Transcription is empty.")

            with st.spinner("Generating insights..."):
                title = generate_title(transcript)
                summary = summarize(transcript)
                action_items = extract_action_items(transcript)
                decisions = extract_key_decisions(transcript)
                questions = extract_questions(transcript)

            with st.spinner("Building RAG system..."):
                rag_chain = build_rag_chain(transcript)

            st.session_state["result"] = {
                "title": title,
                "summary": summary,
                "transcript": transcript,
                "action_items": action_items,
                "decisions": decisions,
                "questions": questions,
                "rag_chain": rag_chain
            }

            st.session_state["chat_history"] = []

            st.success("Analysis completed!")

        except Exception as e:
            st.error(f"Processing failed: {e}")


# Display results
if "result" in st.session_state:

    result = st.session_state["result"]

    st.header(result["title"])

    st.subheader("Summary")
    st.write(result["summary"])

    st.subheader("Action Items")
    st.write(result["action_items"])

    st.subheader("Key Decisions")
    st.write(result["decisions"])

    st.subheader("Open Questions")
    st.write(result["questions"])

    with st.expander("View Transcript"):
        st.write(result["transcript"])

    # RAG Chat
    st.divider()
    st.subheader("💬 Chat with your Content")

    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_question = st.chat_input("Ask a question about the content...")

    if user_question:
        try:
            answer = ask_question(
                result["rag_chain"],
                user_question
            )

            st.session_state["chat_history"].append({
                "role": "user",
                "content": user_question
            })

            st.session_state["chat_history"].append({
                "role": "assistant",
                "content": answer
            })

            st.rerun()

        except Exception as e:
            st.error(f"Could not generate answer: {e}")
