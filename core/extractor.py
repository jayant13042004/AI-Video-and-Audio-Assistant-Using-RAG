
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os


def get_llm():
    try:
        if not os.getenv("GEMINI_API_KEY"):
            raise ValueError("GEMINI_API_KEY is missing from environment variables.")

        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            GEMINI_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.2
        )

    except Exception as e:
        raise RuntimeError(f"Failed to initialize Gemini: {e}") from e


def build_chain(system_prompt: str):
    try:
        llm = get_llm()

        return (
            RunnablePassthrough()
            | RunnableLambda(lambda x: {"text": x})
            | ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{text}"),
            ])
            | llm
            | StrOutputParser()
        )

    except Exception as e:
        raise RuntimeError(f"Failed to build extraction chain: {e}") from e


def extract_action_items(transcript: str) -> str:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        chain = build_chain(
            "You are an expert meeting analyst. From the meeting transcript, "
            "extract all action items. For each provide:\n"
            "- Task description\n"
            "- Owner (who is responsible)\n"
            "- Deadline (if mentioned, else write 'Not specified')\n\n"
            "Format as a numbered list. If none found say 'No action items found.'"
        )

        return chain.invoke(transcript)

    except Exception as e:
        raise RuntimeError(f"Failed to extract action items: {e}") from e


def extract_key_decisions(transcript: str) -> str:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        chain = build_chain(
            "You are an expert meeting analyst. From the meeting transcript, "
            "extract all key decisions made. Format as a numbered list. "
            "If none found say 'No key decisions found.'"
        )

        return chain.invoke(transcript)

    except Exception as e:
        raise RuntimeError(f"Failed to extract key decisions: {e}") from e


def extract_questions(transcript: str) -> str:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        chain = build_chain(
            "From the meeting transcript, extract all unresolved questions "
            "or topics needing follow-up. Format as a numbered list. "
            "If none found say 'No open questions found.'"
        )

        return chain.invoke(transcript)

    except Exception as e:
        raise RuntimeError(f"Failed to extract questions: {e}") from e
