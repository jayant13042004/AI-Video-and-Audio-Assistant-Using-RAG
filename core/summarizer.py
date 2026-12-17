
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv
import os

load_dotenv()

def get_llm():
    try:
        if not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY is missing from environment variables.")

        return ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.3
        )

    except Exception as e:
        raise RuntimeError(f"Failed to initialize LLM: {e}") from e


def split_transcript(transcript: str) -> list:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=3000,
            chunk_overlap=200
        )

        return splitter.split_text(transcript)

    except Exception as e:
        raise RuntimeError(f"Failed to split transcript: {e}") from e


def summarize(transcript: str) -> str:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        llm = get_llm()

        map_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Summarize this portion of a meeting transcript concisely."),
                ("human", "{text}"),
            ]
        )

        map_chain = map_prompt | llm | StrOutputParser()

        chunks = split_transcript(transcript)

        chunk_summaries = []

        for i, chunk in enumerate(chunks):
            try:
                print(f"Summarizing chunk {i + 1}/{len(chunks)}...")
                chunk_summaries.append(
                    map_chain.invoke({"text": chunk})
                )

            except Exception as e:
                raise RuntimeError(
                    f"Failed to summarize chunk {i + 1}: {e}"
                ) from e

        combined = "\n\n".join(chunk_summaries)

        combined_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert meeting summarizer. Combine these partial summaries "
                    "into one final professional meeting summary in bullet points.",
                ),
                ("human", "{text}"),
            ]
        )

        combined_chain = (
            RunnablePassthrough()
            | RunnableLambda(lambda x: {"text": x})
            | combined_prompt
            | llm
            | StrOutputParser()
        )

        return combined_chain.invoke(combined)

    except Exception as e:
        raise RuntimeError(f"Failed to summarize transcript: {e}") from e


def generate_title(transcript: str) -> str:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        llm = get_llm()

        title_chain = (
            RunnablePassthrough()
            | RunnableLambda(lambda x: {"text": x})
            | ChatPromptTemplate.from_messages([
                (
                    "system",
                    "Based on the meeting transcript, generate a short professional meeting title "
                    "(max 8 words). Only return the title, nothing else.",
                ),
                ("human", "{text}"),
            ])
            | llm
            | StrOutputParser()
        )

        return title_chain.invoke(transcript[:2000])

    except Exception as e:
        raise RuntimeError(f"Failed to generate meeting title: {e}") from e
