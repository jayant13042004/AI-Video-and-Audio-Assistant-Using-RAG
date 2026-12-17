import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever


def get_llm():
    try:
        if not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY is missing from environment variables.")

        return ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.3,
        )

    except Exception as e:
        raise RuntimeError(f"Failed to initialize Groq LLM: {e}") from e


def format_docs(docs):

    if not docs:
        return ""

    try:
        return "\n\n".join([doc.page_content for doc in docs])

    except Exception as e:
        raise RuntimeError(f"Failed to format retrieved documents: {e}") from e


def build_rag_chain(transcript: str):

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        vector_store = build_vector_store(transcript)

        retriever = get_retriever(vector_store, k=4)

        llm = get_llm()

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an expert meeting assistant. Answer the user's question
                    based ONLY on the meeting transcript context provided below.

                    If the answer is not found in the context, say:
                    "I could not find this information in the meeting transcript."

                    Always be concise and precise. If quoting someone, mention it clearly.

                    Context from meeting transcript:
                    {context}"""
                ),
                ("human", "{question}")
            ]
        )

        # Full LCEL RAG pipeline

        rag_chain = (
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        return rag_chain

    except Exception as e:
        raise RuntimeError(f"Failed to build RAG chain: {e}") from e


def load_rag_chain():

    try:
        vector_store = load_vector_store()
        retriever = get_retriever(vector_store, k=4)

        llm = get_llm()

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert meeting assistant. Answer the user's question
                based ONLY on the meeting transcript context provided below.

                If the answer is not found in the context, say:
                "I could not find this information in the meeting transcript."

                Always be concise and precise. If quoting someone, mention it clearly.

                Context from meeting transcript:
                {context}"""
            ),
            ("human", "{question}"),
        ])

        rag_chain = (
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        return rag_chain

    except Exception as e:
        raise RuntimeError(f"Failed to load RAG chain: {e}") from e


def ask_question(rag_chain, question: str) -> str:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if rag_chain is None:
        raise ValueError("RAG chain is not initialized.")

    try:
        print(f"Question: {question}")

        answer = rag_chain.invoke(question)

        if not answer:
            raise RuntimeError("The LLM returned an empty answer.")

        print(f"Answer: {answer}")

        return answer

    except Exception as e:
        raise RuntimeError(f"Failed to answer question: {e}") from e
