# 🎥 AI Video & Audio Assistant Using RAG

An AI-powered application that converts YouTube videos and local audio files into searchable, structured knowledge. It generates summaries, extracts actionable insights, and lets users ask questions about the content through a Retrieval-Augmented Generation (RAG) pipeline.

## ✨ Features

- **YouTube & Local Audio Support:** Process YouTube videos and locally stored audio files.
- **Speech-to-Text:** Transcribe English audio using OpenAI Whisper and Hinglish audio using Sarvam AI.
- **AI Summarization:** Generate concise summaries of long videos and audio recordings using LLMs.
- **Title Generation:** Automatically generate relevant titles based on the content.
- **Information Extraction:**
  - Action items
  - Key decisions
  - Open questions
- **RAG-Based Question Answering:** Ask questions about the processed content and receive context-aware answers.
- **Interactive Interface:** Use the Streamlit web application to analyze content and interact with it.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| LLM Framework | LangChain |
| LLM Providers | Groq, Google Gemini |
| Speech-to-Text | OpenAI Whisper, Sarvam AI |
| Embeddings | Hugging Face – all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Audio Processing | FFmpeg, Pydub |
| Video/Audio Download | yt-dlp |

## ⚙️ How It Works

1. **Input:** Provide a YouTube URL or local audio/video file.
2. **Audio Processing:** Download or extract audio, convert it into WAV format, and split it into manageable chunks.
3. **Transcription:** Convert speech into text using Whisper or Sarvam AI, depending on the selected language.
4. **Summarization:** Process the transcript using an LLM to generate summaries.
5. **Information Extraction:** Identify action items, key decisions, and open questions.
6. **Vectorization:** Split the transcript into smaller text chunks, generate embeddings, and store them in ChromaDB.
7. **Question Answering:** Retrieve relevant chunks and use an LLM to generate context-aware answers through RAG.

## 📁 Project Structure

```text
AI Video Assistant Using RAG/
│
├── core/
│   ├── transcriber.py
│   ├── summarizer.py
│   ├── extractor.py
│   ├── vector_store.py
│   └── rag_engine.py
│
├── utils/
│   └── audio_processor.py
│
├── downloads/
├── vector_db/
│
├── app.py
├── main.py
├── requirements.txt
├── .env
└── README.md
```

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/jayant13042004/AI-Video-and-Audio-Assistant-Using-RAG.git

cd AI-Video-and-Audio-Assistant-Using-RAG
```

### 2. Create a virtual environment

Using `uv`:

```bash
uv venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
SARVAM_API_KEY=your_sarvam_api_key

WHISPER_MODEL=tiny
```

Add any other environment variables required by your configuration.

### 5. Install FFmpeg

Install FFmpeg and ensure it is available in your system PATH.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 🔑 API Keys

The application may require API keys from:

- [Groq](https://console.groq.com/)
- [Google AI Studio](https://aistudio.google.com/)
- [Sarvam AI](https://dashboard.sarvam.ai/)

# Deployed Project Link (Stereamlit)

- [Live Link](https://ai-video-and-audio-assistant-using-rag-8hzt4nqd74mv6wvy4df2pm.streamlit.app/)

## 📌 Future Improvements

- Persistent cloud-based vector storage.
- Support for additional languages.
- Improved transcription and retrieval accuracy.
- Conversation history and multiple document support.
- Cloud deployment and scalable processing.

## 👨‍💻 Author

**Jayant Jagtap**

B.Tech, IIT Hyderabad

[GitHub](https://github.com/jayant13042004)

---

*Built to make video and audio content easier to understand, search, and interact with using AI.*
