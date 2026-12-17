import os
import yt_dlp
from pydub import AudioSegment

download_dir = "downloads"
os.makedirs(download_dir, exist_ok=True)

def download_audio_from_youtube(url: str) -> str:
    """
    Downloads audio from a YouTube video and saves it as an wav file.
    """
    output_path = os.path.join(download_dir, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
    return filename

def convert_audio_to_wav(input_file: str) -> str:
    """
    Converts an audio file to wav format.
    """
    try:
        output_file = os.path.splitext(input_file)[0] + "_converted.wav"
        audio = AudioSegment.from_file(input_file)
        audio = audio.set_channels(1).set_frame_rate(16000)  # Set to mono and 16kHz for better compatibility with speech recognition models
        audio.export(output_file, format="wav")
        return output_file

    except FileNotFoundError as e:
        print(f"Input file not found: {e}")
    except Exception as e:
        print(f"Error converting audio to WAV: {e}")

    return ""

def chunk_audio(wav_path: str, chunk_length_min: int = 10) -> list:
    """
    Splits an audio file into chunks of specified length in minutes.
    Returns a list of chunk file paths.
    """
    try:
        audio = AudioSegment.from_wav(wav_path)
        chunk_ms = chunk_length_min * 60 * 1000 
        chunks = []
        for i, start in enumerate(range(0, len(audio), chunk_ms)):
            chunk = audio[start : start + chunk_ms]
            chunk_path = f"{wav_path}_chunk_{i}.wav"
            chunk.export(chunk_path , format = "wav")
            chunks.append(chunk_path)
        return chunks
    
    except FileNotFoundError as e:
        print(f"Audio file not found: {e}")
    except Exception as e:
        print(f"Error chunking audio: {e}")
        
    return []
        

def process_input(source: str) -> list:
    try:
        if source.startswith("http://") or source.startswith("https://"):
            print("Detected YouTube URL. Downloading audio...")
            wav_path = download_audio_from_youtube(source)
        else:
            print("Detected local file. Converting to wav...")
            wav_path = convert_audio_to_wav(source)

        print("Chunking audio...")
        chunks = chunk_audio(wav_path)

        print(f"Audio is ready. {len(chunks)} chunks created")
        return chunks

    except FileNotFoundError as e:
        print(f"File not found: {e}")
    except Exception as e:
        print(f"Error processing audio: {e}")

    return []

link = input("Enter your yt link: ")
chunks = process_input(link)