import os
import whisper
import requests
from pydub import AudioSegment

# Sarvam's sync STT-translate API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (with a 5s safety margin) before sending.
sarvam_piece_seconds = 25

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")