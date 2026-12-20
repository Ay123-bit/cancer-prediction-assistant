"""Voice: speech -> text (SpeechRecognition) aur text -> speech (gTTS)."""
import io
import speech_recognition as sr
from gtts import gTTS


def speech_to_text(audio_bytes: bytes, language: str = "hi-IN") -> str:
    r = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as src:
        audio = r.record(src)
    return r.recognize_google(audio, language=language)   # internet chahiye


def text_to_speech(text: str, lang: str = "hi") -> bytes:
    buf = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    return buf.getvalue()
