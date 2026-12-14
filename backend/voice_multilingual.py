import io
import os
import re
from pathlib import Path
import edge_tts
import httpx

VOICE_MAP = {
    "ta-IN": "ta-IN-ValluvarNeural",
    "en-IN": "en-IN-PrabhatNeural",
    "en-US": "en-US-GuyNeural",
}

_PLACEHOLDER_KEYS = {"", "your_free_groq_api_key_here", "changeme"}
_JAX_POSSESSIVE_RE = re.compile(r"\bjax(['\u2019]s)\b", re.IGNORECASE)
_JAX_WORD_RE = re.compile(r"\bjax\b", re.IGNORECASE)


def normalize_tts_pronunciation(text: str) -> str:
    """Rewrites standalone 'JAX'/'Jax' to phonetic 'Jacks' so neural voices speak it as one word."""
    cleaned = re.sub(r"[*`#]+|(?<!\w)_+|_+(?!\w)", "", text or "")
    cleaned = _JAX_POSSESSIVE_RE.sub(r"Jacks\1", cleaned)
    cleaned = _JAX_WORD_RE.sub("Jacks", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


async def synthesize_speech_bytes(text: str, lang: str = "en-IN") -> bytes:
    """Synthesizes speech as MP3 bytes using Microsoft Edge neural voices."""
    voice = VOICE_MAP.get(lang, "en-IN-PrabhatNeural")
    spoken_text = normalize_tts_pronunciation(text)[:600]
    communicate = edge_tts.Communicate(text=spoken_text, voice=voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


async def transcribe_speech_bytes(audio_bytes: bytes, filename: str = "voice.webm", lang: str = "en-IN") -> dict:
    """Transcribes browser-recorded mic audio via Groq Whisper as a cross-browser STT backend."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key in _PLACEHOLDER_KEYS:
        raise RuntimeError("GROQ_API_KEY is missing in .env for server speech-to-text.")

    suffix = Path(filename or "voice.webm").suffix.lower() or ".webm"
    mime_map = {
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
        ".mp4": "audio/mp4",
        ".m4a": "audio/mp4",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
    }
    mime_type = mime_map.get(suffix, "audio/webm")

    form_data: dict[str, str] = {
        "model": "whisper-large-v3-turbo",
        "prompt": (
            "Jax, Tamil, Tanglish, English voice commands: "
            "Parts explode pannu, Wireframe toggle pannu, Activate Coding Mode, RAM status enna sollu."
        ),
    }
    if lang == "ta-IN":
        form_data["language"] = "ta"
    elif lang == "en-US":
        form_data["language"] = "en"

    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data=form_data,
            files={"file": (f"voice{suffix}", audio_bytes, mime_type)},
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Groq Whisper returned HTTP {resp.status_code}: {resp.text[:200]}")

    transcript = (resp.json().get("text") or "").strip()
    return {"text": transcript, "engine": "groq-whisper-large-v3-turbo"}
