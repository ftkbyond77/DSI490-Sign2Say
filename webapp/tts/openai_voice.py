"""OpenAI voice for /speak (อักษรเป็นเสียง), opt-in from the page's advanced settings. Separate from the local v4 voice: nothing here touches it.

One Realtime-API session per sentence (WebSocket, text in → audio out). The model is told to read the text aloud verbatim (it is a voice,
not a chat partner); the face emotion becomes a short tone instruction. Audio = PCM16 24 kHz mono → WAV. The model's own transcript of
what it said is compared with the text (character overlap) and one retry is made when it drifted, so an answer/translation is not spoken.

  OPENAI_API_KEY        required (root .env, passed by docker-compose); without it the endpoint answers 503 and the page hides the option
  OPENAI_VOICE_MODEL    default gpt-realtime-2.1-mini
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import wave
from difflib import SequenceMatcher

MODEL = os.environ.get("OPENAI_VOICE_MODEL", "gpt-realtime-2.1-mini")
VOICES = {"male": ["cedar", "alloy", "ash", "echo", "verse"], "female": ["marin", "ballad", "coral", "sage", "shimmer"]}
ALL_VOICES = [v for vs in VOICES.values() for v in vs]
SR = 24000

TONE = {
    "neutral": "a natural, calm and friendly tone",
    "happy": "a cheerful, warm, smiling tone",
    "sad": "a soft, slower, sad tone",
    "angry": "a firm, annoyed tone (not shouting)",
    "fear": "a nervous, worried tone",
    "disgust": "a displeased, put-off tone",
    "surprise": "a surprised, lively tone",
}


def key() -> str:
    return os.environ.get("OPENAI_API_KEY", "").strip()


def _instructions(emotion: str, intensity: float) -> str:
    tone = TONE.get(emotion, TONE["neutral"])
    how = "" if emotion == "neutral" else (" very clearly" if intensity >= 0.6 else " slightly" if intensity < 0.4 else "")
    return ("You are a text-to-speech voice for a deaf person who types what they want to say. Read the user's message aloud EXACTLY as written, "
            "word for word, in its own language (usually Thai), with natural Thai pronunciation. Never answer it, translate it, add words, "
            f"greet, or comment. Speak in{how} {tone}.")


def _norm(s: str) -> str:
    return re.sub(r"[\s.,!?…\"'“”()\-]+", "", s.lower())


def match(text: str, said: str) -> float:
    a, b = _norm(text), _norm(said)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _events(text: str, voice: str, emotion: str, intensity: float, timeout: float, said: list):
    """Yield PCM16 chunks as the model speaks; its transcript is appended to `said`.
    Once the response is complete the socket is closed in the background: the close handshake with OpenAI takes ~2 s, and doing it
    inline kept the HTTP stream (and the page's speak button) open long after the voice had finished."""
    from websockets.sync.client import connect                       # websockets ships with uvicorn[standard]
    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    ws = connect(url, additional_headers={"Authorization": f"Bearer {key()}"}, open_timeout=timeout, max_size=None)
    complete = False
    try:
        ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "output_modalities": ["audio"], "instructions": _instructions(emotion, intensity),
            "audio": {"output": {"voice": voice, "format": {"type": "audio/pcm", "rate": SR}}}}}))
        ws.send(json.dumps({"type": "conversation.item.create", "item": {"type": "message", "role": "user",
                                                                        "content": [{"type": "input_text", "text": text}]}}))
        ws.send(json.dumps({"type": "response.create"}))
        end, n = time.time() + timeout, 0
        while time.time() < end:
            m = json.loads(ws.recv(timeout=max(0.1, end - time.time())))
            t = m.get("type", "")
            if t in ("response.output_audio.delta", "response.audio.delta"):
                b = base64.b64decode(m["delta"]); n += len(b)
                yield b
            elif t in ("response.output_audio_transcript.delta", "response.audio_transcript.delta"):
                said.append(m.get("delta", ""))
            elif t == "error":
                raise RuntimeError((m.get("error") or {}).get("message", "openai error"))
            elif t == "response.done":
                st = (m.get("response") or {}).get("status")
                if st not in (None, "completed"):
                    raise RuntimeError(f"openai response {st}: {(m.get('response') or {}).get('status_details')}")
                complete = True
                break
        else:
            raise TimeoutError("openai voice timed out")
    finally:
        if complete:
            threading.Thread(target=ws.close, daemon=True).start()
        else:
            ws.close()
    if not n:
        raise RuntimeError("openai returned no audio")


def stream(text: str, voice: str, emotion: str = "neutral", intensity: float = 0.5, timeout: float = 25.0):
    """PCM16 chunks for the browser, as they arrive (no drift retry: the audio is already playing; Thai text was read verbatim in tests)."""
    return _events(text, voice, emotion, intensity, timeout, [])


def to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm)
    return buf.getvalue()


def _once(text: str, voice: str, emotion: str, intensity: float, timeout: float) -> tuple[bytes, str]:
    said: list[str] = []
    pcm = b"".join(_events(text, voice, emotion, intensity, timeout, said))
    return to_wav(pcm), "".join(said)


def speak(text: str, voice: str, emotion: str = "neutral", intensity: float = 0.5, timeout: float = 25.0) -> tuple[bytes, str, float]:
    """→ (wav bytes, what the model said, match 0..1). One retry when the spoken words drifted from the text (match < 0.6)."""
    if not key():
        raise PermissionError("OPENAI_API_KEY is not set")
    if voice not in ALL_VOICES:
        raise ValueError(f"unknown voice {voice!r}; use one of {ALL_VOICES}")
    best = None
    for _ in range(2):
        wav, said = _once(text, voice, emotion, intensity, timeout)
        r = match(text, said)
        if best is None or r > best[2]:
            best = (wav, said, r)
        if r >= 0.6:
            break
    return best
