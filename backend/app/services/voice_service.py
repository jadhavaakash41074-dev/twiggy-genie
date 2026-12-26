"""Groq Whisper voice transcription service (in-memory only, zero audio logging)."""

from __future__ import annotations

import logging
import re
import time

import httpx
from fastapi import HTTPException, status

from app.config import settings

logger = logging.getLogger(__name__)

GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_TIMEOUT_SECONDS = 10.0
MAX_AUDIO_BYTES = 2 * 1024 * 1024  # 2 MB cap (plenty for 15s compressed audio)
MAX_AUDIO_DURATION_SECONDS = 15.0

WHISPER_PROMPT_HINT = (
    "Pav Bhaji, Biryani, Masala Dosa, Paneer Butter Masala, Soya Chaap, Momos, "
    "Chole Bhature, Idli, Vada, Dal Makhani, Mumbai, Pune, Bengaluru, Delhi, "
    "Hyderabad, Chennai, Cash on Delivery, UPI, order, confirm, cancel, veg, jain, "
    "flat, house, road, lane, gali, nagar, chowk, sector, society, apartment, floor, "
    "near, opposite, landmark, Andheri, Bandra, Indiranagar, Koramangala, Hitech City, "
    "Connaught Place, Banjara Hills, Kothrud, Shivaji Nagar, T Nagar, 0 1 2 3 4 5 6 7 8 9"
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_WORD_MAP: dict[str, str] = {
    "मुझे": "mujhe",
    "मैं": "main",
    "मेरा": "mera",
    "मेरी": "meri",
    "आप": "aap",
    "मेरा नाम": "mera naam",
    "नाम": "naam",
    "पाव": "pav",
    "भाजी": "bhaji",
    "पनीर": "paneer",
    "बिरयानी": "biryani",
    "डोसा": "dosa",
    "मसाला": "masala",
    "इडली": "idli",
    "वड़ा": "vada",
    "मोमोज": "momos",
    "चाप": "chaap",
    "सोया": "soya",
    "चाट": "chaat",
    "रोटी": "roti",
    "नान": "naan",
    "दाल": "dal",
    "चिकन": "chicken",
    "वेज": "veg",
    "जैन": "jain",
    "अंडा": "anda",
    "मुंबई": "Mumbai",
    "पुणे": "Pune",
    "बेंगलुरु": "Bengaluru",
    "बंगलुरु": "Bengaluru",
    "दिल्ली": "Delhi",
    "हैदराबाद": "Hyderabad",
    "चेन्नई": "Chennai",
    "आर्डर": "order",
    "ऑर्डर": "order",
    "मेनू": "menu",
    "मेन्यू": "menu",
    "कार्ट": "cart",
    "बिल": "bill",
    "बजट": "budget",
    "कन्फर्म": "confirm",
    "कैंसल": "cancel",
    "कैश": "cash",
    "डिलीवरी": "delivery",
    "एड्रेस": "address",
    "मोबाइल": "mobile",
    "नंबर": "number",
    "रुपये": "rupees",
    "रुपए": "rupees",
    "हाँ": "haan",
    "हां": "haan",
    "नहीं": "nahi",
    "करो": "karo",
    "दो": "do",
    "एक": "ek",
    "चाहिए": "chahiye",
    "दिखाओ": "dikhao",
    "बताओ": "batao",
    "और": "aur",
    "में": "mein",
    "मे": "mein",
    "है": "hai",
    "हैं": "hain",
}

_INDEPENDENT_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o",
}
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}
_MATRAS = {
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_DIGITS = {
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}
_NUKTA_MAP = {"क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f"}


def _transliterate_token(token: str) -> str:
    if not _DEVANAGARI_RE.search(token):
        return token
    if token in _WORD_MAP:
        return _WORD_MAP[token]

    out: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        ch = token[i]
        nxt = token[i + 1] if i + 1 < n else ""
        if ch in ("।", "॥"):
            out.append(".")
            i += 1
            continue
        if ch in _DIGITS:
            out.append(_DIGITS[ch])
            i += 1
            continue
        if ch in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[ch])
            i += 1
            continue
        if ch in ("ं", "ँ"):
            out.append("n")
            i += 1
            continue
        if ch == "ः":
            out.append("h")
            i += 1
            continue
        if ch in ("्", "़"):
            i += 1
            continue
        if ch in _CONSONANTS:
            advance = 0
            cons = _CONSONANTS[ch]
            if nxt == "़" and ch in _NUKTA_MAP:
                cons = _NUKTA_MAP[ch]
                advance = 1
            out.append(cons)
            after_idx = i + 1 + advance
            after = token[after_idx] if after_idx < n else ""
            if after == "्":
                i = after_idx + 1
            elif after in _MATRAS:
                out.append(_MATRAS[after])
                i = after_idx + 1
            elif after_idx < n:
                out.append("a")
                i = after_idx
            else:
                i = after_idx
            continue
        if ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def transliterate_to_roman(text: str) -> str:
    raw = str(text or "")
    if not _DEVANAGARI_RE.search(raw):
        return raw
    parts = re.split(r"([\s,.;:!?()\[\]{}\"'—–\-/]+)", raw)
    return "".join(
        _transliterate_token(p) if _DEVANAGARI_RE.search(p) else p for p in parts
    )


async def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    filename: str = "voice.webm",
    content_type: str = "audio/webm",
    http_client: httpx.AsyncClient | None = None,
) -> str:
    """Send in-memory audio bytes to Groq Whisper and return Roman-letter text."""
    api_key = (settings.GROQ_API_KEY or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GROQ_API_KEY is not configured.",
        )

    safe_name = filename.strip() if filename and filename.strip() else "voice.webm"
    safe_type = content_type.strip() if content_type and content_type.strip() else "audio/webm"
    files = {"file": (safe_name, audio_bytes, safe_type)}
    data = {
        "model": settings.GROQ_WHISPER_MODEL,
        "language": "hi",
        "prompt": WHISPER_PROMPT_HINT,
        "response_format": "json",
        "temperature": "0",
    }
    headers = {"Authorization": f"Bearer {api_key}"}

    t0 = time.perf_counter()
    try:
        if http_client is not None:
            resp = await http_client.post(
                GROQ_TRANSCRIBE_URL,
                headers=headers,
                data=data,
                files=files,
                timeout=GROQ_TIMEOUT_SECONDS,
            )
        else:
            async with httpx.AsyncClient(timeout=GROQ_TIMEOUT_SECONDS) as client:
                resp = await client.post(
                    GROQ_TRANSCRIBE_URL,
                    headers=headers,
                    data=data,
                    files=files,
                )
    except httpx.TimeoutException:
        logger.warning("groq_whisper_timeout")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Voice transcription timed out.",
        ) from None
    except Exception as exc:
        logger.warning("groq_whisper_error=%s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Voice transcription service unavailable.",
        ) from None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info("groq_whisper_latency_ms=%.1f status=%d", elapsed_ms, resp.status_code)

    if resp.status_code >= 400:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Voice transcription failed.",
        )

    payload = resp.json()
    raw_text = str(payload.get("text") or "").strip()
    return " ".join(transliterate_to_roman(raw_text).split())
