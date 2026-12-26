from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.models.user import User
from app.routers.auth import get_current_user
from app.services.rate_limit import voice_transcribe_user_limiter
from app.services.voice_service import (
    MAX_AUDIO_BYTES,
    MAX_AUDIO_DURATION_SECONDS,
    transcribe_audio_bytes,
)

router = APIRouter(prefix="/api", tags=["voice"])


@router.post("/voice/transcribe")
async def transcribe_voice_endpoint(
    audio: UploadFile = File(...),
    duration_seconds: float | None = Form(default=None),
    current_user: User = Depends(get_current_user),
) -> dict[str, str]:
    allowed, retry_after = voice_transcribe_user_limiter.allow(f"user:{current_user.id}")
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many voice requests. Please wait a moment and try again.",
            headers={"Retry-After": str(retry_after)},
        )

    if duration_seconds is not None and duration_seconds > MAX_AUDIO_DURATION_SECONDS + 0.5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Audio clip exceeds {int(MAX_AUDIO_DURATION_SECONDS)} second limit.",
        )

    # Read in memory with size cap (never store or log audio bytes).
    audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty audio upload.",
        )
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio clip is too large (max 2 MB / 15 seconds).",
        )

    text = await transcribe_audio_bytes(
        audio_bytes,
        filename=audio.filename or "voice.webm",
        content_type=audio.content_type or "audio/webm",
    )
    return {"text": text}
