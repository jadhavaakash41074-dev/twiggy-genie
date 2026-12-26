import json
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials

from app.database import AsyncSessionLocal
from app.models.user import User
from app.routers.auth import get_current_user, security
from app.schemas.agent import AgentChatRequest, AgentChatResponse
from app.services.agent_service import (
    build_llm,
    get_active_model_info,
    resolve_mcp_url,
    run_agent_turn,
    stream_agent_turn,
)
from app.services.auth_service import decode_token, get_user_by_id
from app.services.rate_limit import agent_user_limiter

router = APIRouter(prefix="/api", tags=["agent"])


async def _get_agent_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> User:
    """Authenticate using a short-lived DB session released before the LLM turn."""
    override = request.app.dependency_overrides.get(get_current_user)
    if override is not None:
        result = override()
        return await result if hasattr(result, "__await__") else result

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user_id = decode_token(credentials.credentials)
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    async with AsyncSessionLocal() as session:
        user = await get_user_by_id(session, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def _check_agent_rate_limit(user_id: int) -> None:
    allowed, retry_after = agent_user_limiter.allow(f"user:{user_id}")
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="You're sending messages too fast. Please wait a few seconds and try again.",
            headers={"Retry-After": str(retry_after)},
        )


@router.post("/agent/chat", response_model=AgentChatResponse)
async def agent_chat(
    payload: AgentChatRequest,
    request: Request,
    current_user: User = Depends(_get_agent_user),
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> AgentChatResponse:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    _check_agent_rate_limit(current_user.id)

    session_id = (
        payload.session_id.strip()
        if payload.session_id and payload.session_id.strip()
        else uuid.uuid4().hex
    )
    mcp_url = resolve_mcp_url(str(request.base_url), request.url.port)

    return await run_agent_turn(
        db=None,
        user=current_user,
        user_token=credentials.credentials,
        message=payload.message,
        session_id=session_id,
        mcp_url=mcp_url,
        via_voice=payload.via_voice,
    )


@router.post("/agent/chat/stream")
async def agent_chat_stream(
    payload: AgentChatRequest,
    request: Request,
    current_user: User = Depends(_get_agent_user),
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> StreamingResponse:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    _check_agent_rate_limit(current_user.id)

    # Validate GEMINI_API_KEY before opening the SSE stream so missing key returns 503.
    active_model, _ = get_active_model_info()
    llm = build_llm(active_model)

    session_id = (
        payload.session_id.strip()
        if payload.session_id and payload.session_id.strip()
        else uuid.uuid4().hex
    )
    mcp_url = resolve_mcp_url(str(request.base_url), request.url.port)

    async def _sse_generator() -> AsyncIterator[str]:
        async for event in stream_agent_turn(
            db=None,
            user=current_user,
            user_token=credentials.credentials,
            message=payload.message,
            session_id=session_id,
            mcp_url=mcp_url,
            llm=llm,
            via_voice=payload.via_voice,
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
