import json
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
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

router = APIRouter(prefix="/api", tags=["agent"])


@router.post("/agent/chat", response_model=AgentChatResponse)
async def agent_chat(
    payload: AgentChatRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    db: AsyncSession = Depends(get_db),
) -> AgentChatResponse:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    session_id = (
        payload.session_id.strip()
        if payload.session_id and payload.session_id.strip()
        else uuid.uuid4().hex
    )
    mcp_url = resolve_mcp_url(str(request.base_url), request.url.port)

    return await run_agent_turn(
        db=db,
        user=current_user,
        user_token=credentials.credentials,
        message=payload.message,
        session_id=session_id,
        mcp_url=mcp_url,
    )


@router.post("/agent/chat/stream")
async def agent_chat_stream(
    payload: AgentChatRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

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
            db=db,
            user=current_user,
            user_token=credentials.credentials,
            message=payload.message,
            session_id=session_id,
            mcp_url=mcp_url,
            llm=llm,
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
