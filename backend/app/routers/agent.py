import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.routers.auth import get_current_user, security
from app.schemas.agent import AgentChatRequest, AgentChatResponse
from app.services.agent_service import resolve_mcp_url, run_agent_turn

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
