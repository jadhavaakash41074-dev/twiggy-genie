import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.schemas.order import EvalTokenRequest, EvalTokenResponse
from app.services.auth_service import create_access_token, hash_password
from app.services.guardrail_service import (
    normalize_allergen_list,
    normalize_diet,
    validate_diet_input,
)
from app.services.rate_limit import eval_token_ip_limiter

DEFAULT_EVAL_NAME = "Aarav Sharma"

router = APIRouter(prefix="/api", tags=["eval"])


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        first = xff.split(",", 1)[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@router.post("/eval/token", response_model=EvalTokenResponse)
async def issue_eval_token(
    payload: EvalTokenRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> EvalTokenResponse:
    allowed, retry_after = eval_token_ip_limiter.allow(f"ip:{_client_ip(request)}")
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many eval token requests. Please wait a moment and try again.",
            headers={"Retry-After": str(retry_after)},
        )
    try:
        validate_diet_input(payload.diet)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    user = User(
        email=f"eval-{uuid.uuid4().hex}@eval.local",
        hashed_password=hash_password(str(uuid.uuid4())),
        name=payload.name if payload.name is not None else DEFAULT_EVAL_NAME,
        diet=normalize_diet(payload.diet),
        allergens=normalize_allergen_list(payload.allergens),
        city=payload.city,
        budget=payload.budget,
        address=payload.address,
        mobile=payload.mobile,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return EvalTokenResponse(token=create_access_token(user.id))
