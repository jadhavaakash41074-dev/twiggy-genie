import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.schemas.order import EvalTokenRequest, EvalTokenResponse
from app.services.auth_service import create_access_token, hash_password
from app.services.guardrail_service import normalize_diet

router = APIRouter(prefix="/api", tags=["eval"])


@router.post("/eval/token", response_model=EvalTokenResponse)
async def issue_eval_token(
    payload: EvalTokenRequest,
    db: AsyncSession = Depends(get_db),
) -> EvalTokenResponse:
    user = User(
        email=f"eval-{uuid.uuid4().hex}@eval.local",
        hashed_password=hash_password(str(uuid.uuid4())),
        name="Eval User",
        diet=normalize_diet(payload.diet),
        allergens=list(payload.allergens) if payload.allergens is not None else [],
        city=payload.city,
        budget=payload.budget,
        address=payload.address,
        mobile=payload.mobile,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return EvalTokenResponse(token=create_access_token(user.id))
