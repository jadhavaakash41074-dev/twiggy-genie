import asyncio
from datetime import datetime, timedelta, timezone

from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.user import User
from app.schemas.auth import ProfileUpdateRequest, SignupRequest
from app.services.guardrail_service import normalize_allergen_list, normalize_diet, validate_diet_input

ALGORITHM = "HS256"
DEFAULT_EXPIRE_HOURS = 24

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def _token_expiry_delta() -> timedelta:
    expire_hours = getattr(settings, "JWT_EXPIRE_HOURS", None)
    if expire_hours is not None:
        return timedelta(hours=expire_hours)
    expire_minutes = getattr(settings, "ACCESS_TOKEN_EXPIRE_MINUTES", None)
    if expire_minutes is not None:
        return timedelta(minutes=expire_minutes)
    return timedelta(hours=DEFAULT_EXPIRE_HOURS)


def create_access_token(user_id: int) -> str:
    expire = datetime.now(timezone.utc) + _token_expiry_delta()
    payload = {"sub": str(user_id), "exp": expire}
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=ALGORITHM)


def decode_token(token: str) -> int | None:
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[ALGORITHM])
        subject = payload.get("sub")
        if subject is None:
            return None
        return int(subject)
    except (JWTError, ValueError, TypeError):
        return None


def _normalize_email(email: str) -> str:
    return email.strip().lower()


async def get_user_by_email(session: AsyncSession, email: str) -> User | None:
    stmt = select(User).where(User.email == _normalize_email(email))
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_user_by_id(session: AsyncSession, user_id: int) -> User | None:
    stmt = select(User).where(User.id == user_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def create_user(session: AsyncSession, data: SignupRequest) -> User:
    hashed = await asyncio.to_thread(hash_password, data.password)
    try:
        validate_diet_input(data.diet)
    except ValueError as exc:
        from fastapi import HTTPException, status

        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    user = User(
        email=_normalize_email(data.email),
        hashed_password=hashed,
        name=data.name.strip(),
        city=data.city,
        diet=normalize_diet(data.diet),
        allergens=normalize_allergen_list(data.allergens),
        budget=data.budget,
        address=data.address,
        mobile=data.mobile,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user


async def update_user_profile(
    session: AsyncSession,
    user: User,
    data: ProfileUpdateRequest,
) -> User:
    updates = data.model_dump(exclude_unset=True)
    if "name" in updates and updates["name"] is not None:
        user.name = updates["name"].strip()
    if "city" in updates:
        user.city = updates["city"]
    if "diet" in updates:
        try:
            validate_diet_input(updates["diet"])
        except ValueError as exc:
            from fastapi import HTTPException, status

            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
        user.diet = normalize_diet(updates["diet"])
    if "allergens" in updates:
        user.allergens = normalize_allergen_list(updates["allergens"])
    if "budget" in updates:
        user.budget = updates["budget"]
    if "address" in updates:
        user.address = updates["address"]
    if "mobile" in updates:
        user.mobile = updates["mobile"]

    await session.commit()
    await session.refresh(user)
    return user


async def authenticate_user(
    session: AsyncSession,
    email: str,
    password: str,
) -> User | None:
    user = await get_user_by_email(session, email)
    if user is None:
        return None
    password_ok = await asyncio.to_thread(
        verify_password, password, user.hashed_password
    )
    if not password_ok:
        return None
    return user
