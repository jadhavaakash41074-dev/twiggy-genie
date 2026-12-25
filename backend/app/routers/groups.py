from fastapi import APIRouter, Depends, Header
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.routers.auth import get_current_user
from app.schemas.group import (
    GroupCreateRequest,
    GroupCreateResponse,
    GroupItemAddRequest,
    GroupItemAddResponse,
    GroupJoinRequest,
    GroupJoinResponse,
    GroupPlaceConfirmResponse,
    GroupPlacePreviewResponse,
    GroupPlaceRequest,
    GroupViewOut,
)
from app.services.auth_service import decode_token, get_user_by_id
from app.services.group_service import (
    add_group_item,
    create_group,
    delete_group_item,
    get_group_view,
    join_group,
    place_group_order,
)

router = APIRouter(prefix="/api", tags=["groups"])
_optional_bearer = HTTPBearer(auto_error=False)


async def _get_optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_optional_bearer),
    db: AsyncSession = Depends(get_db),
) -> User | None:
    if credentials is None or credentials.scheme.lower() != "bearer":
        return None
    user_id = decode_token(credentials.credentials)
    if user_id is None:
        return None
    return await get_user_by_id(db, user_id)


@router.post("/groups", response_model=GroupCreateResponse, status_code=201)
async def create_group_endpoint(
    payload: GroupCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> GroupCreateResponse:
    return await create_group(db, current_user, payload.restaurant_id)


@router.get("/groups/{code}", response_model=GroupViewOut)
async def get_group_endpoint(
    code: str,
    db: AsyncSession = Depends(get_db),
) -> GroupViewOut:
    return await get_group_view(db, code)


@router.post("/groups/{code}/join", response_model=GroupJoinResponse, status_code=201)
async def join_group_endpoint(
    code: str,
    payload: GroupJoinRequest,
    db: AsyncSession = Depends(get_db),
) -> GroupJoinResponse:
    return await join_group(db, code, payload.display_name)


@router.post("/groups/{code}/items", response_model=GroupItemAddResponse)
async def add_group_item_endpoint(
    code: str,
    payload: GroupItemAddRequest,
    x_guest_token: str | None = Header(default=None, alias="X-Guest-Token"),
    optional_user: User | None = Depends(_get_optional_user),
    db: AsyncSession = Depends(get_db),
) -> GroupItemAddResponse:
    return await add_group_item(
        db,
        code,
        payload.dish_id,
        payload.quantity,
        host_user=optional_user,
        guest_token=x_guest_token,
    )


@router.delete("/groups/{code}/items/{item_id}", response_model=GroupViewOut)
async def delete_group_item_endpoint(
    code: str,
    item_id: int,
    x_guest_token: str | None = Header(default=None, alias="X-Guest-Token"),
    optional_user: User | None = Depends(_get_optional_user),
    db: AsyncSession = Depends(get_db),
) -> GroupViewOut:
    return await delete_group_item(
        db,
        code,
        item_id,
        host_user=optional_user,
        guest_token=x_guest_token,
    )


@router.post(
    "/groups/{code}/place",
    response_model=GroupPlacePreviewResponse | GroupPlaceConfirmResponse,
)
async def place_group_order_endpoint(
    code: str,
    payload: GroupPlaceRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> GroupPlacePreviewResponse | GroupPlaceConfirmResponse:
    return await place_group_order(db, code, current_user, payload)
