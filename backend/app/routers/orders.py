from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.routers.auth import get_current_user
from app.schemas.order import (
    OrderOut,
    PlaceOrderRequest,
    PreviewRequest,
    PreviewResponse,
)
from app.services.order_service import (
    cancel_order,
    get_order,
    list_orders,
    place_order,
    preview_order,
)

router = APIRouter(prefix="/api", tags=["orders"])


@router.post("/orders/preview", response_model=PreviewResponse)
async def preview_order_endpoint(
    payload: PreviewRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> PreviewResponse:
    return await preview_order(
        db,
        current_user,
        payload.confirm_high_value,
        payment_method=payload.payment_method or "cod",
    )


@router.post(
    "/orders/place",
    response_model=OrderOut,
    status_code=status.HTTP_201_CREATED,
)
async def place_order_endpoint(
    payload: PlaceOrderRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrderOut:
    return await place_order(
        db,
        current_user,
        payload.confirmation_id,
        payment_method=payload.payment_method or "cod",
    )


@router.get("/orders", response_model=list[OrderOut])
async def list_orders_endpoint(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[OrderOut]:
    return await list_orders(db, current_user)


@router.get("/orders/{order_ref}", response_model=OrderOut)
async def get_order_endpoint(
    order_ref: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrderOut:
    return await get_order(db, current_user, order_ref)


@router.post("/orders/{order_ref}/cancel", response_model=OrderOut)
async def cancel_order_endpoint(
    order_ref: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrderOut:
    return await cancel_order(db, current_user, order_ref)
