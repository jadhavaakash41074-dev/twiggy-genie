from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.user import User
from app.routers.auth import get_current_user
from app.schemas.commerce import CartAddRequest, CartOut, CartSetQuantityRequest
from app.services.cart_service import (
    add_to_cart,
    clear_cart,
    set_cart_quantity,
    view_cart,
)

router = APIRouter(prefix="/api", tags=["cart"])


@router.post("/cart/add", response_model=CartOut)
async def add_item_to_cart(
    payload: CartAddRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartOut:
    if payload.quantity == 0:
        return await set_cart_quantity(db, current_user, payload.dish_id, 0)
    await add_to_cart(
        db,
        current_user,
        payload.dish_id,
        payload.quantity,
        replace_cart=payload.replace_cart,
    )
    return await view_cart(db, current_user.id)


@router.patch("/cart/items/{dish_id}", response_model=CartOut)
async def update_cart_item_quantity(
    dish_id: str,
    payload: CartSetQuantityRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartOut:
    return await set_cart_quantity(db, current_user, dish_id, payload.quantity)


@router.get("/cart", response_model=CartOut)
async def get_cart(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartOut:
    return await view_cart(db, current_user.id)


@router.delete("/cart")
async def delete_cart(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, bool]:
    await clear_cart(db, current_user.id)
    return {"cleared": True}
