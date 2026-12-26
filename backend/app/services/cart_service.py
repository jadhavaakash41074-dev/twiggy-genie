from fastapi import HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.cart import CartItem
from app.models.restaurant import Dish, Restaurant
from app.models.user import User
from app.schemas.commerce import CartItemOut, CartOut
from app.services.guardrail_service import (
    check_allergens,
    check_city,
    check_diet,
    check_restaurant_open,
)


async def get_cart_items(session: AsyncSession, user_id: int) -> list[CartItem]:
    stmt = (
        select(CartItem)
        .where(CartItem.user_id == user_id)
        .order_by(CartItem.id.asc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def add_to_cart(
    session: AsyncSession,
    user: User,
    dish_id: str,
    quantity: int,
    *,
    replace_cart: bool = False,
) -> CartItem | None:
    if quantity < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Quantity must be 0 or greater (use 0 to remove an item).",
        )
    if quantity == 0:
        await set_cart_quantity(session, user, dish_id, 0)
        return None

    stmt = (
        select(Dish, Restaurant)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(Dish.id == dish_id)
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dish '{dish_id}' not found",
        )

    dish, restaurant = row

    check_restaurant_open(restaurant)
    check_diet(user.diet, dish.veg_type, dish.jain_friendly)
    check_allergens(user.allergens or [], dish.allergens or [])
    check_city(user.city, restaurant.city)

    existing_items = await get_cart_items(session, user.id)
    if existing_items and any(
        item.restaurant_id != dish.restaurant_id for item in existing_items
    ):
        if replace_cart:
            await session.execute(delete(CartItem).where(CartItem.user_id == user.id))
            existing_items = []
        else:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Cart contains items from another restaurant. "
                    "Clear cart first or retry with replace_cart=true."
                ),
            )

    matching_item = next(
        (item for item in existing_items if item.dish_id == dish.id),
        None,
    )
    if matching_item is not None:
        matching_item.quantity += quantity
        cart_item = matching_item
    else:
        cart_item = CartItem(
            user_id=user.id,
            dish_id=dish.id,
            restaurant_id=dish.restaurant_id,
            quantity=quantity,
        )
        session.add(cart_item)

    try:
        await session.commit()
        await session.refresh(cart_item)
        return cart_item
    except IntegrityError:
        await session.rollback()
        retry_items = await get_cart_items(session, user.id)
        if retry_items and any(
            item.restaurant_id != dish.restaurant_id for item in retry_items
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cart contains items from another restaurant. Clear cart first.",
            )
        existing = next((item for item in retry_items if item.dish_id == dish.id), None)
        if existing is None:
            raise
        existing.quantity += quantity
        await session.commit()
        await session.refresh(existing)
        return existing


async def set_cart_quantity(
    session: AsyncSession,
    user: User,
    dish_id: str,
    quantity: int,
) -> CartOut:
    if quantity < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Quantity must be 0 or greater",
        )

    existing_items = await get_cart_items(session, user.id)
    matching_item = next(
        (item for item in existing_items if item.dish_id == dish_id),
        None,
    )

    if quantity == 0:
        if matching_item is None:
            dish_exists = await session.get(Dish, dish_id)
            if dish_exists is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Dish '{dish_id}' not found",
                )
            return await view_cart(session, user.id)
        await session.delete(matching_item)
        await session.commit()
        return await view_cart(session, user.id)

    stmt = (
        select(Dish, Restaurant)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(Dish.id == dish_id)
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dish '{dish_id}' not found",
        )

    dish, restaurant = row

    check_restaurant_open(restaurant)
    check_diet(user.diet, dish.veg_type, dish.jain_friendly)
    check_allergens(user.allergens or [], dish.allergens or [])
    check_city(user.city, restaurant.city)

    if existing_items and any(
        item.restaurant_id != dish.restaurant_id for item in existing_items
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cart contains items from another restaurant. Clear cart first.",
        )

    if matching_item is not None:
        matching_item.quantity = quantity
    else:
        session.add(
            CartItem(
                user_id=user.id,
                dish_id=dish.id,
                restaurant_id=dish.restaurant_id,
                quantity=quantity,
            )
        )

    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        retry_items = await get_cart_items(session, user.id)
        if retry_items and any(
            item.restaurant_id != dish.restaurant_id for item in retry_items
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cart contains items from another restaurant. Clear cart first.",
            )
        existing = next((item for item in retry_items if item.dish_id == dish_id), None)
        if existing is None:
            raise
        existing.quantity = quantity
        await session.commit()
    return await view_cart(session, user.id)


async def view_cart(session: AsyncSession, user_id: int) -> CartOut:
    stmt = (
        select(CartItem, Dish)
        .join(Dish, CartItem.dish_id == Dish.id)
        .where(CartItem.user_id == user_id)
        .order_by(CartItem.id.asc())
    )
    rows = (await session.execute(stmt)).all()

    items: list[CartItemOut] = []
    total = 0
    for cart_item, dish in rows:
        unit_price = int(round(dish.price))
        line_total = unit_price * cart_item.quantity
        total += line_total
        items.append(
            CartItemOut(
                dish_id=cart_item.dish_id,
                name=dish.name,
                quantity=cart_item.quantity,
                price=unit_price,
                line_total=line_total,
                restaurant_id=cart_item.restaurant_id,
            )
        )

    restaurant_id = items[0].restaurant_id if items else None
    restaurant_name = None
    if restaurant_id is not None:
        restaurant = await session.get(Restaurant, restaurant_id)
        restaurant_name = restaurant.name if restaurant is not None else restaurant_id
    return CartOut(
        items=items,
        total=total,
        subtotal=total,
        item_count=sum(i.quantity for i in items),
        restaurant_id=restaurant_id,
        restaurant_name=restaurant_name,
    )


async def clear_cart(session: AsyncSession, user_id: int) -> None:
    await session.execute(delete(CartItem).where(CartItem.user_id == user_id))
    await session.commit()
