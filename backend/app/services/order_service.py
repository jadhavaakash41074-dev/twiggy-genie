import hashlib
import math
import secrets
import uuid
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.cart import CartItem
from app.models.order import Order, OrderConfirmation, OrderItem
from app.models.restaurant import Dish, Restaurant
from app.models.user import User
from app.schemas.auth import is_missing_delivery_name
from app.schemas.commerce import CartItemOut
from app.schemas.order import OrderItemOut, OrderOut, PreviewResponse, normalize_payment_method
from app.services.guardrail_service import (
    check_allergens,
    check_budget,
    check_city,
    check_diet,
    check_restaurant_open,
)
from app.services.restaurant_service import (
    CITY_CENTERS,
    DEFAULT_TRAVEL_MINUTES,
    MAX_TRAVEL_MINUTES,
    compute_distance_km,
    haversine_km,
)

CONFIRMATION_TTL_MINUTES = 5
HIGH_VALUE_THRESHOLD = 2000
MAX_SIMULATED_DELIVERY_SECONDS = 300  # 5 min demo cap for lifecycle simulation
_ORDER_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_pending_high_value_previews: dict[tuple[int, str], float] = {}


def clear_high_value_previews() -> None:
    _pending_high_value_previews.clear()

ORDER_STATUS_LABELS = {
    "PLACED": "Order placed",
    "ACCEPTED": "Accepted by restaurant",
    "PREPARING": "Being prepared",
    "OUT_FOR_DELIVERY": "Out for delivery",
    "DELIVERED": "Delivered",
    "CANCELLED": "Cancelled",
}

TERMINAL_ORDER_STATUSES = frozenset({"DELIVERED", "CANCELLED"})
CANCELLABLE_ORDER_STATUSES = frozenset({"PLACED", "ACCEPTED", "PREPARING"})


def _normalize_payment_or_400(payment_method: str | None) -> str:
    try:
        return normalize_payment_method(payment_method)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "INVALID_PAYMENT_METHOD",
                "message": str(exc),
            },
        ) from None


def build_refund_message(payment_method: str | None, total: int) -> str:
    pm = (payment_method or "cod").strip().lower()
    if pm == "upi":
        return f"Rs {int(total)} refund 2-3 din me aa jayega (simulated)."
    return "Koi payment nahi kata tha."


def generate_order_code() -> str:
    suffix = "".join(secrets.choice(_ORDER_CODE_ALPHABET) for _ in range(6))
    return f"TG-{suffix}"


async def _allocate_unique_order_code(session: AsyncSession) -> str:
    for _ in range(10):
        candidate = generate_order_code()
        existing = await session.scalar(
            select(Order.id).where(Order.order_code == candidate)
        )
        if existing is None:
            return candidate
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Could not generate unique order code",
    )


async def _resolve_order(session: AsyncSession, order_ref: int | str) -> Order | None:
    if isinstance(order_ref, int):
        return await session.get(Order, order_ref)
    cleaned = str(order_ref).strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return await session.get(Order, int(cleaned))
    stmt = select(Order).where(func.upper(Order.order_code) == cleaned.upper())
    return (await session.execute(stmt)).scalar_one_or_none()


def compute_cart_hash(
    restaurant_id: str,
    entries: Sequence[tuple[str, int, int]],
) -> str:
    """SHA-256 hash of restaurant_id and sorted (dish_id, quantity, unit_price)."""
    parts = sorted(
        f"{dish_id}:{quantity}:{unit_price}"
        for dish_id, quantity, unit_price in entries
    )
    payload = f"{restaurant_id}|{'|'.join(parts)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_order_eta(
    restaurant: Restaurant,
    user_city: str | None,
    dishes: Sequence[Dish],
) -> int:
    """Order ETA uses MAX prep_minutes across ordered dishes + distance travel."""
    prep = max((int(d.prep_minutes) for d in dishes), default=15)

    center = (
        CITY_CENTERS.get(user_city.strip().lower())
        if user_city and user_city.strip()
        else None
    )
    if center is not None:
        distance_km = haversine_km(
            center[0],
            center[1],
            restaurant.lat,
            restaurant.lng,
        )
        travel_minutes = min(5 + math.ceil(distance_km * 3), MAX_TRAVEL_MINUTES)
    else:
        travel_minutes = DEFAULT_TRAVEL_MINUTES

    return int(prep + travel_minutes)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def get_status_label(order_status: str) -> str:
    return ORDER_STATUS_LABELS.get(order_status, order_status)


def _simulated_total_seconds(order: Order) -> float:
    eta_seconds = max(int(order.eta_minutes or 5), 1) * 60
    return float(min(eta_seconds, MAX_SIMULATED_DELIVERY_SECONDS))


def compute_status(order: Order, now: datetime | None = None) -> str:
    if order.status == "CANCELLED":
        return "CANCELLED"
    if now is None:
        now = datetime.now(timezone.utc)
    elapsed = max(0.0, (_ensure_utc(now) - _ensure_utc(order.placed_at)).total_seconds())
    total_sim = _simulated_total_seconds(order)
    ratio = elapsed / total_sim
    if ratio < 0.05:
        return "PLACED"
    if ratio < 0.15:
        return "ACCEPTED"
    if ratio < 0.60:
        return "PREPARING"
    if ratio < 1.00:
        return "OUT_FOR_DELIVERY"
    return "DELIVERED"


def compute_minutes_remaining(order: Order, current_status: str, now: datetime | None = None) -> int:
    if current_status in TERMINAL_ORDER_STATUSES:
        return 0
    if now is None:
        now = datetime.now(timezone.utc)
    elapsed = max(0.0, (_ensure_utc(now) - _ensure_utc(order.placed_at)).total_seconds())
    total_sim = _simulated_total_seconds(order)
    remaining_ratio = max(0.0, 1.0 - (elapsed / total_sim))
    eta = max(int(order.eta_minutes or 1), 1)
    return max(1, math.ceil(eta * remaining_ratio))


async def _load_cart_bundle(
    session: AsyncSession,
    user_id: int,
) -> list[tuple[CartItem, Dish, Restaurant]]:
    stmt = (
        select(CartItem, Dish, Restaurant)
        .join(Dish, CartItem.dish_id == Dish.id)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(CartItem.user_id == user_id)
        .order_by(CartItem.id.asc())
    )
    return list((await session.execute(stmt)).all())


def _validate_bundle_and_compute(
    user: User,
    rows: list[tuple[CartItem, Dish, Restaurant]],
) -> tuple[Restaurant, list[Dish], list[CartItemOut], int, str]:
    restaurant_ids = {rest.id for _, _, rest in rows}
    if len(restaurant_ids) != 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cart contains items from multiple restaurants. Clear cart first.",
        )

    restaurant = rows[0][2]
    dishes: list[Dish] = []
    item_outs: list[CartItemOut] = []
    hash_entries: list[tuple[str, int, int]] = []
    total = 0

    for cart_item, dish, rest in rows:
        check_restaurant_open(rest)
        check_diet(user.diet, dish.veg_type, dish.jain_friendly)
        check_allergens(user.allergens or [], dish.allergens or [])
        check_city(user.city, rest.city)

        unit_price = int(round(dish.price))
        line_total = unit_price * cart_item.quantity
        total += line_total

        dishes.append(dish)
        hash_entries.append((dish.id, cart_item.quantity, unit_price))
        item_outs.append(
            CartItemOut(
                dish_id=dish.id,
                name=dish.name,
                quantity=cart_item.quantity,
                price=unit_price,
                line_total=line_total,
                restaurant_id=rest.id,
            )
        )

    cart_hash = compute_cart_hash(restaurant.id, hash_entries)
    return restaurant, dishes, item_outs, total, cart_hash


def _require_delivery_name(user: User) -> str:
    if is_missing_delivery_name(user.name):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "NAME_MISSING",
                "message": "Ask user for full delivery name before preview.",
            },
        )
    return " ".join((user.name or "").strip().split())


async def preview_order(
    session: AsyncSession,
    user: User,
    confirm_high_value: bool = False,
    payment_method: str | None = "cod",
) -> PreviewResponse:
    pm = _normalize_payment_or_400(payment_method)
    delivery_name = _require_delivery_name(user)
    rows = await _load_cart_bundle(session, user.id)
    if not rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cart is empty",
        )

    restaurant, dishes, item_outs, total, cart_hash = _validate_bundle_and_compute(
        user,
        rows,
    )
    # Enforce budget limit first (still hard-blocks orders over user budget).
    check_budget(total, user.budget, confirm_high_value=True)

    eta_minutes = compute_order_eta(restaurant, user.city, dishes)
    now = datetime.now(timezone.utc)
    now_mono = now.timestamp()

    # Two-step high-value (> Rs 2000) server gate:
    # First preview call ALWAYS returns RECONFIRM_REQUIRED with NO confirmation_id,
    # even if confirm_high_value=True was sent prematurely.
    if total > HIGH_VALUE_THRESHOLD:
        hv_key = (user.id, cart_hash)
        seen_ts = _pending_high_value_previews.get(hv_key)
        is_fresh_seen = (
            seen_ts is not None
            and (now_mono - seen_ts) <= CONFIRMATION_TTL_MINUTES * 60
        )
        if not is_fresh_seen or not confirm_high_value:
            _pending_high_value_previews[hv_key] = now_mono
            if len(_pending_high_value_previews) > 2000:
                oldest = min(_pending_high_value_previews, key=_pending_high_value_previews.get)
                _pending_high_value_previews.pop(oldest, None)
            return PreviewResponse(
                status="RECONFIRM_REQUIRED",
                message=(
                    f"Order total Rs {total} is above Rs {HIGH_VALUE_THRESHOLD}. "
                    "Please review the bill and confirm again by calling "
                    "preview_order(confirm_high_value=true)."
                ),
                confirmation_id=None,
                restaurant_id=restaurant.id,
                restaurant_name=restaurant.name,
                restaurant_city=restaurant.city,
                distance_km=compute_distance_km(restaurant, user.city),
                items=item_outs,
                total=total,
                eta_minutes=eta_minutes,
                delivery_name=delivery_name,
                delivery_address=user.address,
                delivery_mobile=user.mobile,
                payment_method=pm,
                name_missing=False,
                address_missing=not (user.address and user.address.strip()),
                mobile_missing=not (user.mobile and user.mobile.strip()),
                expires_at=None,
                requires_high_value_confirmation=True,
            )
        _pending_high_value_previews.pop(hv_key, None)

    expires_at = now + timedelta(minutes=CONFIRMATION_TTL_MINUTES)

    confirmation = OrderConfirmation(
        id=uuid.uuid4().hex,
        user_id=user.id,
        cart_hash=cart_hash,
        total=total,
        expires_at=expires_at,
        used_at=None,
    )
    session.add(confirmation)
    await session.commit()
    await session.refresh(confirmation)

    return PreviewResponse(
        status="READY",
        message=None,
        confirmation_id=confirmation.id,
        restaurant_id=restaurant.id,
        restaurant_name=restaurant.name,
        restaurant_city=restaurant.city,
        distance_km=compute_distance_km(restaurant, user.city),
        items=item_outs,
        total=total,
        eta_minutes=eta_minutes,
        delivery_name=delivery_name,
        delivery_address=user.address,
        delivery_mobile=user.mobile,
        payment_method=pm,
        name_missing=False,
        address_missing=not (user.address and user.address.strip()),
        mobile_missing=not (user.mobile and user.mobile.strip()),
        expires_at=confirmation.expires_at,
        requires_high_value_confirmation=total > HIGH_VALUE_THRESHOLD,
    )


async def place_order(
    session: AsyncSession,
    user: User,
    confirmation_id: str,
    payment_method: str | None = "cod",
) -> OrderOut:
    pm = _normalize_payment_or_400(payment_method)
    _require_delivery_name(user)
    conf_stmt = (
        select(OrderConfirmation)
        .where(OrderConfirmation.id == confirmation_id)
        .with_for_update()
    )
    confirmation = (await session.execute(conf_stmt)).scalar_one_or_none()
    if confirmation is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid confirmation_id",
        )
    if confirmation.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Confirmation does not belong to current user",
        )
    if confirmation.used_at is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confirmation already used",
        )

    now = datetime.now(timezone.utc)
    if _ensure_utc(confirmation.expires_at) < now:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confirmation expired",
        )

    rows = await _load_cart_bundle(session, user.id)
    if not rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cart changed after preview, preview again",
        )

    # Compute current cart hash first so cart edits trigger the explicit mismatch error.
    restaurant_ids = {rest.id for _, _, rest in rows}
    if len(restaurant_ids) != 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cart changed after preview, preview again",
        )
    current_entries = [
        (dish.id, cart_item.quantity, int(round(dish.price)))
        for cart_item, dish, _ in rows
    ]
    current_hash = compute_cart_hash(rows[0][2].id, current_entries)
    if current_hash != confirmation.cart_hash:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cart changed after preview, preview again",
        )

    restaurant, dishes, item_outs, total, _ = _validate_bundle_and_compute(user, rows)
    # Confirmation was already issued via preview_order (which enforced confirm_high_value).
    check_budget(
        total,
        user.budget,
        confirm_high_value=(confirmation.total > HIGH_VALUE_THRESHOLD),
    )

    eta_minutes = compute_order_eta(restaurant, user.city, dishes)

    order_code = await _allocate_unique_order_code(session)
    order = Order(
        order_code=order_code,
        user_id=user.id,
        restaurant_id=restaurant.id,
        status="PLACED",
        payment_method=pm,
        total=total,
        eta_minutes=eta_minutes,
        delivery_address=user.address,
        delivery_mobile=user.mobile,
        placed_at=now,
    )
    session.add(order)
    await session.flush()

    order_items: list[OrderItem] = []
    for item_out in item_outs:
        oi = OrderItem(
            order_id=order.id,
            dish_id=item_out.dish_id,
            dish_name=item_out.name,
            unit_price=item_out.price,
            quantity=item_out.quantity,
            line_total=item_out.line_total,
        )
        session.add(oi)
        order_items.append(oi)

    confirmation.used_at = now
    await session.execute(delete(CartItem).where(CartItem.user_id == user.id))
    await session.commit()
    await session.refresh(order)

    return OrderOut(
        id=order.id,
        order_code=order.order_code or f"TG-{order.id:06d}",
        restaurant_id=order.restaurant_id,
        restaurant_name=restaurant.name,
        restaurant_city=restaurant.city,
        status=order.status,
        status_label=get_status_label(order.status),
        payment_method=order.payment_method or "cod",
        total=order.total,
        eta_minutes=order.eta_minutes,
        minutes_remaining=compute_minutes_remaining(order, order.status, now),
        delivery_address=order.delivery_address,
        delivery_mobile=order.delivery_mobile,
        placed_at=order.placed_at,
        items=[OrderItemOut.model_validate(oi) for oi in order_items],
    )


async def _build_order_out(
    session: AsyncSession,
    order: Order,
    now: datetime | None = None,
) -> OrderOut:
    restaurant = await session.get(Restaurant, order.restaurant_id)
    restaurant_name = restaurant.name if restaurant is not None else order.restaurant_id
    restaurant_city = restaurant.city if restaurant is not None else None
    items = (
        await session.execute(
            select(OrderItem)
            .where(OrderItem.order_id == order.id)
            .order_by(OrderItem.id.asc())
        )
    ).scalars().all()
    return OrderOut(
        id=order.id,
        order_code=order.order_code or f"TG-{order.id:06d}",
        restaurant_id=order.restaurant_id,
        restaurant_name=restaurant_name,
        restaurant_city=restaurant_city,
        status=order.status,
        status_label=get_status_label(order.status),
        payment_method=order.payment_method or "cod",
        refund_message=(
            build_refund_message(order.payment_method, order.total)
            if order.status == "CANCELLED"
            else None
        ),
        total=order.total,
        eta_minutes=order.eta_minutes,
        minutes_remaining=compute_minutes_remaining(order, order.status, now),
        delivery_address=order.delivery_address,
        delivery_mobile=order.delivery_mobile,
        placed_at=order.placed_at,
        items=[OrderItemOut.model_validate(oi) for oi in items],
    )


async def get_order(
    session: AsyncSession,
    user: User,
    order_id: int | str,
    now: datetime | None = None,
) -> OrderOut:
    order = await _resolve_order(session, order_id)
    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order {order_id} not found",
        )
    if order.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Order does not belong to current user",
        )

    if now is None:
        now = datetime.now(timezone.utc)
    new_status = compute_status(order, now)
    if new_status != order.status:
        order.status = new_status
        await session.commit()
        await session.refresh(order)

    return await _build_order_out(session, order, now=now)


async def list_orders(
    session: AsyncSession,
    user: User,
    now: datetime | None = None,
    limit: int = 20,
) -> list[OrderOut]:
    safe_limit = min(max(int(limit), 1), 100)
    orders = list(
        (
            await session.execute(
                select(Order)
                .where(Order.user_id == user.id)
                .order_by(Order.placed_at.desc(), Order.id.desc())
                .limit(safe_limit)
            )
        ).scalars().all()
    )
    if not orders:
        return []

    if now is None:
        now = datetime.now(timezone.utc)
    dirty = False
    for order in orders:
        new_status = compute_status(order, now)
        if new_status != order.status:
            order.status = new_status
            dirty = True
    if dirty:
        await session.commit()

    order_ids = [o.id for o in orders]
    rest_ids = list({o.restaurant_id for o in orders})

    items = (
        await session.execute(
            select(OrderItem)
            .where(OrderItem.order_id.in_(order_ids))
            .order_by(OrderItem.id.asc())
        )
    ).scalars().all()
    items_by_order: dict[int, list[OrderItem]] = defaultdict(list)
    for item in items:
        items_by_order[item.order_id].append(item)

    rests = (
        await session.execute(select(Restaurant).where(Restaurant.id.in_(rest_ids)))
    ).scalars().all()
    rest_names = {r.id: r.name for r in rests}
    rest_cities = {r.id: r.city for r in rests}

    return [
        OrderOut(
            id=o.id,
            order_code=o.order_code or f"TG-{o.id:06d}",
            restaurant_id=o.restaurant_id,
            restaurant_name=rest_names.get(o.restaurant_id, o.restaurant_id),
            restaurant_city=rest_cities.get(o.restaurant_id),
            status=o.status,
            status_label=get_status_label(o.status),
            payment_method=o.payment_method or "cod",
            refund_message=(
                build_refund_message(o.payment_method, o.total)
                if o.status == "CANCELLED"
                else None
            ),
            total=o.total,
            eta_minutes=o.eta_minutes,
            minutes_remaining=compute_minutes_remaining(o, o.status, now),
            delivery_address=o.delivery_address,
            delivery_mobile=o.delivery_mobile,
            placed_at=o.placed_at,
            items=[OrderItemOut.model_validate(oi) for oi in items_by_order[o.id]],
        )
        for o in orders
    ]


async def cancel_order(
    session: AsyncSession,
    user: User,
    order_id: int | str,
    now: datetime | None = None,
) -> OrderOut:
    order = await _resolve_order(session, order_id)
    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order {order_id} not found",
        )
    if order.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Order does not belong to current user",
        )

    if now is None:
        now = datetime.now(timezone.utc)
    old_status = order.status
    new_status = compute_status(order, now)
    if new_status != order.status:
        order.status = new_status

    if order.status == "CANCELLED":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "ALREADY_CANCELLED",
                "stage": "cancelled",
                "message": "This order is already cancelled.",
            },
        )

    if order.status not in CANCELLABLE_ORDER_STATUSES:
        if new_status != old_status:
            await session.commit()
        stage_key = order.status.lower()
        if order.status == "OUT_FOR_DELIVERY":
            msg = "Order is out for delivery and cannot be cancelled."
        elif order.status == "DELIVERED":
            msg = "Order has already been delivered and cannot be cancelled."
        else:
            msg = f"Cannot cancel order in status '{order.status}'."
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "CANCEL_NOT_ALLOWED",
                "stage": stage_key,
                "message": msg,
            },
        )

    order.status = "CANCELLED"
    order.cancelled_at = now
    await session.commit()
    await session.refresh(order)

    return await _build_order_out(session, order, now=now)


_VAGUE_ADDRESSES = frozenset(
    {
        "ghar",
        "home",
        "my home",
        "mera ghar",
        "meri ghar",
        "office",
        "my office",
        "yahi",
        "yaha",
        "yahan",
        "idhar",
        "here",
        "same",
        "same place",
        "same address",
    }
)


def validate_delivery_address(raw_address: str | None) -> str:
    cleaned = " ".join(str(raw_address or "").strip().split())
    low = cleaned.lower().strip(".,!?;:")
    if not cleaned or low in _VAGUE_ADDRESSES or len(cleaned) < 10 or len(cleaned.split()) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "INVALID_ADDRESS",
                "message": (
                    "Please provide a complete delivery address with house/flat number, "
                    "area, and a nearby landmark."
                ),
            },
        )
    if len(cleaned) > 300:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "INVALID_ADDRESS",
                "message": "Delivery address is too long (max 300 characters).",
            },
        )
    return cleaned


async def update_delivery_address(
    session: AsyncSession,
    user: User,
    order_id: int | str,
    new_address: str,
    now: datetime | None = None,
) -> dict:
    """Update delivery_address on an active order owned by user (PLACED/ACCEPTED/PREPARING).

    Does NOT modify user.address; strict per-user isolation.
    """
    order = await _resolve_order(session, order_id)
    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order {order_id} not found",
        )
    if order.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Order does not belong to current user",
        )

    if now is None:
        now = datetime.now(timezone.utc)
    old_status = order.status
    new_status = compute_status(order, now)
    if new_status != order.status:
        order.status = new_status

    if order.status not in CANCELLABLE_ORDER_STATUSES:
        if new_status != old_status:
            await session.commit()
        stage_key = order.status.lower()
        if order.status == "OUT_FOR_DELIVERY":
            msg = "Order is already out for delivery, so the address cannot be changed."
        elif order.status == "DELIVERED":
            msg = "Order has already been delivered, so the address cannot be changed."
        elif order.status == "CANCELLED":
            msg = "Order is cancelled, so the address cannot be changed."
        else:
            msg = f"Cannot change address in status '{order.status}'."
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "ADDRESS_CHANGE_NOT_ALLOWED",
                "stage": stage_key,
                "message": msg,
            },
        )

    cleaned_address = validate_delivery_address(new_address)
    old_address = order.delivery_address
    order.delivery_address = cleaned_address
    await session.commit()
    await session.refresh(order)

    order_out = await _build_order_out(session, order, now=now)
    return {
        "order_code": order_out.order_code,
        "status": order_out.status,
        "old_address": old_address,
        "new_address": cleaned_address,
        "profile_address_updated": False,
        "order": order_out.model_dump(mode="json"),
    }


async def get_usual_order_suggestion(
    session: AsyncSession,
    user: User,
    now: datetime | None = None,
) -> dict | None:
    """Return user's most frequently ordered DELIVERED dish that passes ALL current guardrails.

    Strictly per-user (user_id == user.id), suggestion-only (never touches cart).
    Re-checks restaurant open, city match, current diet, current allergens, budget,
    and dish/restaurant existence. Skips failing dishes and tries the next candidate.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    stmt = (
        select(Order, OrderItem, Dish, Restaurant)
        .join(OrderItem, OrderItem.order_id == Order.id)
        .join(Dish, Dish.id == OrderItem.dish_id)
        .join(Restaurant, Restaurant.id == Dish.restaurant_id)
        .where(
            Order.user_id == user.id,
            Order.status != "CANCELLED",
        )
        .order_by(Order.placed_at.desc(), Order.id.desc())
    )
    rows = (await session.execute(stmt)).all()
    if not rows:
        return None

    stats: dict[tuple[str, str], dict] = {}
    for order, oi, dish, rest in rows:
        # Strict per-user safety belt + live simulated DELIVERED check.
        if order.user_id != user.id:
            continue
        if compute_status(order, now) != "DELIVERED":
            continue
        key = (dish.id, rest.id)
        entry = stats.get(key)
        if entry is None:
            stats[key] = {
                "dish": dish,
                "rest": rest,
                "order_ids": {order.id},
                "total_quantity": int(oi.quantity or 0),
                "latest_placed_at": _ensure_utc(order.placed_at),
            }
        else:
            entry["order_ids"].add(order.id)
            entry["total_quantity"] += int(oi.quantity or 0)
            placed_utc = _ensure_utc(order.placed_at)
            if placed_utc > entry["latest_placed_at"]:
                entry["latest_placed_at"] = placed_utc

    if not stats:
        return None

    ranked = sorted(
        stats.values(),
        key=lambda e: (
            -len(e["order_ids"]),
            -e["total_quantity"],
            -e["latest_placed_at"].timestamp(),
            e["dish"].id,
        ),
    )

    for entry in ranked:
        dish = entry["dish"]
        rest = entry["rest"]
        price = int(round(dish.price))
        try:
            check_restaurant_open(rest)
            check_city(user.city, rest.city)
            check_diet(user.diet, dish.veg_type, dish.jain_friendly)
            check_allergens(user.allergens or [], dish.allergens or [])
        except HTTPException:
            continue
        if user.budget is not None and price > user.budget:
            continue
        return {
            "dish_id": dish.id,
            "dish_name": dish.name,
            "price": price,
            "restaurant_id": rest.id,
            "restaurant_name": rest.name,
            "restaurant_city": rest.city,
            "times_ordered": len(entry["order_ids"]),
            "total_quantity": entry["total_quantity"],
        }

    return None
