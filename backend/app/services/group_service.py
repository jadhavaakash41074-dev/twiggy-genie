import hashlib
import math
import secrets
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.group import GroupItem, GroupMember, GroupOrder
from app.models.order import Order, OrderItem
from app.models.restaurant import Dish, Restaurant
from app.models.user import User
from app.schemas.group import (
    GroupCreateResponse,
    GroupItemAddResponse,
    GroupItemOut,
    GroupJoinResponse,
    GroupMemberOut,
    GroupMemberShareOut,
    GroupOrderSummaryOut,
    GroupPlaceConfirmResponse,
    GroupPlacePreviewResponse,
    GroupPlaceRequest,
    GroupViewOut,
)
from app.schemas.order import OrderItemOut
from app.services.guardrail_service import (
    check_allergens,
    check_city,
    check_diet,
    check_restaurant_open,
    normalize_allergen,
)
from app.services.order_service import (
    CONFIRMATION_TTL_MINUTES,
    HIGH_VALUE_THRESHOLD,
    _allocate_unique_order_code,
    _ensure_utc,
    compute_minutes_remaining,
    compute_order_eta,
    compute_status,
    get_status_label,
)

GROUP_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
GROUP_MAX_MEMBERS = 10
GROUP_DELIVERY_FEE = 40


def generate_group_code() -> str:
    suffix = "".join(secrets.choice(GROUP_CODE_ALPHABET) for _ in range(4))
    return f"GRP-{suffix}"


def hash_guest_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


async def _allocate_unique_group_code(session: AsyncSession) -> str:
    for _ in range(12):
        candidate = generate_group_code()
        existing = await session.scalar(
            select(GroupOrder.id).where(GroupOrder.code == candidate)
        )
        if existing is None:
            return candidate
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Could not generate a unique group code.",
    )


async def _get_group_by_code(
    session: AsyncSession,
    code: str,
    *,
    for_update: bool = False,
) -> GroupOrder:
    cleaned = code.strip().upper()
    stmt = select(GroupOrder).where(func.upper(GroupOrder.code) == cleaned)
    if for_update:
        stmt = stmt.with_for_update()
    group = (await session.execute(stmt)).scalar_one_or_none()
    if group is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Group order '{code}' not found.",
        )
    return group


async def _resolve_actor_member(
    session: AsyncSession,
    group: GroupOrder,
    *,
    host_user: User | None = None,
    guest_token: str | None = None,
) -> GroupMember:
    if host_user is not None and group.host_user_id == host_user.id:
        host_member = (
            await session.execute(
                select(GroupMember).where(
                    GroupMember.group_id == group.id,
                    GroupMember.is_host.is_(True),
                )
            )
        ).scalar_one_or_none()
        if host_member is not None:
            return host_member

    if guest_token and guest_token.strip():
        token_hash = hash_guest_token(guest_token.strip())
        member = (
            await session.execute(
                select(GroupMember).where(
                    GroupMember.group_id == group.id,
                    GroupMember.guest_token == token_hash,
                )
            )
        ).scalar_one_or_none()
        if member is not None:
            return member

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Valid host authentication or X-Guest-Token header is required.",
    )


async def _build_order_summary(
    session: AsyncSession,
    order: Order,
    restaurant: Restaurant | None,
) -> GroupOrderSummaryOut:
    now = datetime.now(timezone.utc)
    new_status = compute_status(order, now)
    if new_status != order.status:
        order.status = new_status
        await session.commit()
        await session.refresh(order)

    order_items = (
        await session.execute(
            select(OrderItem)
            .where(OrderItem.order_id == order.id)
            .order_by(OrderItem.id.asc())
        )
    ).scalars().all()
    rest_name = restaurant.name if restaurant is not None else order.restaurant_id
    rest_city = restaurant.city if restaurant is not None else None
    return GroupOrderSummaryOut(
        id=order.id,
        order_code=order.order_code or f"TG-{order.id:06d}",
        status=order.status,
        status_label=get_status_label(order.status),
        payment_method=order.payment_method or "cod",
        total=order.total,
        eta_minutes=order.eta_minutes,
        minutes_remaining=compute_minutes_remaining(order, order.status, now),
        restaurant_name=rest_name,
        restaurant_city=rest_city,
        placed_at=order.placed_at,
        items=[OrderItemOut.model_validate(oi) for oi in order_items],
    )


async def create_group(
    session: AsyncSession,
    host_user: User,
    restaurant_id: str,
) -> GroupCreateResponse:
    restaurant = await session.get(Restaurant, restaurant_id)
    if restaurant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Restaurant '{restaurant_id}' not found.",
        )
    check_restaurant_open(restaurant)
    check_city(host_user.city, restaurant.city)

    code = await _allocate_unique_group_code(session)
    group = GroupOrder(
        code=code,
        host_user_id=host_user.id,
        restaurant_id=restaurant.id,
        status="OPEN",
    )
    session.add(group)
    await session.flush()

    host_member = GroupMember(
        group_id=group.id,
        display_name=(host_user.name or "Host").strip() or "Host",
        is_host=True,
        guest_token=None,
    )
    session.add(host_member)
    await session.commit()
    await session.refresh(host_member)

    return GroupCreateResponse(
        code=group.code,
        join_path=f"/?group={group.code}",
        restaurant_id=restaurant.id,
        restaurant_name=restaurant.name,
        host_member_id=host_member.id,
    )


async def get_group_view(session: AsyncSession, code: str) -> GroupViewOut:
    group = await _get_group_by_code(session, code)
    restaurant = await session.get(Restaurant, group.restaurant_id)
    rest_name = restaurant.name if restaurant is not None else group.restaurant_id
    rest_city = restaurant.city if restaurant is not None else None
    rest_open = bool(restaurant.is_open) if restaurant is not None else False

    host_user = await session.get(User, group.host_user_id)
    host_name = (host_user.name if host_user and host_user.name else None) or "Host"
    delivery_city = (host_user.city if host_user and host_user.city else None) or rest_city

    members = list(
        (
            await session.execute(
                select(GroupMember)
                .where(GroupMember.group_id == group.id)
                .order_by(GroupMember.joined_at.asc(), GroupMember.id.asc())
            )
        ).scalars().all()
    )
    if host_name == "Host":
        host_member = next((m for m in members if m.is_host), None)
        if host_member is not None and host_member.display_name:
            host_name = host_member.display_name

    rows = (
        await session.execute(
            select(GroupItem, Dish)
            .join(Dish, GroupItem.dish_id == Dish.id)
            .where(GroupItem.group_id == group.id)
            .order_by(GroupItem.id.asc())
        )
    ).all()

    items_by_member: dict[int, list[GroupItemOut]] = defaultdict(list)
    items_total = 0
    for gi, dish in rows:
        unit_price = int(round(dish.price))
        line_total = unit_price * gi.quantity
        items_total += line_total
        items_by_member[gi.member_id].append(
            GroupItemOut(
                id=gi.id,
                member_id=gi.member_id,
                dish_id=dish.id,
                dish_name=dish.name,
                unit_price=unit_price,
                quantity=gi.quantity,
                line_total=line_total,
                veg_type=dish.veg_type,
                is_veg=str(dish.veg_type).strip().lower() == "veg",
                allergens=list(dish.allergens or []),
            )
        )

    member_outs: list[GroupMemberOut] = []
    for m in members:
        m_items = items_by_member[m.id]
        subtotal = sum(i.line_total for i in m_items)
        member_outs.append(
            GroupMemberOut(
                id=m.id,
                display_name=m.display_name,
                is_host=m.is_host,
                items=m_items,
                subtotal=subtotal,
            )
        )

    delivery_fee = GROUP_DELIVERY_FEE if items_total > 0 else 0
    member_count = max(len(member_outs), 1)
    delivery_fee_per_person = math.ceil(delivery_fee / member_count) if delivery_fee > 0 else 0
    grand_total = items_total + delivery_fee

    order_summary = None
    if group.order_id is not None:
        linked_order = await session.get(Order, group.order_id)
        if linked_order is not None:
            order_summary = await _build_order_summary(session, linked_order, restaurant)

    return GroupViewOut(
        id=group.id,
        code=group.code,
        join_path=f"/?group={group.code}",
        status=group.status,
        host_name=host_name,
        delivery_city=delivery_city,
        restaurant_id=group.restaurant_id,
        restaurant_name=rest_name,
        restaurant_city=rest_city,
        restaurant_is_open=rest_open,
        members=member_outs,
        items_total=items_total,
        delivery_fee=delivery_fee,
        delivery_fee_per_person=delivery_fee_per_person,
        grand_total=grand_total,
        order=order_summary,
    )


async def join_group(
    session: AsyncSession,
    code: str,
    display_name: str,
) -> GroupJoinResponse:
    group = await _get_group_by_code(session, code)
    if group.status != "OPEN":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This group order is already closed and cannot be joined.",
        )

    member_count = await session.scalar(
        select(func.count(GroupMember.id)).where(GroupMember.group_id == group.id)
    )
    if int(member_count or 0) >= GROUP_MAX_MEMBERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"This group order has reached the maximum of {GROUP_MAX_MEMBERS} members.",
        )

    cleaned_name = display_name.strip()
    if not cleaned_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Display name cannot be empty.",
        )

    raw_token = secrets.token_urlsafe(24)
    member = GroupMember(
        group_id=group.id,
        display_name=cleaned_name,
        is_host=False,
        guest_token=hash_guest_token(raw_token),
    )
    session.add(member)
    await session.commit()
    await session.refresh(member)

    return GroupJoinResponse(
        group_code=group.code,
        member_id=member.id,
        display_name=member.display_name,
        guest_token=raw_token,
    )


async def add_group_item(
    session: AsyncSession,
    code: str,
    dish_id: str,
    quantity: int,
    *,
    host_user: User | None = None,
    guest_token: str | None = None,
) -> GroupItemAddResponse:
    group = await _get_group_by_code(session, code)
    if group.status != "OPEN":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This group order is no longer open for adding items.",
        )

    actor = await _resolve_actor_member(
        session,
        group,
        host_user=host_user,
        guest_token=guest_token,
    )

    dish = await session.get(Dish, dish_id)
    if dish is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dish '{dish_id}' not found.",
        )
    if dish.restaurant_id != group.restaurant_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dish must belong to the group order's restaurant.",
        )

    restaurant = await session.get(Restaurant, group.restaurant_id)
    if restaurant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Restaurant not found.",
        )
    check_restaurant_open(restaurant)

    # Host uses host profile diet & allergen guardrails; guests receive allergen info without blocking.
    if actor.is_host and host_user is not None:
        check_diet(host_user.diet, dish.veg_type, dish.jain_friendly)
        check_allergens(host_user.allergens or [], dish.allergens or [])

    existing = (
        await session.execute(
            select(GroupItem).where(
                GroupItem.group_id == group.id,
                GroupItem.member_id == actor.id,
                GroupItem.dish_id == dish.id,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.quantity += quantity
        gi = existing
    else:
        gi = GroupItem(
            group_id=group.id,
            member_id=actor.id,
            dish_id=dish.id,
            quantity=quantity,
        )
        session.add(gi)
    await session.commit()
    await session.refresh(gi)

    unit_price = int(round(dish.price))
    is_veg = str(dish.veg_type).strip().lower() == "veg"
    item_out = GroupItemOut(
        id=gi.id,
        member_id=gi.member_id,
        dish_id=dish.id,
        dish_name=dish.name,
        unit_price=unit_price,
        quantity=gi.quantity,
        line_total=unit_price * gi.quantity,
        veg_type=dish.veg_type,
        is_veg=is_veg,
        allergens=list(dish.allergens or []),
    )
    view = await get_group_view(session, group.code)
    return GroupItemAddResponse(
        item=item_out,
        is_veg=is_veg,
        veg_type=dish.veg_type,
        allergens=list(dish.allergens or []),
        group=view,
    )


async def delete_group_item(
    session: AsyncSession,
    code: str,
    item_id: int,
    *,
    host_user: User | None = None,
    guest_token: str | None = None,
) -> GroupViewOut:
    group = await _get_group_by_code(session, code)
    if group.status != "OPEN":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot remove items after the group order is closed.",
        )

    actor = await _resolve_actor_member(
        session,
        group,
        host_user=host_user,
        guest_token=guest_token,
    )

    item = await session.get(GroupItem, item_id)
    if item is None or item.group_id != group.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Group item not found.",
        )
    if item.member_id != actor.id and not actor.is_host:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only remove your own items.",
        )

    await session.delete(item)
    await session.commit()
    return await get_group_view(session, group.code)


async def place_group_order(
    session: AsyncSession,
    code: str,
    host_user: User,
    payload: GroupPlaceRequest,
) -> GroupPlacePreviewResponse | GroupPlaceConfirmResponse:
    group = await _get_group_by_code(session, code, for_update=True)
    if group.host_user_id != host_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the group host can place the order.",
        )
    if group.status != "OPEN":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This group order has already been placed or cancelled.",
        )

    restaurant = await session.get(Restaurant, group.restaurant_id)
    if restaurant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Restaurant not found.",
        )
    check_restaurant_open(restaurant)
    city_mismatch = bool(
        host_user.city
        and host_user.city.strip()
        and restaurant.city
        and host_user.city.strip().lower() != restaurant.city.strip().lower()
    )
    if city_mismatch:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "CITY_MISMATCH",
                "message": (
                    f"Restaurant is in {restaurant.city}, but your delivery city is {host_user.city}. "
                    "Please update your delivery city or start a group order in your city."
                ),
            },
        )

    members = list(
        (
            await session.execute(
                select(GroupMember)
                .where(GroupMember.group_id == group.id)
                .order_by(GroupMember.joined_at.asc(), GroupMember.id.asc())
            )
        ).scalars().all()
    )
    members_by_id = {m.id: m for m in members}

    rows = (
        await session.execute(
            select(GroupItem, Dish)
            .join(Dish, GroupItem.dish_id == Dish.id)
            .where(GroupItem.group_id == group.id)
        )
    ).all()
    if not rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Group order has no items yet.",
        )

    # Per-member guardrails:
    # - Host's own items: full host diet & allergen guardrails enforced.
    # - Guest items: only restaurant-open & dish-exists checks; host allergen triggers soft warning only.
    host_allergens_norm = {
        normalize_allergen(a) for a in (host_user.allergens or []) if a and a.strip()
    }
    allergen_warnings: list[str] = []
    member_subtotals: dict[int, int] = defaultdict(int)
    agg_qty: dict[str, int] = defaultdict(int)
    dishes_by_id: dict[str, Dish] = {}
    for gi, dish in rows:
        member = members_by_id.get(gi.member_id)
        unit_price = int(round(dish.price))
        member_subtotals[gi.member_id] += unit_price * gi.quantity
        agg_qty[dish.id] += gi.quantity
        dishes_by_id[dish.id] = dish

        if member is not None and member.is_host:
            check_diet(host_user.diet, dish.veg_type, dish.jain_friendly)
            check_allergens(host_user.allergens or [], dish.allergens or [])
        elif host_allergens_norm:
            dish_alg_norm = {
                normalize_allergen(a) for a in (dish.allergens or []) if a and a.strip()
            }
            matched = sorted(host_allergens_norm & dish_alg_norm)
            if matched:
                m_name = member.display_name if member is not None else "Guest"
                allergen_warnings.append(
                    f"Note: {dish.name} ({m_name}) contains {', '.join(matched)}, your allergen. "
                    "It will be packed separately."
                )

    items_total = sum(
        int(round(dishes_by_id[did].price)) * qty
        for did, qty in agg_qty.items()
    )
    delivery_fee = GROUP_DELIVERY_FEE
    member_count = max(len(members), 1)
    delivery_fee_per_person = math.ceil(delivery_fee / member_count)
    grand_total = items_total + delivery_fee
    per_person_totals = [
        GroupMemberShareOut(
            member_id=m.id,
            display_name=m.display_name,
            is_host=m.is_host,
            items_subtotal=member_subtotals[m.id],
            delivery_share=delivery_fee_per_person,
            total=member_subtotals[m.id] + delivery_fee_per_person,
        )
        for m in members
    ]

    eta_minutes = compute_order_eta(restaurant, host_user.city, list(dishes_by_id.values()))
    address_missing = not (host_user.address and host_user.address.strip())
    mobile_missing = not (host_user.mobile and host_user.mobile.strip())

    over_budget = host_user.budget is not None and grand_total > host_user.budget
    budget_warning = (
        f"Group total Rs {grand_total} exceeds your budget of Rs {host_user.budget} (guests pay their share)."
        if over_budget
        else None
    )
    high_value = grand_total > HIGH_VALUE_THRESHOLD
    now = datetime.now(timezone.utc)

    # Step 1: Preview & issue confirmation_id (soft warnings only; never blocks guest items)
    if not payload.confirmation_id:
        conf_id = uuid.uuid4().hex
        expires_at = now + timedelta(minutes=CONFIRMATION_TTL_MINUTES)
        group.confirmation_id = conf_id
        group.confirmation_expires_at = expires_at
        await session.commit()
        return GroupPlacePreviewResponse(
            confirmation_id=conf_id,
            code=group.code,
            restaurant_name=restaurant.name,
            items_total=items_total,
            delivery_fee=delivery_fee,
            delivery_fee_per_person=delivery_fee_per_person,
            grand_total=grand_total,
            eta_minutes=eta_minutes,
            payment_method=payload.payment_method or "cod",
            over_budget=over_budget,
            budget_warning=budget_warning,
            allergen_warnings=allergen_warnings,
            per_person_totals=per_person_totals,
            requires_high_value_confirmation=high_value,
            address_missing=address_missing,
            mobile_missing=mobile_missing,
            city_mismatch=False,
            expires_at=expires_at,
        )

    # Step 2: Confirm & place single order
    if not group.confirmation_id or payload.confirmation_id != group.confirmation_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid confirmation_id. Please preview the group order first.",
        )
    if (
        group.confirmation_expires_at is None
        or _ensure_utc(group.confirmation_expires_at) < now
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Group order confirmation expired. Please preview again.",
        )
    if address_missing or mobile_missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "ADDRESS_REQUIRED",
                "message": "Add delivery address and mobile number to place the order.",
            },
        )
    if high_value and not payload.confirm_high_value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Group order total Rs {grand_total} is above Rs {HIGH_VALUE_THRESHOLD}. Explicit confirmation is required.",
        )

    order_code = await _allocate_unique_order_code(session)
    order = Order(
        order_code=order_code,
        user_id=host_user.id,
        restaurant_id=restaurant.id,
        status="PLACED",
        payment_method=payload.payment_method or "cod",
        total=grand_total,
        eta_minutes=eta_minutes,
        delivery_address=host_user.address,
        delivery_mobile=host_user.mobile,
        placed_at=now,
    )
    session.add(order)
    await session.flush()

    for did, qty in sorted(agg_qty.items()):
        dish = dishes_by_id[did]
        unit_price = int(round(dish.price))
        session.add(
            OrderItem(
                order_id=order.id,
                dish_id=dish.id,
                dish_name=dish.name,
                unit_price=unit_price,
                quantity=qty,
                line_total=unit_price * qty,
            )
        )

    group.status = "PLACED"
    group.order_id = order.id
    group.confirmation_id = None
    group.confirmation_expires_at = None
    await session.commit()
    await session.refresh(order)

    summary = await _build_order_summary(session, order, restaurant)
    return GroupPlaceConfirmResponse(
        code=group.code,
        status=group.status,
        order=summary,
    )
