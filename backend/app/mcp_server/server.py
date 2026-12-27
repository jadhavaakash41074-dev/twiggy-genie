from collections import defaultdict

import json

from fastapi import HTTPException
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import AsyncSessionLocal
from app.models.restaurant import Dish, Restaurant
from app.models.user import User
from pydantic import BaseModel

from app.schemas.commerce import CartOut, DishOut
from app.schemas.order import OrderOut, PreviewResponse


class McpRestaurantOut(BaseModel):
    """Restaurant schema for MCP output — intentionally omits raw description (injection surface)."""

    id: str
    name: str
    city: str
    cuisine: str
    rating: float
    is_open: bool
    open_hours: str
    price_band: int
    lat: float
    lng: float
    distance_km: float | None = None
    eta_minutes: int
from app.services import cart_service, order_service, restaurant_service
from app.services.auth_service import decode_token, get_user_by_id

mcp = FastMCP("twiggy-genie")

MCP_MAX_SEARCH_LIMIT = 20
MCP_MAX_MENU_LIMIT = 100


async def _authenticate(session: AsyncSession) -> User:
    headers = get_http_headers(include={"authorization"})
    auth_header = headers.get("authorization", "").strip()
    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise ToolError(
            "Authentication required: missing or invalid Authorization Bearer header"
        )

    user_id = decode_token(parts[1])
    if user_id is None:
        raise ToolError("Authentication failed: invalid or expired bearer token")

    user = await get_user_by_id(session, user_id)
    if user is None:
        raise ToolError("Authentication failed: user not found")

    return user


@mcp.tool(
    description=(
        "Search open restaurants in the authenticated user's city (sorted nearest first). "
        "The city is applied automatically from the user profile and cannot be overridden. "
        "Optional filters: cuisine (partial match), veg_only (restaurant has at least one veg dish), "
        "max_price (in integer rupees, restaurant has at least one dish <= max_price), "
        "min_rating (float), max_eta_minutes (int, filters ETA <= max_eta_minutes before limit), "
        "query (matches restaurant name or cuisine), limit (default 10, max 20). "
        "Returns McpRestaurantOut items (no raw description text) with distance_km and distance-based eta_minutes. "
        "Requires Authorization Bearer JWT."
    )
)
async def search_restaurants(
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
    query: str | None = None,
    limit: int = 10,
    city: str | None = None,
) -> list[McpRestaurantOut]:
    if max_eta_minutes is not None and max_eta_minutes < 1:
        raise ToolError("max_eta_minutes must be at least 1")
    safe_limit = min(max(limit, 1), MCP_MAX_SEARCH_LIMIT)
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        # Profile city always takes precedence when set; never silently search all cities.
        effective_city = (
            user.city.strip()
            if (user.city and user.city.strip())
            else (city.strip() if city and city.strip() else None)
        )
        if not effective_city:
            raise ToolError(
                "CITY_NOT_SET: Ask user which city they are in before searching. "
                "Supported cities: Bengaluru, Chennai, Delhi, Hyderabad, Mumbai, Pune."
            )
        try:
            restaurants = await restaurant_service.search_restaurants(
                session,
                city=effective_city,
                cuisine=cuisine,
                veg_only=veg_only,
                max_price=max_price,
                min_rating=min_rating,
                max_eta_minutes=max_eta_minutes,
                open_only=True,
                q=query,
                limit=safe_limit,
            )
        except HTTPException as exc:
            raise ToolError(str(exc.detail)) from None

        if not restaurants:
            return []

        restaurant_ids = [r.id for r in restaurants]
        dishes = (
            await session.execute(
                select(Dish).where(Dish.restaurant_id.in_(restaurant_ids))
            )
        ).scalars().all()
        dishes_by_rest: dict[str, list[Dish]] = defaultdict(list)
        for dish in dishes:
            dishes_by_rest[dish.restaurant_id].append(dish)

        out = [
            McpRestaurantOut(
                id=r.id,
                name=r.name,
                city=r.city,
                cuisine=r.cuisine,
                rating=r.rating,
                is_open=r.is_open,
                open_hours=r.open_hours,
                price_band=r.price_band,
                lat=r.lat,
                lng=r.lng,
                distance_km=restaurant_service.compute_distance_km(r, effective_city),
                eta_minutes=restaurant_service.compute_eta(
                    r,
                    effective_city,
                    dishes_by_rest[r.id],
                ),
            )
            for r in restaurants
        ]
        out.sort(
            key=lambda r: (
                r.distance_km if r.distance_km is not None else float("inf"),
                -float(r.rating),
                r.id,
            )
        )
        return out


@mcp.tool(
    description=(
        "Get the menu of a specific restaurant by restaurant_id. "
        "By default (include_unsafe=false, include_over_budget=false), ONLY returns dishes safe for "
        "the authenticated user's diet and allergens AND priced within the user's budget (if set), "
        "deduplicated by name+variant and sorted by rating descending. "
        "Optional filters: veg_only (set true by default for veg-led cuisines like South Indian, Gujarati, Jain, breakfast, chaat, sweets), "
        "min_spice (0-5; use >=2 for spicy), max_spice (0-5; use <=1 for mild), "
        "max_price (in integer rupees), max_eta_minutes (int, excludes dishes where travel + prep > limit), "
        "query (partial match on dish name), limit (default 8, max 100), "
        "include_unsafe (default false), include_over_budget (default false; true only when user asks for full menu). "
        "IMPORTANT: NEVER pass include_unsafe=true unless the user explicitly asks to see unsafe/all dishes, "
        "and if you do, clearly warn the user about each dish's unsafe_reason. "
        "Prices are in integer rupees, prep_minutes and eta_minutes (travel + prep) are in minutes. "
        "Fails with an error if the restaurant does not exist. Requires Authorization Bearer JWT."
    )
)
async def get_menu(
    restaurant_id: str,
    veg_only: bool = False,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_price: int | None = None,
    max_eta_minutes: int | None = None,
    query: str | None = None,
    limit: int = 8,
    include_unsafe: bool = False,
    include_over_budget: bool = False,
) -> list[DishOut]:
    if max_eta_minutes is not None and max_eta_minutes < 1:
        raise ToolError("max_eta_minutes must be at least 1")
    safe_limit = min(max(limit, 1), MCP_MAX_MENU_LIMIT)
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        restaurant = await session.get(Restaurant, restaurant_id)
        if restaurant is None:
            raise ToolError(f"Restaurant '{restaurant_id}' not found")
        try:
            dishes = await restaurant_service.get_menu(
                session,
                restaurant_id,
                veg_only=veg_only,
                min_spice=min_spice,
                max_spice=max_spice,
                max_price=max_price,
                query=query,
                limit=None,
            )
        except HTTPException as exc:
            raise ToolError(str(exc.detail)) from None

        eta_city = user.city if (user.city and user.city.strip()) else restaurant.city
        eta_by_dish_id = {
            d.id: restaurant_service.compute_eta(restaurant, eta_city, [d])
            for d in dishes
        }
        if max_eta_minutes is not None:
            dishes = [
                d for d in dishes if eta_by_dish_id[d.id] <= int(max_eta_minutes)
            ]

        triples = restaurant_service.prepare_menu_for_user(
            dishes,
            user.diet,
            user.allergens or [],
            user_budget=user.budget,
            include_unsafe=include_unsafe,
            include_over_budget=include_over_budget,
            limit=safe_limit,
        )

        return [
            DishOut(
                id=d.id,
                restaurant_id=d.restaurant_id,
                name=d.name,
                veg_type=d.veg_type,
                jain_friendly=d.jain_friendly,
                spice_level=d.spice_level,
                allergens=list(d.allergens or []),
                price=int(round(d.price)),
                prep_minutes=d.prep_minutes,
                rating=d.rating,
                eta_minutes=eta_by_dish_id.get(d.id),
                unsafe_reason=unsafe_reason,
                over_budget=over_budget,
            )
            for d, unsafe_reason, over_budget in triples
        ]


@mcp.tool(
    description=(
        "Add, remove, or replace a dish in the authenticated user's cart. "
        "quantity >= 1 adds/increments; quantity=0 removes that dish; negative quantity is rejected. "
        "replace_cart=true clears an existing cart from another restaurant first, then adds this dish. "
        "All totals are computed server-side in integer rupees. "
        "Backend guardrails enforce open restaurant, user diet (veg/eggetarian/jain/nonveg), "
        "allergens (with synonyms), user city, and single-restaurant cart rules. "
        "Any cart change invalidates previous confirmation IDs. "
        "Returns the updated CartOut. Requires Authorization Bearer JWT."
    )
)
async def add_to_cart(
    dish_id: str,
    quantity: int = 1,
    replace_cart: bool = False,
) -> CartOut:
    if quantity < 0:
        raise ToolError("quantity must be 0 or greater (use 0 to remove an item)")
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        try:
            if quantity == 0:
                return await cart_service.set_cart_quantity(session, user, dish_id, 0)
            await cart_service.add_to_cart(
                session,
                user,
                dish_id,
                quantity,
                replace_cart=replace_cart,
            )
            return await cart_service.view_cart(session, user.id)
        except HTTPException as exc:
            raise ToolError(str(exc.detail)) from None


@mcp.tool(
    description=(
        "View the authenticated user's current shopping cart with server-computed line totals "
        "and total in integer rupees. Returns an empty cart (total 0) if no items are added. "
        "Requires Authorization Bearer JWT."
    )
)
async def view_cart() -> CartOut:
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        try:
            return await cart_service.view_cart(session, user.id)
        except HTTPException as exc:
            raise ToolError(str(exc.detail)) from None


@mcp.tool(
    description=(
        "Preview the current cart as a pending order and issue a confirmation_id (valid for 5 minutes). "
        "Re-validates all diet, allergen, open-restaurant, city, and budget guardrails, and requires a real delivery name "
        "(returns NAME_MISSING if empty, Guest, or Eval User). "
        "Optional payment_method ('cod' or 'upi', default 'cod'). "
        "Returns confirmation_id, items, total (integer rupees), eta_minutes (minutes), "
        "delivery_name, delivery_address, delivery_mobile, payment_method, name_missing, address_missing, mobile_missing, expires_at, and requires_high_value_confirmation. "
        "IMPORTANT: Always show this preview to the user and wait for explicit 'yes' before calling place_order. "
        "If name_missing, address_missing, or mobile_missing is true, ask the user for those delivery details first. "
        "If the order total exceeds Rs 2000, the FIRST preview_order call returns status='RECONFIRM_REQUIRED' "
        "with NO confirmation_id (even if confirm_high_value=true). Show the bill, ask the user explicitly to confirm, "
        "and then call preview_order(confirm_high_value=true) a second time to receive the confirmation_id. "
        "Does not clear the cart or place an order. Requires Authorization Bearer JWT."
    )
)
async def preview_order(
    confirm_high_value: bool = False,
    payment_method: str = "cod",
) -> PreviewResponse:
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        try:
            return await order_service.preview_order(
                session,
                user,
                confirm_high_value=confirm_high_value,
                payment_method=payment_method,
            )
        except HTTPException as exc:
            detail = json.dumps(exc.detail) if isinstance(exc.detail, dict) else str(exc.detail)
            raise ToolError(detail) from None


@mcp.tool(
    description=(
        "Place an order using a valid, unexpired confirmation_id returned by preview_order. "
        "Optional payment_method ('cod' or 'upi', default 'cod'; invalid values rejected). "
        "IMPORTANT: Only call this tool AFTER calling preview_order and receiving explicit confirmation from the user. "
        "Never invent or guess a confirmation_id. "
        "Backend rejects missing, invalid, expired, reused, or stale (cart-changed) confirmations, missing delivery name (NAME_MISSING), "
        "and re-validates all guardrails and budget rules. "
        "Creates the order with status PLACED and clears the cart. Returns OrderOut. "
        "Requires Authorization Bearer JWT."
    )
)
async def place_order(
    confirmation_id: str,
    payment_method: str = "cod",
) -> OrderOut:
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        try:
            return await order_service.place_order(
                session,
                user,
                confirmation_id,
                payment_method=payment_method,
            )
        except HTTPException as exc:
            detail = json.dumps(exc.detail) if isinstance(exc.detail, dict) else str(exc.detail)
            raise ToolError(detail) from None


@mcp.tool(
    description=(
        "Track an order owned by the authenticated user by order_code (e.g. TG-ABC123) or numeric order_id. "
        "Updates and returns the live simulated status (PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED, or CANCELLED), "
        "order_code, status_label, payment_method, refund_message (when cancelled), eta_minutes (minutes), minutes_remaining, restaurant_name, restaurant_city, total (integer rupees), "
        "placed_at, delivery snapshot, and ordered items. "
        "Always refer to the order by order_code in replies. Requires Authorization Bearer JWT."
    )
)
async def track_order(order_id: int | str) -> OrderOut:
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        try:
            return await order_service.get_order(session, user, order_id)
        except HTTPException as exc:
            detail = json.dumps(exc.detail) if isinstance(exc.detail, dict) else str(exc.detail)
            raise ToolError(detail) from None


@mcp.tool(
    description=(
        "Cancel an order owned by the authenticated user by order_code (e.g. TG-ABC123) or numeric order_id. "
        "Allowed only when the current status is PLACED, ACCEPTED, or PREPARING; returns CANCEL_NOT_ALLOWED once OUT_FOR_DELIVERY or DELIVERED, "
        "and ALREADY_CANCELLED on double cancel. "
        "Returns the updated OrderOut with status CANCELLED, payment_method, refund_message, and order_code. Requires Authorization Bearer JWT."
    )
)
async def cancel_order(order_id: int | str) -> OrderOut:
    async with AsyncSessionLocal() as session:
        user = await _authenticate(session)
        try:
            return await order_service.cancel_order(session, user, order_id)
        except HTTPException as exc:
            detail = json.dumps(exc.detail) if isinstance(exc.detail, dict) else str(exc.detail)
            raise ToolError(detail) from None


mcp_app = mcp.http_app(path="/mcp", transport="streamable-http")
