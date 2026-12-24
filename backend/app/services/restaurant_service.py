import math
from collections.abc import Sequence

from sqlalchemy import exists, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.restaurant import Dish, Restaurant

MAX_LIMIT = 100
MAX_TRAVEL_MINUTES = 180
DEFAULT_TRAVEL_MINUTES = 15

CITY_CENTERS: dict[str, tuple[float, float]] = {
    "bengaluru": (12.9716, 77.5946),
    "chennai": (13.0827, 80.2707),
    "delhi": (28.6139, 77.2090),
    "hyderabad": (17.3850, 78.4867),
    "mumbai": (19.0760, 72.8777),
    "pune": (18.5204, 73.8567),
}


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return radius_km * c


async def search_restaurants(
    session: AsyncSession,
    *,
    city: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    open_only: bool = True,
    q: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[Restaurant]:
    safe_limit = min(max(limit, 1), MAX_LIMIT)
    safe_offset = max(offset, 0)

    stmt = select(Restaurant)

    if city and city.strip():
        stmt = stmt.where(func.lower(Restaurant.city) == city.strip().lower())

    if cuisine and cuisine.strip():
        stmt = stmt.where(Restaurant.cuisine.ilike(f"%{cuisine.strip()}%"))

    if veg_only:
        veg_exists = exists().where(
            Dish.restaurant_id == Restaurant.id,
            Dish.veg_type == "veg",
        )
        stmt = stmt.where(veg_exists)

    if max_price is not None:
        price_exists = exists().where(
            Dish.restaurant_id == Restaurant.id,
            Dish.price <= max_price,
        )
        stmt = stmt.where(price_exists)

    if min_rating is not None:
        stmt = stmt.where(Restaurant.rating >= min_rating)

    if open_only:
        stmt = stmt.where(Restaurant.is_open.is_(True))

    if q and q.strip():
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(
            or_(
                Restaurant.name.ilike(pattern),
                Restaurant.cuisine.ilike(pattern),
            )
        )

    stmt = (
        stmt.order_by(Restaurant.rating.desc(), Restaurant.id.asc())
        .offset(safe_offset)
        .limit(safe_limit)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


def compute_eta(
    restaurant: Restaurant,
    user_city: str | None,
    dishes: Sequence[Dish],
) -> int:
    prep = min((int(d.prep_minutes) for d in dishes), default=15)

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


async def get_menu(
    session: AsyncSession,
    restaurant_id: str,
    *,
    veg_only: bool = False,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_price: int | None = None,
    limit: int | None = None,
) -> list[Dish]:
    stmt = select(Dish).where(Dish.restaurant_id == restaurant_id)
    if veg_only:
        stmt = stmt.where(Dish.veg_type == "veg")
    if min_spice is not None:
        stmt = stmt.where(Dish.spice_level >= min_spice)
    if max_spice is not None:
        stmt = stmt.where(Dish.spice_level <= max_spice)
    if max_price is not None:
        stmt = stmt.where(Dish.price <= max_price)
    stmt = stmt.order_by(Dish.name.asc())
    if limit is not None:
        safe_limit = min(max(limit, 1), MAX_LIMIT)
        stmt = stmt.limit(safe_limit)
    result = await session.execute(stmt)
    return list(result.scalars().all())
