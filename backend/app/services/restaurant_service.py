import difflib
import math
from collections.abc import Sequence

from sqlalchemy import exists, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.restaurant import Dish, Restaurant
from app.services.guardrail_service import get_dish_unsafe_reason, normalize_diet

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


def sort_restaurants_by_distance(
    restaurants: Sequence[Restaurant],
    user_city: str | None,
) -> list[Restaurant]:
    """Sort restaurants nearest-first when user_city is known; tie-break by rating desc."""
    return sorted(
        restaurants,
        key=lambda r: (
            (d if (d := compute_distance_km(r, user_city)) is not None else float("inf")),
            -float(r.rating),
            r.id,
        ),
    )


async def search_restaurants(
    session: AsyncSession,
    *,
    city: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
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

    stmt = stmt.order_by(Restaurant.rating.desc(), Restaurant.id.asc())
    # When user city is known or max_eta_minutes is set, filter/sort BEFORE slicing limit.
    has_city_center = bool(
        city and city.strip() and CITY_CENTERS.get(city.strip().lower()) is not None
    )
    if not has_city_center and max_eta_minutes is None:
        stmt = stmt.offset(safe_offset).limit(safe_limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    result = await session.execute(stmt)
    candidates = list(result.scalars().all())
    if not candidates:
        return []

    if max_eta_minutes is not None:
        cand_ids = [r.id for r in candidates]
        prep_stmt = (
            select(Dish.restaurant_id, func.min(Dish.prep_minutes))
            .where(Dish.restaurant_id.in_(cand_ids))
            .group_by(Dish.restaurant_id)
        )
        prep_rows = (await session.execute(prep_stmt)).all()
        min_prep_by_rest = {
            rid: int(mp) for rid, mp in prep_rows if mp is not None
        }
        candidates = [
            r
            for r in candidates
            if compute_eta(
                r,
                city,
                [],
                min_prep_minutes=min_prep_by_rest.get(r.id),
            )
            <= int(max_eta_minutes)
        ]
        if not candidates:
            return []

    ordered = (
        sort_restaurants_by_distance(candidates, city)
        if has_city_center
        else candidates
    )
    return ordered[safe_offset : safe_offset + safe_limit]


def fuzzy_suggest(
    query: str,
    candidates: Sequence[str],
    *,
    cutoff: float = 0.6,
    max_results: int = 3,
) -> list[str]:
    """Return close case-insensitive matches for a potentially misspelled dish/city name."""
    cleaned = (query or "").strip()
    if not cleaned or not candidates:
        return []
    by_lower: dict[str, str] = {}
    for c in candidates:
        if c and c.strip():
            by_lower.setdefault(c.strip().lower(), c.strip())
    matches = difflib.get_close_matches(
        cleaned.lower(),
        list(by_lower.keys()),
        n=max_results,
        cutoff=cutoff,
    )
    return [by_lower[m] for m in matches]


def compute_distance_km(
    restaurant: Restaurant,
    user_city: str | None,
) -> float | None:
    center = (
        CITY_CENTERS.get(user_city.strip().lower())
        if user_city and user_city.strip()
        else None
    )
    if center is None:
        return None
    return round(haversine_km(center[0], center[1], restaurant.lat, restaurant.lng), 1)


def compute_eta(
    restaurant: Restaurant,
    user_city: str | None,
    dishes: Sequence[Dish],
    *,
    min_prep_minutes: int | None = None,
) -> int:
    if min_prep_minutes is not None:
        prep = int(min_prep_minutes)
    else:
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
    query: str | None = None,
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
    if query and query.strip():
        stmt = stmt.where(Dish.name.ilike(f"%{query.strip()}%"))
    stmt = stmt.order_by(Dish.name.asc())
    if limit is not None:
        safe_limit = min(max(limit, 1), MAX_LIMIT)
        stmt = stmt.limit(safe_limit)
    result = await session.execute(stmt)
    return list(result.scalars().all())


def filter_menu_for_user(
    dishes: Sequence[Dish],
    user_diet: str | None,
    user_allergens: Sequence[str] | None,
    *,
    include_unsafe: bool = False,
    limit: int | None = None,
) -> list[tuple[Dish, str | None]]:
    """Filter menu dishes against user diet & allergens.

    When include_unsafe is False, drops unsafe dishes BEFORE applying limit.
    When include_unsafe is True, keeps all dishes and attaches unsafe_reason.
    """
    results: list[tuple[Dish, str | None]] = []
    for dish in dishes:
        reason = get_dish_unsafe_reason(
            user_diet,
            user_allergens,
            dish.veg_type,
            dish.jain_friendly,
            dish.allergens or [],
        )
        if reason is not None and not include_unsafe:
            continue
        results.append((dish, reason))
        if limit is not None and len(results) >= limit:
            break
    return results


def _dish_dedupe_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def prepare_menu_for_user(
    dishes: Sequence[Dish],
    user_diet: str | None,
    user_allergens: Sequence[str] | None,
    *,
    user_budget: int | None = None,
    include_unsafe: bool = False,
    include_over_budget: bool = False,
    limit: int | None = None,
) -> list[tuple[Dish, str | None, bool]]:
    """Filter menu by profile, dedupe by name+variant, apply budget filter, sort rating desc."""
    best_by_key: dict[str, tuple[Dish, str | None, bool]] = {}
    for dish in dishes:
        reason = get_dish_unsafe_reason(
            user_diet,
            user_allergens,
            dish.veg_type,
            dish.jain_friendly,
            dish.allergens or [],
        )
        if reason is not None and not include_unsafe:
            continue

        unit_price = int(round(dish.price))
        over_budget = user_budget is not None and unit_price > user_budget
        if over_budget and not include_over_budget:
            continue

        key = _dish_dedupe_key(dish.name)
        existing = best_by_key.get(key)
        if existing is None or (dish.rating, -unit_price) > (existing[0].rating, -int(round(existing[0].price))):
            best_by_key[key] = (dish, reason, over_budget)

    ordered = sorted(
        best_by_key.values(),
        key=lambda tup: (
            1 if tup[2] else 0,
            -float(tup[0].rating),
            int(round(tup[0].price)),
            tup[0].name.lower(),
        ),
    )
    if limit is not None:
        ordered = ordered[:limit]
    return ordered


async def search_dishes(
    session: AsyncSession,
    *,
    city: str | None = None,
    query: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_eta_minutes: int | None = None,
    user_diet: str | None = None,
    user_allergens: Sequence[str] | None = None,
    user_budget: int | None = None,
    include_over_budget: bool = False,
    limit: int = 8,
) -> list[dict]:
    """Search dishes across open restaurants in user's city, profile-filtered."""
    safe_limit = min(max(limit, 1), 20)
    stmt = (
        select(Dish, Restaurant)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(Restaurant.is_open.is_(True))
    )
    if city and city.strip():
        stmt = stmt.where(func.lower(Restaurant.city) == city.strip().lower())
    if query and query.strip():
        stmt = stmt.where(Dish.name.ilike(f"%{query.strip()}%"))
    if veg_only:
        stmt = stmt.where(Dish.veg_type == "veg")
    if max_price is not None:
        stmt = stmt.where(Dish.price <= max_price)
    if min_spice is not None:
        stmt = stmt.where(Dish.spice_level >= min_spice)
    if max_spice is not None:
        stmt = stmt.where(Dish.spice_level <= max_spice)

    # Push diet & budget filters into SQL WHERE before capping so safe dishes
    # are not displaced by diet/price-incompatible rows. Allergen checks stay in Python.
    norm_diet = normalize_diet(user_diet)
    if norm_diet == "veg":
        stmt = stmt.where(Dish.veg_type == "veg")
    elif norm_diet == "jain":
        stmt = stmt.where(Dish.veg_type == "veg", Dish.jain_friendly.is_(True))
    elif norm_diet == "egg":
        stmt = stmt.where(Dish.veg_type.in_(("veg", "egg")))

    if user_budget is not None and not include_over_budget:
        stmt = stmt.where(Dish.price <= user_budget)

    # Bound city-wide scan before Python allergen filtering.
    sql_cap = max(safe_limit * 10, 100)
    stmt = (
        stmt.order_by(Dish.rating.desc(), Dish.price.asc(), Dish.id.asc())
        .limit(sql_cap)
    )

    rows = (await session.execute(stmt)).all()
    if not rows:
        return []

    best_by_key: dict[tuple[str, str], tuple[Dish, Restaurant, bool]] = {}
    for dish, rest in rows:
        reason = get_dish_unsafe_reason(
            user_diet,
            user_allergens,
            dish.veg_type,
            dish.jain_friendly,
            dish.allergens or [],
        )
        if reason is not None:
            continue
        unit_price = int(round(dish.price))
        over_budget = user_budget is not None and unit_price > user_budget
        if over_budget and not include_over_budget:
            continue
        if max_eta_minutes is not None:
            dish_eta = compute_eta(rest, city, [dish])
            if dish_eta > int(max_eta_minutes):
                continue
        key = (rest.id, _dish_dedupe_key(dish.name))
        existing = best_by_key.get(key)
        if existing is None or (dish.rating, -unit_price) > (
            existing[0].rating,
            -int(round(existing[0].price)),
        ):
            best_by_key[key] = (dish, rest, over_budget)

    ordered = sorted(
        best_by_key.values(),
        key=lambda tup: (
            1 if tup[2] else 0,
            -float(tup[0].rating),
            int(round(tup[0].price)),
            tup[0].name.lower(),
        ),
    )[:safe_limit]

    results: list[dict] = []
    for dish, rest, over_budget in ordered:
        dist_km = compute_distance_km(rest, city)
        eta_min = compute_eta(rest, city, [dish])
        results.append(
            {
                "id": dish.id,
                "name": dish.name,
                "price": int(round(dish.price)),
                "rating": dish.rating,
                "is_veg": str(dish.veg_type).strip().lower() == "veg",
                "veg_type": dish.veg_type,
                "spice_level": dish.spice_level,
                "allergens": list(dish.allergens or []),
                "description": "",
                "over_budget": over_budget,
                "restaurant_id": rest.id,
                "restaurant_name": rest.name,
                "restaurant_city": rest.city,
                "restaurant_rating": rest.rating,
                "distance_km": dist_km,
                "eta_minutes": eta_min,
            }
        )
    return results
