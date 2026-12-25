from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.restaurant import Dish, Restaurant
from app.models.user import User
from app.schemas.commerce import DishOut, RestaurantOut
from app.services.auth_service import decode_token, get_user_by_id
from app.services.restaurant_service import (
    compute_distance_km,
    compute_eta,
    get_menu,
    prepare_menu_for_user,
    search_restaurants,
)

router = APIRouter(prefix="/api", tags=["restaurants"])
optional_security = HTTPBearer(auto_error=False)


async def get_optional_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(optional_security),
    db: AsyncSession = Depends(get_db),
) -> User | None:
    if credentials is None or credentials.scheme.lower() != "bearer":
        return None
    user_id = decode_token(credentials.credentials)
    if user_id is None:
        return None
    return await get_user_by_id(db, user_id)


async def get_optional_user_city(
    user: User | None = Depends(get_optional_user),
) -> str | None:
    return user.city if user is not None else None


@router.get("/restaurants", response_model=list[RestaurantOut])
async def list_restaurants(
    city: str | None = None,
    cuisine: str | None = None,
    veg_only: bool = False,
    max_price: int | None = None,
    min_rating: float | None = None,
    open_only: bool = True,
    q: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_city: str | None = Depends(get_optional_user_city),
    db: AsyncSession = Depends(get_db),
) -> list[RestaurantOut]:
    effective_city = city if (city and city.strip()) else user_city
    restaurants = await search_restaurants(
        db,
        city=effective_city,
        cuisine=cuisine,
        veg_only=veg_only,
        max_price=max_price,
        min_rating=min_rating,
        open_only=open_only,
        q=q,
        limit=limit,
        offset=offset,
    )
    if not restaurants:
        return []

    restaurant_ids = [r.id for r in restaurants]
    dish_stmt = select(Dish).where(Dish.restaurant_id.in_(restaurant_ids))
    dishes = (await db.execute(dish_stmt)).scalars().all()
    dishes_by_restaurant: dict[str, list[Dish]] = defaultdict(list)
    for dish in dishes:
        dishes_by_restaurant[dish.restaurant_id].append(dish)

    results: list[RestaurantOut] = []
    for restaurant in restaurants:
        eta = compute_eta(
            restaurant,
            user_city,
            dishes_by_restaurant[restaurant.id],
        )
        results.append(
            RestaurantOut(
                id=restaurant.id,
                name=restaurant.name,
                city=restaurant.city,
                cuisine=restaurant.cuisine,
                description=restaurant.description,
                rating=restaurant.rating,
                is_open=restaurant.is_open,
                open_hours=restaurant.open_hours,
                price_band=restaurant.price_band,
                lat=restaurant.lat,
                lng=restaurant.lng,
                distance_km=compute_distance_km(restaurant, user_city),
                eta_minutes=eta,
            )
        )
    return results


@router.get("/restaurants/{restaurant_id}/menu", response_model=list[DishOut])
async def restaurant_menu(
    restaurant_id: str,
    veg_only: bool = False,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_price: int | None = None,
    query: str | None = None,
    include_unsafe: bool = False,
    include_over_budget: bool = False,
    limit: int | None = Query(default=None, ge=1, le=100),
    current_user: User | None = Depends(get_optional_user),
    db: AsyncSession = Depends(get_db),
) -> list[DishOut]:
    restaurant = await db.get(Restaurant, restaurant_id)
    if restaurant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Restaurant '{restaurant_id}' not found",
        )
    dishes = await get_menu(
        db,
        restaurant_id,
        veg_only=veg_only,
        min_spice=min_spice,
        max_spice=max_spice,
        max_price=max_price,
        query=query,
        limit=None,
    )
    if current_user is not None:
        triples = prepare_menu_for_user(
            dishes,
            current_user.diet,
            current_user.allergens or [],
            user_budget=current_user.budget,
            include_unsafe=include_unsafe,
            include_over_budget=include_over_budget,
            limit=limit,
        )
    else:
        triples = prepare_menu_for_user(
            dishes,
            None,
            [],
            user_budget=None,
            include_unsafe=True,
            include_over_budget=True,
            limit=limit,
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
            unsafe_reason=unsafe_reason,
            over_budget=over_budget,
        )
        for d, unsafe_reason, over_budget in triples
    ]
