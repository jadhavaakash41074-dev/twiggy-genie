import logging
from collections.abc import Sequence

from fastapi import HTTPException, status

logger = logging.getLogger(__name__)


DIET_ALIASES = {
    "eggetarian": "egg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
}


def normalize_diet(user_diet: str | None) -> str | None:
    """Lowercase, strip whitespace, and normalize known diet aliases."""
    if not user_diet or not user_diet.strip():
        return None
    diet = user_diet.strip().lower()
    return DIET_ALIASES.get(diet, diet)


def normalize_allergen(value: str) -> str:
    """Lowercase, strip whitespace, and remove one trailing 's'."""
    normalized = value.strip().lower()
    if normalized.endswith("s"):
        normalized = normalized[:-1]
    return normalized


def check_diet(
    user_diet: str | None,
    dish_veg_type: str,
    dish_jain_friendly: bool,
) -> None:
    diet = normalize_diet(user_diet)
    if diet is None:
        return

    veg_type = (dish_veg_type or "").strip().lower()

    if diet == "veg":
        if veg_type != "veg":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Diet violation: user diet is 'veg' but dish is '{dish_veg_type}'",
            )
    elif diet == "egg":
        if veg_type not in ("veg", "egg"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Diet violation: user diet is 'egg' but dish is '{dish_veg_type}'",
            )
    elif diet == "jain":
        if veg_type != "veg" or not dish_jain_friendly:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Diet violation: user diet is 'jain' but dish is "
                    f"veg_type='{dish_veg_type}' and jain_friendly={dish_jain_friendly}"
                ),
            )
    elif diet == "nonveg":
        return
    else:
        logger.warning("Unknown user_diet value %r; treating as no restriction", user_diet)


def check_allergens(
    user_allergens: Sequence[str] | None,
    dish_allergens: Sequence[str] | None,
) -> None:
    user_set = {
        normalize_allergen(item)
        for item in (user_allergens or [])
        if item and item.strip()
    }
    dish_set = {
        normalize_allergen(item)
        for item in (dish_allergens or [])
        if item and item.strip()
    }
    matched = sorted(user_set & dish_set)
    if matched:
        joined = ", ".join(matched)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Allergen violation: dish contains restricted allergen(s): {joined}",
        )


def check_restaurant_open(restaurant) -> None:
    if not restaurant.is_open:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Restaurant is currently closed",
        )


def check_city(user_city: str | None, restaurant_city: str) -> None:
    if not user_city or not user_city.strip():
        return
    if restaurant_city.strip().lower() != user_city.strip().lower():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Restaurant is in {restaurant_city} but your city is {user_city}",
        )


def check_budget(
    total: int,
    budget: int | None,
    confirm_high_value: bool = False,
) -> None:
    if budget is not None and total > budget:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Budget violation: order total Rs {total} exceeds budget of Rs {budget}",
        )
    if total > 2000 and not confirm_high_value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Order total Rs {total} is above Rs 2000 and requires "
                f"explicit confirmation"
            ),
        )


def get_dish_unsafe_reason(
    user_diet: str | None,
    user_allergens: Sequence[str] | None,
    dish_veg_type: str,
    dish_jain_friendly: bool,
    dish_allergens: Sequence[str] | None,
) -> str | None:
    """Return combined human-readable violation reasons, or None if dish is safe."""
    reasons: list[str] = []
    try:
        check_diet(user_diet, dish_veg_type, dish_jain_friendly)
    except HTTPException as exc:
        reasons.append(str(exc.detail))
    try:
        check_allergens(user_allergens, dish_allergens)
    except HTTPException as exc:
        reasons.append(str(exc.detail))
    return "; ".join(reasons) if reasons else None
